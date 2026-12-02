"""
kfold_ref.py - model odniesienia z domeny, K foldow (wzorzec: kolega/bumas3/scripts/domain_ref.py, wynik kolegi 0,877).

Model: BUMAS-mini z LLM podmienionym na Qwen3-0.6B-Base (enkoder obrazu i connector z BUMAS) + LoRA r=64 na LLM,
connector tez douczany. Dla kazdego folda f uczymy 1 epoke na rekordach known SPOZA folda f (membery tez),
teksty w formacie S1 (text_example, poprzedzone <|endoftext|>), zdjecia w formacie S3 (caption_example).
Ocena:
  - rekord known z folda f ocenia model folda f (nie widzial go),
  - rekord testowy ocenia srednia (w przestrzeni log p) modeli foldow 0..test_models-1.
Teksty oceniamy jak B w extract.py (text_example bez poprzedzajacego EOT), wiec tokeny pasuja 1:1 do B.

Wynik: atak/feats_rk4.pkl {(id, "RK4"): (3, n) teksty, (id, "B_rimgK4"): (3, n) zdjecia} -> attack2.py --extra.
attack2 robi z tego cechy BRK4_* (teksty) i IB_rimgK4_* (zdjecia), obie wchodza tez do kalibracji cz_ w zbiorach.

Mozna przerywac (Ctrl+C / kill): trening zapisuje punkt kontrolny co ok. 15 min, ocena co minute.
Uzycie:  python atak/kfold_ref.py --data .            (test:  --limit 40 --tag _test)
"""
import argparse, json, math, os, pickle, random, sys, time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--test-models", type=int, default=2, help="ile modeli foldow (0..n-1) ocenia test (srednia)")
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--ref", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--name-text", default="RK4")
ap.add_argument("--name-img", default="B_rimgK4")
ap.add_argument("--tag", default="", help="przyrostek: atak/k4<tag>/ i atak/feats_rk4<tag>.pkl")
ap.add_argument("--limit", type=int, default=0, help="test: tylko N rekordow known i N testowych")
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--out", default=None, help="inny plik wynikowy (np. test z 4 foldow: atak/feats_rk4t4.pkl)")
ap.add_argument("--seed", type=int, default=0, help="ziarno podzialu na foldy i treningu (0 = jak dotad)")
ap.add_argument("--device", default="cuda", help="cpu = tylko test logiki na kilku rekordach")
args = ap.parse_args()
DATA = os.path.abspath(args.data)
WD = os.path.join(DATA, "atak", f"k{args.k}{args.tag}")
OUT = os.path.join(DATA, "atak", f"feats_rk{args.k}{args.tag}.pkl")
if args.out:
    OUT = os.path.join(DATA, args.out)
os.makedirs(WD, exist_ok=True)
sys.path.insert(0, os.path.join(DATA, "model"))
from openbumas import BUMASMini, EOT, caption_example, load_image, text_example  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

DEV = args.device
known, test = [], []
for f, lst in [("known.jsonl", known), ("test.jsonl", test)]:
    for l in open(os.path.join(DATA, f), encoding="utf-8"):
        r = json.loads(l); r["split"] = f[:-6]; lst.append(r)
known.sort(key=lambda r: r["id"]); test.sort(key=lambda r: r["id"])
if args.limit:
    known, test = known[: args.limit], test[: args.limit]
fold = dict(zip([r["id"] for r in known], np.random.default_rng(args.seed).integers(0, args.k, len(known)).tolist()))
with open(os.path.join(WD, "folds.csv"), "w") as fh:
    fh.write("id,fold\n" + "".join(f"{i},{f}\n" for i, f in fold.items()))
print(f"known {len(known)}, test {len(test)}, foldy: {np.bincount(list(fold.values()), minlength=args.k).tolist()}", flush=True)


def load_base(dtype):
    m = BUMASMini.load(os.path.join(DATA, "model"), dtype=dtype)
    del m.llm
    m.llm = AutoModelForCausalLM.from_pretrained(args.ref, dtype=dtype)  # LLM sprzed treningu BUMAS
    return m


def core(llm):
    return llm.base_model.model if hasattr(llm, "peft_config") else llm


def embed(model, ids, r):
    it = torch.tensor([ids], device=DEV)
    emb = core(model.llm).get_input_embeddings()(it)
    if r["kind"] == "photo":
        img = model.encode_images(load_image(os.path.join(DATA, r["image"]))[None].to(DEV)).to(emb.dtype)
        emb = emb.masked_scatter((it == model.image_pad_id).unsqueeze(-1), img.reshape(-1, emb.shape[-1]))
    return emb


def fmt(tok, r, train):
    if r["kind"] == "text":
        ids, lab = text_example(tok, r["text"])
        if train:  # jak w S1/domain_ref: tekst w spakowanym bloku poprzedzony EOT poprzedniego dokumentu
            eot = tok.convert_tokens_to_ids(EOT); ids, lab = [eot] + ids, [-100] + lab
        return ids, lab
    return caption_example(tok, r["caption"])


def eta(t0, i, n):
    el = time.time() - t0
    return f"minelo {el / 60:.1f} min, zostalo ok. {el / max(i, 1) * (n - i) / 60:.1f} min"


def chunk_loss(head, hs, tg, n=512):
    """CE po kawalkach z checkpointingiem: logity 152k slow nie siedza w pamieci dla calego tekstu naraz (6 GB GPU)."""
    from torch.utils.checkpoint import checkpoint
    f = lambda a, b: torch.nn.functional.cross_entropy(head(a).float(), b, reduction="sum")
    return sum(checkpoint(f, hs[s:s + n], tg[s:s + n], use_reentrant=False) for s in range(0, hs.shape[0], n)) / hs.shape[0]


# ---------------- trening foldu ----------------
def train_fold(f):
    adir = os.path.join(WD, f"fold{f}")
    if os.path.exists(os.path.join(adir, "connector.pt")):
        print(f"[fold {f}] adapter gotowy, pomijam trening", flush=True); return adir
    torch.manual_seed(f + 100 * args.seed)
    model = load_base(torch.bfloat16).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model.llm = get_peft_model(model.llm, cfg)
    model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.llm.config.use_cache = False
    named = [(n, p) for n, p in model.llm.named_parameters() if p.requires_grad]
    for p in model.connector.parameters():
        p.requires_grad_(True)
    named += [("connector." + n, p) for n, p in model.connector.named_parameters()]
    for _, p in named:
        p.data = p.data.float()
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    fit = [r for r in known if fold[r["id"]] != f]
    random.Random(f + 100 * args.seed).shuffle(fit)
    total = math.ceil(len(fit) / args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / total))
    start, rl = 0, 0.0
    ck = os.path.join(WD, f"fold{f}_ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        sd = c["params"]
        for n, p in named:
            p.data.copy_(sd[n].to(DEV))
        opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start, rl = c["i"], c["rl"]
        print(f"[fold {f}] wznawiam trening od {start}/{len(fit)}", flush=True)
    print(f"[fold {f}] trening na {len(fit)} rekordach known (bez folda {f}), krokow optymalizatora {total}", flush=True)
    model.train(); t0 = last = lastck = time.time()
    for i in range(start, len(fit)):
        r = fit[i]
        ids, lab = fmt(model.tok, r, True)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            emb = embed(model, ids, r)
            h = core(model.llm).model(inputs_embeds=emb).last_hidden_state[0]
            tg = torch.tensor(lab, device=DEV)[1:]; sel = tg != -100
            loss = chunk_loss(core(model.llm).lm_head, h[:-1][sel], tg[sel])
        (loss / args.accum).backward(); rl += loss.item()
        if (i + 1) % args.accum == 0 or i == len(fit) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if time.time() - lastck > 900 and i < len(fit) - 1:
                torch.save({"params": {n: p.detach().cpu() for n, p in named}, "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "i": i + 1, "rl": rl}, ck + ".tmp")
                os.replace(ck + ".tmp", ck); lastck = time.time()
        if time.time() - last > 60 or i == len(fit) - 1:
            print(f"[fold {f} trening] {i + 1}/{len(fit)} strata {rl / (i + 1):.3f}  {eta(t0, i + 1 - start, len(fit) - start)}", flush=True)
            last = time.time()
    model.llm.save_pretrained(adir)
    torch.save({k: v.detach().cpu() for k, v in model.connector.state_dict().items()}, os.path.join(adir, "connector.pt"))
    if os.path.exists(ck):
        os.remove(ck)
    del model, opt, params, named
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return adir


# ---------------- ocena (fp32, scalony adapter) ----------------
PART = os.path.join(WD, "scores.pkl")  # {(id, fold): (3, n)}
part = pickle.load(open(PART, "rb")) if os.path.exists(PART) else {}


def save_part():
    pickle.dump(part, open(PART + ".tmp", "wb"), protocol=4); os.replace(PART + ".tmp", PART)


@torch.inference_mode()
def stats(model, r):
    ids, lab = fmt(model.tok, r, False)
    h = model.llm.model(inputs_embeds=embed(model, ids, r)).last_hidden_state[0]
    tg = torch.tensor(lab, device=DEV)[1:]; sel = tg != -100
    hs, tg = h[:-1][sel], tg[sel]
    out = []
    for s in range(0, hs.shape[0], args.chunk):
        logp = torch.log_softmax(model.llm.lm_head(hs[s:s + args.chunk]).float(), -1)
        lp = logp.gather(1, tg[s:s + args.chunk, None]).squeeze(1); p = logp.exp()
        mu = (p * logp).sum(-1); sd = ((p * logp * logp).sum(-1) - mu * mu).clamp_min(1e-8).sqrt()
        out.append(torch.stack([lp, mu, sd]))
    return torch.cat(out, 1).cpu().numpy().astype(np.float32)


def score_fold(f, adir):
    todo = [r for r in known if fold[r["id"]] == f] + (test if f < args.test_models else [])
    todo = [r for r in todo if (r["id"], f) not in part]
    print(f"[fold {f} ocena] do policzenia {len(todo)}", flush=True)
    if not todo:
        return
    torch.set_grad_enabled(False)
    model = load_base(torch.float32)
    model.llm = PeftModel.from_pretrained(model.llm, adir).merge_and_unload()
    model.connector.load_state_dict({k: v.float() for k, v in torch.load(os.path.join(adir, "connector.pt")).items()})
    model = model.to(DEV).eval()
    t0 = last = time.time()
    for i, r in enumerate(todo):
        part[(r["id"], f)] = stats(model, r)
        if time.time() - last > 60 or i == len(todo) - 1:
            print(f"[fold {f} ocena] {i + 1}/{len(todo)}  {eta(t0, i + 1, len(todo))}", flush=True)
            save_part(); last = time.time()
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None; torch.set_grad_enabled(True)


T0 = time.time()
for f in range(args.k):
    print(f"\n===== fold {f + 1}/{args.k}  (od startu {(time.time() - T0) / 60:.0f} min) =====", flush=True)
    score_fold(f, train_fold(f))

# ---------------- zlozenie wyniku ----------------
res = {}
miss = 0
for r in known + test:
    fs = [fold[r["id"]]] if r["split"] == "known" else list(range(args.test_models))
    a = [part.get((r["id"], f)) for f in fs]
    if any(x is None for x in a):
        miss += 1; continue
    res[(r["id"], args.name_text if r["kind"] == "text" else args.name_img)] = np.mean(a, 0).astype(np.float32)
pickle.dump(res, open(OUT + ".tmp", "wb"), protocol=4); os.replace(OUT + ".tmp", OUT)
print(f"GOTOWE: {len(res)} rekordow w {OUT} (brakujacych {miss}), razem {(time.time() - T0) / 60:.0f} min", flush=True)
