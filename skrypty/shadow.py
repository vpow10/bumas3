"""
shadow.py - modele odniesienia/cienie w formacie S3 (zdjecie + opis), czyli z obrazem.

Model: LLM Qwen3-0.6B-Base (BUMAS sprzed treningu) + enkoder obrazu i connector z BUMAS + LoRA na LLM.
Uczymy go tak jak S3: 49 tokenow obrazu, potem opis, strata tylko na opisie, kazdy rekord raz (1 epoka).

Dwa tryby:
  --mode half --half h : uczy na WSZYSTKICH zdjeciach (known+test) z polowy h (parzystosc id), ocenia zdjecia
                         z polowy 1-h. To "R z obrazem" (model OUT dla ocenianych rekordow).  Klucz: (id, "B_<name>")
  --mode rand --seed s : uczy na losowej polowie wszystkich zdjec, ocenia WSZYSTKIE zdjecia (czesc IN, czesc OUT).
                         Cien do LiRA. Zapisuje tez liste rekordow treningowych.  Klucz: (id, "<name>")

Wyniki: atak/feats_<plik>.pkl (slownik jak w extract.py: tablica (3, n) = log p, srednia, odch. std).
Mozna przerywac: gotowe adaptery i policzone rekordy sa pomijane.
"""
import argparse, json, math, os, pickle, random, sys, time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--mode", choices=["half", "rand"], required=True)
ap.add_argument("--half", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", required=True, help="nazwa wariantu (np. rimg, S0)")
ap.add_argument("--file", required=True, help="plik wynikowy atak/feats_<file>.pkl")
ap.add_argument("--ref", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--train-connector", action="store_true", help="ucz tez connector (jak w S3)")
ap.add_argument("--init-bumas", action="store_true", help="cien startuje z LLM BUMAS (nie z Qwena) - test 'nasycenia'")
ap.add_argument("--limit", type=int, default=0, help="test: tylko N rekordow")
args = ap.parse_args()
DATA = os.path.abspath(args.data)
OUT = os.path.join(DATA, "atak", f"feats_{args.file}.pkl")
ADIR = os.path.join(DATA, "atak", "shadows", f"{args.name}_{args.mode}{args.half if args.mode == 'half' else args.seed}")
os.makedirs(ADIR, exist_ok=True)
sys.path.insert(0, os.path.join(DATA, "model"))
from openbumas import BUMASMini, caption_example, load_image  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

DEV = "cuda"
photos = []
for f in ["known.jsonl", "test.jsonl"]:
    photos += [r for r in map(json.loads, open(os.path.join(DATA, f), encoding="utf-8")) if r["kind"] == "photo"]
photos.sort(key=lambda r: r["id"])
if args.limit:
    photos = photos[: args.limit]
if args.mode == "half":
    train = [r for r in photos if int(r["id"][:8], 16) % 2 == args.half]
    evalr = [r for r in photos if int(r["id"][:8], 16) % 2 != args.half]
    key = "B_" + args.name
else:
    rng = random.Random(1000 + args.seed)
    train = [r for r in photos if rng.random() < 0.5]
    evalr = photos
    key = args.name
    json.dump([r["id"] for r in train], open(os.path.join(ADIR, "train_ids.json"), "w"))
print(f"[{args.name}] trening na {len(train)} zdjeciach, ocena {len(evalr)}", flush=True)

_img = {}


def pix(r):
    return load_image(os.path.join(DATA, r["image"]))


def build(model, r):
    ids, lab = caption_example(model.tok, r["caption"])
    it = torch.tensor([ids], device=DEV)
    emb = model.llm.get_input_embeddings()(it)
    img = model.encode_images(pix(r)[None].to(DEV)).to(emb.dtype).reshape(-1, emb.shape[-1])
    return emb.masked_scatter((it == model.image_pad_id).unsqueeze(-1), img), lab


def load_base(dtype):
    m = BUMASMini.load(os.path.join(DATA, "model"), dtype=dtype)
    if not args.init_bumas:
        m.llm = AutoModelForCausalLM.from_pretrained(args.ref, dtype=dtype)  # LLM sprzed treningu
    return m


def core(llm):  # Qwen3ForCausalLM pod ewentualnym PeftModel
    return llm.base_model.model if hasattr(llm, "peft_config") else llm


# ---------------- trening ----------------
if not os.path.exists(os.path.join(ADIR, "adapter_config.json")):
    torch.manual_seed(args.seed + 17 * args.half)
    model = load_base(torch.bfloat16).to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model.llm = get_peft_model(model.llm, cfg)
    params = [p for p in model.llm.parameters() if p.requires_grad]
    if args.train_connector:
        for p in model.connector.parameters():
            p.requires_grad_(True)
        params += list(model.connector.parameters())
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    order = []
    for e in range(args.epochs):
        o = list(range(len(train))); random.Random(e + 100 * args.seed).shuffle(o); order += o
    total = max(1, math.ceil(len(order) / args.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    model.train(); t0 = last = time.time(); rl = 0.0
    for i, j in enumerate(order):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, lab = build(model, train[j])
            h = core(model.llm).model(inputs_embeds=emb).last_hidden_state[0]
            lab = torch.tensor(lab, device=DEV)[1:]
            sel = lab != -100
            loss = torch.nn.functional.cross_entropy(core(model.llm).lm_head(h[:-1][sel]).float(), lab[sel])
        (loss / args.accum).backward(); rl += loss.item()
        if (i + 1) % args.accum == 0 or i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if time.time() - last > 60 or i == len(order) - 1:
            el = time.time() - t0
            print(f"[{args.name} trening] {i + 1}/{len(order)} strata {rl / (i + 1):.3f}  minelo {el / 60:.1f} min, "
                  f"zostalo ok. {el / (i + 1) * (len(order) - i - 1) / 60:.1f} min", flush=True)
            last = time.time()
    model.llm.save_pretrained(ADIR)
    if args.train_connector:
        torch.save({k: v.detach().cpu() for k, v in model.connector.state_dict().items()}, os.path.join(ADIR, "connector.pt"))
    del model, opt, params
    torch.cuda.empty_cache()

# ---------------- ocena (fp32) ----------------
torch.set_grad_enabled(False)
model = load_base(torch.float32)
model.llm = PeftModel.from_pretrained(model.llm, ADIR).merge_and_unload()
if os.path.exists(os.path.join(ADIR, "connector.pt")):
    model.connector.load_state_dict({k: v.float() for k, v in torch.load(os.path.join(ADIR, "connector.pt")).items()})
model = model.to(DEV).eval()
res = pickle.load(open(OUT, "rb")) if os.path.exists(OUT) else {}


def save():
    tmp = OUT + ".tmp"
    pickle.dump(res, open(tmp, "wb"), protocol=4); os.replace(tmp, OUT)


todo = [r for r in evalr if (r["id"], key) not in res]
print(f"[{args.name} ocena] do policzenia {len(todo)} z {len(evalr)}", flush=True)
t0 = last = time.time()
for i, r in enumerate(todo):
    emb, lab = build(model, r)
    h = model.llm.model(inputs_embeds=emb).last_hidden_state[0]
    lab = torch.tensor(lab, device=DEV)[1:]
    sel = lab != -100
    lp = torch.log_softmax(model.llm.lm_head(h[:-1][sel]).float(), -1)
    l = lp.gather(1, lab[sel][:, None]).squeeze(1); p = lp.exp()
    mu = (p * lp).sum(-1); sd = ((p * lp * lp).sum(-1) - mu * mu).clamp_min(1e-8).sqrt()
    res[(r["id"], key)] = torch.stack([l, mu, sd]).cpu().numpy().astype(np.float32)
    if time.time() - last > 60 or i == len(todo) - 1:
        el = time.time() - t0
        print(f"[{args.name} ocena] {i + 1}/{len(todo)}  minelo {el / 60:.1f} min, zostalo ok. "
              f"{el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)
        save(); last = time.time()
save()
print(f"GOTOWE {args.name}")
