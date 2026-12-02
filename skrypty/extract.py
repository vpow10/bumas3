"""
Krok 1 (GPU, na noc): liczy dla kazdego rekordu (known + test) prawdopodobienstwa tokenow
w BUMAS-mini i w modelu odniesienia Qwen3-0.6B-Base. Wynik zapisuje do feats.pkl.

Uruchomienie (z folderu p3_student):
    python atak/extract.py --data .

Mozna przerwac (Ctrl+C) i uruchomic ponownie - policzone rekordy sa pomijane.
Szybki test na 20 rekordach:  python atak/extract.py --data . --limit 20 --out atak/feats_test.pkl
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".", help="folder p3_student (z known.jsonl, test.jsonl, model/, images/)")
ap.add_argument("--out", default=None, help="plik wynikowy (domyslnie <data>/atak/feats.pkl)")
ap.add_argument("--ref", default="Qwen/Qwen3-0.6B-Base", help="model odniesienia (nazwa z HF albo sciezka)")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"], help="fp32 = dokladniej, bf16 = mniej pamieci")
ap.add_argument("--limit", type=int, default=0, help="tylko N pierwszych rekordow (test)")
ap.add_argument("--chunk", type=int, default=256, help="ile pozycji naraz przez lm_head (mniej = mniej pamieci)")
ap.add_argument("--only", default="BQ", help="B = tylko BUMAS, Q = tylko Qwen, BQ = oba")
ap.add_argument("--lora", default=None, help="adapter LoRA do nalozenia na model odniesienia (z finetune_ref.py)")
ap.add_argument("--name", default="Q", help="nazwa wariantu modelu odniesienia w feats.pkl (Q, R, ...)")
ap.add_argument("--score-half", type=int, default=-1, help="licz tylko rekordy z tej polowy (0/1); -1 = wszystkie")
args = ap.parse_args()

DATA = os.path.abspath(args.data)
OUT = args.out or os.path.join(DATA, "atak", "feats.pkl")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
sys.path.insert(0, os.path.join(DATA, "model"))
from openbumas import BUMASMini, caption_example, load_image, text_example  # noqa: E402

torch.set_grad_enabled(False)  # tylko liczymy, nic nie trenujemy
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float32 if args.dtype == "fp32" else torch.bfloat16
print(f"urzadzenie: {DEV}, dtype: {DT}")

recs = []
for f in ["known.jsonl", "test.jsonl"]:
    with open(os.path.join(DATA, f), encoding="utf-8") as fh:
        recs += [json.loads(l) for l in fh]
if args.limit:
    # troche tekstow i troche zdjec
    t = [r for r in recs if r["kind"] == "text"][: args.limit // 2]
    p = [r for r in recs if r["kind"] == "photo"][: args.limit - len(t)]
    recs = t + p
photos = sorted([r for r in recs if r["kind"] == "photo"], key=lambda r: r["id"])
# "cudze" zdjecie dla kazdego zdjecia: zdjecie nastepnego rekordu (stala permutacja)
other_img = {r["id"]: photos[(i + 1) % len(photos)]["image"] for i, r in enumerate(photos)}
print(f"rekordow: {len(recs)} (zdjec: {len(photos)})")

res = {}
if os.path.exists(OUT):
    with open(OUT, "rb") as fh:
        res = pickle.load(fh)
    print(f"wczytano {len(res)} gotowych wynikow z {OUT}")


def save():
    tmp = OUT + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    os.replace(tmp, OUT)


@torch.inference_mode()
def token_stats(llm, emb, labels):
    """Dla tokenow, na ktorych liczona byla strata: log p(token), srednia i odch. std. log p po slowniku
    (do Min-K%++). Zwraca tablice float32 o ksztalcie (3, n)."""
    h = llm.model(inputs_embeds=emb).last_hidden_state[0]  # (T, d)
    lab = torch.tensor(labels, device=h.device)
    tgt = lab[1:]
    sel = tgt != -100
    hs = h[:-1][sel]
    tg = tgt[sel]
    out = []
    for i in range(0, hs.shape[0], args.chunk):
        logits = llm.lm_head(hs[i : i + args.chunk]).float()
        logp = torch.log_softmax(logits, -1)
        lp = logp.gather(1, tg[i : i + args.chunk, None]).squeeze(1)
        p = logp.exp()
        mu = (p * logp).sum(-1)
        e2 = (p * logp * logp).sum(-1)
        sd = (e2 - mu * mu).clamp_min(1e-8).sqrt()
        out.append(torch.stack([lp, mu, sd]))
    return torch.cat(out, 1).cpu().numpy().astype(np.float32)


def run(name, jobs):
    """jobs: lista (klucz, funkcja zwracajaca (emb, labels))."""
    todo = [(k, fn) for k, fn in jobs if k not in res]
    print(f"[{name}] do policzenia: {len(todo)} z {len(jobs)}")
    t0, last = time.time(), time.time()
    for i, (k, fn) in enumerate(todo):
        emb, labels = fn()
        res[k] = token_stats(cur_llm, emb, labels)
        if time.time() - last > 60 or i == len(todo) - 1:
            el = time.time() - t0
            eta = el / (i + 1) * (len(todo) - i - 1)
            print(f"[{name}] {i + 1}/{len(todo)}  minelo {el / 60:.1f} min, zostalo ok. {eta / 60:.1f} min", flush=True)
            save()
            last = time.time()
    save()


def ids_t(ids):
    return torch.tensor([ids], device=DEV)


# ---------------- BUMAS-mini ----------------
if "B" in args.only:
    model = BUMASMini.load(os.path.join(DATA, "model"), dtype=DT).to(DEV).eval()
    tok = model.tok
    cur_llm = model.llm
    E = model.llm.get_input_embeddings()

    def emb_text(ids):
        return E(ids_t(ids))

    def emb_img(ids, pix):
        ids_ = ids_t(ids)
        emb = E(ids_)
        img = model.encode_images(pix[None].to(DEV)).to(emb.dtype).reshape(-1, emb.shape[-1])
        mask = ids_ == model.image_pad_id
        return emb.masked_scatter(mask.unsqueeze(-1), img)

    jobs = []
    for r in recs:
        rid = r["id"]
        if r["kind"] == "text":
            ids, lab = text_example(tok, r["text"])
            jobs.append(((rid, "B"), lambda ids=ids, lab=lab: (emb_text(ids), lab)))
        else:
            cap = r["caption"]
            ids, lab = caption_example(tok, cap)
            tids, tlab = text_example(tok, cap)
            img_path = os.path.join(DATA, r["image"])
            oth_path = os.path.join(DATA, other_img[rid])

            def f_img(ids=ids, lab=lab, p=img_path):
                return emb_img(ids, load_image(p)), lab

            def f_shuf(ids=ids, lab=lab, p=oth_path):
                return emb_img(ids, load_image(p)), lab

            def f_noise(ids=ids, lab=lab, p=img_path, rid=rid):
                g = torch.Generator().manual_seed(int(rid[:8], 16))
                x = load_image(p)
                x = (x + 0.3 * torch.randn(x.shape, generator=g)).clamp(-1, 1)
                return emb_img(ids, x), lab

            jobs += [
                ((rid, "B_img"), f_img),
                ((rid, "B_shuf"), f_shuf),
                ((rid, "B_noise"), f_noise),
                ((rid, "B_txt"), lambda ids=tids, lab=tlab: (emb_text(ids), lab)),
            ]
    run("BUMAS", jobs)
    del model, cur_llm, E
    if DEV == "cuda":
        torch.cuda.empty_cache()

# ---------------- Qwen3-0.6B-Base (model odniesienia) ----------------
if "Q" in args.only:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(DATA, "model", "llm"))  # ten sam tokenizer co Qwen
    ref = AutoModelForCausalLM.from_pretrained(args.ref, dtype=DT)
    if args.lora:
        from peft import PeftModel

        ref = PeftModel.from_pretrained(ref, args.lora).merge_and_unload()
        print(f"nalozono adapter {args.lora}")
    ref = ref.to(DEV).eval()
    cur_llm = ref
    E = ref.get_input_embeddings()
    jobs = []
    for r in recs:
        if args.score_half >= 0 and int(r["id"][:8], 16) % 2 != args.score_half:
            continue
        txt = r["text"] if r["kind"] == "text" else r["caption"]
        ids, lab = text_example(tok, txt)
        key = (r["id"], args.name if r["kind"] == "text" else args.name + "_txt")
        jobs.append((key, lambda ids=ids, lab=lab: (E(ids_t(ids)), lab)))
    run(args.name, jobs)

print(f"GOTOWE. Zapisano {len(res)} wynikow do {OUT}")
