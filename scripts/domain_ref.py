"""In-domain reference models (offline LiRA/RMIA-style calibration).

The base reference Qwen3-0.6B-Base does not know the style of the crawled data, so target-vs-base gains mostly
measure the domain, not the record. Here we fine-tune the reference (base LLM + BUMAS-mini's vision encoder and
connector) with LoRA for one epoch on the known records outside one of K folds, i.e. a model that saw the domain but
not the scored record. Known records are scored by the model that did not see them, test records by the mean of the
first --test-models fold models (log-prob space).

Output: cache/tok_D{tag}.pkl (texts) and cache/tok_imgD{tag}.pkl (caption | image), plus cache/domain_folds{tag}.csv.
"""
import argparse
import pickle
import random

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, inject_adapter_in_model
from tqdm import tqdm

from bumas import scoring
from bumas.data import CACHE, DATA, load_all
from scripts.fsd import training_examples

openbumas = scoring.openbumas


def train_reference(fit, args):
    model = openbumas.BUMASMini.load(scoring.MODEL_DIR, dtype=torch.float32)
    llm, _ = scoring.load_reference(device="cpu")
    model.llm = llm.float()
    model = model.cuda()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    inject_adapter_in_model(cfg, model.llm)
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n or n.startswith("connector."))
    model.llm.gradient_checkpointing_enable()
    model.llm.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    ex = training_examples(fit, model.tok)
    random.Random(0).shuffle(ex)
    n_steps = len(ex) // args.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / n_steps))
    model.train()
    tot = 0.0
    for i, (ids, lab, img) in enumerate(tqdm(ex, desc="train")):
        ids_t, lab_t = torch.tensor([ids]).cuda(), torch.tensor([lab]).cuda()
        pv = openbumas.load_image(img)[None].cuda() if img is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(ids_t, torch.ones_like(ids_t), labels=lab_t, pixel_values=pv).loss
        (loss / args.accum).backward()
        tot += loss.item()
        if (i + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    print(f"train loss {tot / len(ex):.4f}")
    for m in model.llm.modules():
        if hasattr(m, "merge") and hasattr(m, "lora_A"):
            m.merge()
    return model.to(torch.bfloat16).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--test-models", type=int, default=2, help="how many fold models score (and average) the test set")
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. 4 for a 4-fold run")
    args = ap.parse_args()

    df = load_all()
    known = df[df.split == "known"].copy()
    known["fold"] = np.random.default_rng(0).integers(0, args.folds, len(known))
    known[["id", "fold"]].to_csv(CACHE / f"domain_folds{args.tag}.csv", index=False)
    test = df[df.split == "test"]

    out, n_test = {"D": {}, "imgD": {}}, {}
    for fold in range(args.folds):
        model = train_reference(known[known.fold != fold], args)
        to_score = pd.concat([known[known.fold == fold]] + ([test] if fold < args.test_models else []))
        for r in tqdm(to_score.itertuples(), total=len(to_score), desc=f"score fold {fold}"):
            if r.kind == "text":
                a, key = scoring.score_ids(model.llm, scoring.text_ids(model.tok, r.text)), "D"
            else:
                x = openbumas.load_image(DATA / r.image)[None]
                a, key = scoring.score_caption(model, r.caption, x), "imgD"
            if r.split == "test":  # running mean of the fold models in log-prob space
                n = n_test[r.id] = n_test.get(r.id, 0) + 1
                prev = out[key].get(r.id)
                a = a if prev is None else (prev.astype(np.float32) + (a.astype(np.float32) - prev) / n).astype(np.float16)
            out[key][r.id] = a
        del model
        torch.cuda.empty_cache()
    for c, d in out.items():
        with open(CACHE / f"tok_{c}{args.tag}.pkl", "wb") as f:
            pickle.dump(d, f)


if __name__ == "__main__":
    main()
