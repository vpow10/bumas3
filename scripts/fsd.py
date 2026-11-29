"""FSD (Fine-tuning Score Deviation, Zhang et al. 2024): briefly fine-tune BUMAS-mini (LoRA on the LLM + connector)
on half of the known singleton non-members, then re-score every record. Non-members' loss drops more than
members' loss (members are already learned), so the drop is a membership feature.

The fit records are listed in cache/fsd_fit_ids.txt and must be excluded from validation.
Output: cache/tok_Tf.pkl, tok_imgf.pkl, tok_capTf.pkl (same layout as scripts/extract.py).
"""
import argparse
import pickle
import random

import numpy as np
import torch
from peft import LoraConfig, inject_adapter_in_model
from tqdm import tqdm

from bumas import scoring
from bumas.data import CACHE, DATA, load_all

openbumas = scoring.openbumas


def training_examples(fit, tok):
    ex = []
    for r in fit.itertuples():
        if r.kind == "text":
            ids, lab = openbumas.text_example(tok, r.text)
            eot = tok.convert_tokens_to_ids(openbumas.EOT)
            ex.append(([eot] + ids, [-100] + lab, None))
        else:
            ids, lab = openbumas.caption_example(tok, r.caption)
            ex.append((ids, lab, DATA / r.image))
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--frac", type=float, default=0.5)
    args = ap.parse_args()

    df = load_all()
    pool = df[(df.split == "known") & (df.member == 0) & ~df.named]
    fit = pool.groupby("kind", group_keys=False).sample(frac=args.frac, random_state=0)
    (CACHE / "fsd_fit_ids.txt").write_text("\n".join(fit.id))
    print("fit records:", fit.kind.value_counts().to_dict())

    model = openbumas.BUMASMini.load(scoring.MODEL_DIR, dtype=torch.float32).cuda()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    inject_adapter_in_model(cfg, model.llm)
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n or n.startswith("connector."))
    model.llm.gradient_checkpointing_enable()
    model.llm.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    ex = training_examples(fit, model.tok)
    model.train()
    step = 0
    for ep in range(args.epochs):
        random.Random(ep).shuffle(ex)
        tot = 0.0
        for ids, lab, img in tqdm(ex, desc=f"epoch {ep}"):
            ids_t, lab_t = torch.tensor([ids]).cuda(), torch.tensor([lab]).cuda()
            pv = openbumas.load_image(img)[None].cuda() if img is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ids_t, torch.ones_like(ids_t), labels=lab_t, pixel_values=pv).loss
            (loss / args.accum).backward()
            tot += loss.item()
            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
        print(f"epoch {ep} mean loss {tot / len(ex):.4f}")

    # merge LoRA into the weights and score in bf16, exactly like the original extraction
    for m in model.llm.modules():
        if hasattr(m, "merge") and hasattr(m, "lora_A"):
            m.merge()
    model = model.to(torch.bfloat16).eval()
    torch.cuda.empty_cache()

    out = {"Tf": {}, "imgf": {}, "capTf": {}}
    for r in tqdm(df.itertuples(), total=len(df), desc="rescore"):
        if r.kind == "text":
            out["Tf"][r.id] = scoring.score_ids(model.llm, scoring.text_ids(model.tok, r.text))
        else:
            x = openbumas.load_image(DATA / r.image)[None]
            out["imgf"][r.id] = scoring.score_caption(model, r.caption, x)
            out["capTf"][r.id] = scoring.score_ids(model.llm, scoring.text_ids(model.tok, r.caption))
    for c, d in out.items():
        with open(CACHE / f"tok_{c}.pkl", "wb") as f:
            pickle.dump(d, f)


if __name__ == "__main__":
    main()
