"""
Rozwiazanie dodatkowe: "model odniesienia dostrojony do domeny".

Qwen3-0.6B-Base nie zna stylu pisarzy, podcastow, forow itd. BUMAS zna go z treningu,
wiec nawet teksty, ktorych BUMAS nie widzial (non-member), wygladaja dla niego "znajomo".
Tu uczymy Qwen (LoRA, 1 epoka, jak S1) na tekstach NON-MEMBER z known.jsonl z jednej polowy
rekordow (wg id). Taki model zna styl, ale nie widzial zadnego konkretnego rekordu, ktory potem ocenia:
polowe 0 oceniamy modelem z polowy 1 i odwrotnie (tzw. cross-fitting).

Uzycie:  python atak/finetune_ref.py --data . --half 0     (zapisuje atak/ref_0)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--half", type=int, required=True, help="0 albo 1: na ktorej polowie known non-member uczyc")
ap.add_argument("--ref", default="Qwen/Qwen3-0.6B-Base")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--all", action="store_true", help="R-all: ucz na WSZYSTKICH rekordach polowy (known+test, bez etykiet)")
ap.add_argument("--known-all", action="store_true", help="R-known: ucz na WSZYSTKICH rekordach known polowy (membery + non-membery), bez testu")
ap.add_argument("--tag", default="", help="przyrostek nazwy folderu (ref<tag>_<half>)")
args = ap.parse_args()

DATA = os.path.abspath(args.data)
OUT = os.path.join(DATA, "atak", f"ref{args.tag}_{args.half}")
sys.path.insert(0, os.path.join(DATA, "model"))
from openbumas import text_example  # noqa: E402

torch.manual_seed(args.half)
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(os.path.join(DATA, "model", "llm"))

texts = []
for fn in (["known.jsonl", "test.jsonl"] if args.all else ["known.jsonl"]):
    with open(os.path.join(DATA, fn), encoding="utf-8") as fh:
        for l in fh:
            r = json.loads(l)
            if (args.all or args.known_all or r["member"] == 0) and int(r["id"][:8], 16) % 2 == args.half:
                texts.append(r["text"] if r["kind"] == "text" else r["caption"])
random.Random(args.half).shuffle(texts)
ids = []
for t in texts:
    ids += text_example(tok, t, max_len=10**9)[0]  # tekst + <|endoftext|>, sklejane jak w S1
chunks = [ids[i : i + args.seq] for i in range(0, len(ids) - args.seq + 1, args.seq)]
print(f"polowa {args.half}: {len(texts)} tekstow, {len(ids)} tokenow, {len(chunks)} fragmentow po {args.seq}")

model = AutoModelForCausalLM.from_pretrained(args.ref, dtype=torch.bfloat16).to(DEV)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False
cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
n_batches = math.ceil(len(chunks) / args.bs)
total = max(1, int(args.epochs * n_batches) // args.accum)
warm = max(1, total // 20)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

model.train()
step, seen, t0, run_loss = 0, 0, time.time(), 0.0
order = []
while len(order) < int(args.epochs * n_batches) * args.bs:
    perm = list(range(len(chunks)))
    random.Random(len(order)).shuffle(perm)
    order += perm
order = order[: int(args.epochs * n_batches) * args.bs]
for b in range(0, len(order), args.bs):
    x = torch.tensor([chunks[i] for i in order[b : b + args.bs]], device=DEV)
    loss = model(input_ids=x, labels=x).loss
    (loss / args.accum).backward()
    run_loss += loss.item()
    seen += 1
    if seen % args.accum == 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == total:
            print(f"krok {step}/{total}  strata {run_loss / args.accum:.3f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        run_loss = 0.0
model.save_pretrained(OUT)
print(f"GOTOWE: zapisano adapter do {OUT}")
