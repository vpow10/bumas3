"""Extract per-token statistics for all 10k records under the target (BUMAS-mini) and the reference (Qwen3-0.6B-Base).

Output: cache/tok_<cond>.pkl = {record id: float16 array (n_tokens, 4) [lp, mu, sd, ent]}.
Conditions: text records -> T (target), R (reference);
photo records -> img (caption | real image), flip (| mirrored image), blank (| grey image), shuf (| another photo),
                 capT (caption as plain text, target), capR (caption as plain text, reference).
"""
import argparse
import pickle
import time

import numpy as np
import torch
from tqdm import tqdm

from bumas import scoring
from bumas.data import CACHE, DATA, load_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="score only the first N records of each kind (smoke test)")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    df = load_all()
    texts, photos = df[df.kind == "text"], df[df.kind == "photo"]
    if args.limit:
        texts, photos = texts.head(args.limit), photos.head(args.limit)
    out = {c: {} for c in ["T", "R", "img", "flip", "blank", "shuf", "capT", "capR"]}

    target = scoring.load_target()
    ref, _ = scoring.load_reference()
    tok = target.tok

    t0 = time.time()
    for r in tqdm(texts.itertuples(), total=len(texts), desc="text"):
        ids = scoring.text_ids(tok, r.text)
        out["T"][r.id] = scoring.score_ids(target.llm, ids)
        out["R"][r.id] = scoring.score_ids(ref, ids)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(photos))
    imgs = photos["image"].tolist()
    for i, r in enumerate(tqdm(photos.itertuples(), total=len(photos), desc="photo")):
        x = scoring.openbumas.load_image(DATA / r.image)[None]
        other = scoring.openbumas.load_image(DATA / imgs[perm[i] if perm[i] != i else (i + 1) % len(imgs)])[None]
        out["img"][r.id] = scoring.score_caption(target, r.caption, x)
        out["flip"][r.id] = scoring.score_caption(target, r.caption, torch.flip(x, dims=[3]))
        out["blank"][r.id] = scoring.score_caption(target, r.caption, torch.zeros_like(x))
        out["shuf"][r.id] = scoring.score_caption(target, r.caption, other)
        ids = scoring.text_ids(tok, r.caption)
        out["capT"][r.id] = scoring.score_ids(target.llm, ids)
        out["capR"][r.id] = scoring.score_ids(ref, ids)
    print(f"done in {time.time() - t0:.0f}s")

    CACHE.mkdir(exist_ok=True)
    for c, d in out.items():
        with open(CACHE / f"tok_{c}{args.suffix}.pkl", "wb") as f:
            pickle.dump(d, f)


if __name__ == "__main__":
    main()
