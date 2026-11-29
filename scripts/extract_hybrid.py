"""Image-conditioned reference for photos: the base Qwen3-0.6B-Base LLM plugged into BUMAS-mini's vision encoder and
connector (an approximation of the model before S3). Output: cache/tok_imgR.pkl (caption | real image)."""
import pickle

from tqdm import tqdm

from bumas import scoring
from bumas.data import CACHE, DATA, load_all


def main():
    df = load_all()
    photos = df[df.kind == "photo"]
    model = scoring.load_target()
    model.llm, _ = scoring.load_reference()
    out = {}
    for r in tqdm(photos.itertuples(), total=len(photos)):
        x = scoring.openbumas.load_image(DATA / r.image)[None]
        out[r.id] = scoring.score_caption(model, r.caption, x)
    with open(CACHE / "tok_imgR.pkl", "wb") as f:
        pickle.dump(out, f)


if __name__ == "__main__":
    main()
