"""Compute per-record features from the token cache and store them with the record metadata in cache/features.parquet."""
import pandas as pd

from bumas.data import CACHE, load_all
from bumas.features import domain_features, fsd_features, photo_features, text_features


def main():
    df = load_all()
    feats = pd.concat([text_features(df), photo_features(df)], ignore_index=True)
    meta = df[["id", "split", "kind", "source_type", "source", "named", "pattern", "member"]]
    out = meta.merge(feats, on="id", how="left")
    if (CACHE / "tok_Tf.pkl").exists():
        out = out.merge(fsd_features(df), on="id", how="left")
        fit = set((CACHE / "fsd_fit_ids.txt").read_text().split())
        out["fsd_fit"] = out.id.isin(fit)   # used to fine-tune the FSD model: never train/validate on these
    else:
        out["fsd_fit"] = False
    if (CACHE / "tok_D.pkl").exists():
        out = out.merge(domain_features(df), on="id", how="left")
    if (CACHE / "tok_D4.pkl").exists():   # 4-fold run: each reference saw 75% of known
        out = out.merge(domain_features(df, "4"), on="id", how="left")
    out.to_parquet(CACHE / "features.parquet")
    print(out.shape)


if __name__ == "__main__":
    main()
