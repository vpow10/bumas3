"""Compute per-record features from the token cache and store them with the record metadata in cache/features.parquet."""
import pandas as pd

from bumas.data import CACHE, load_all
from bumas.features import photo_features, text_features


def main():
    df = load_all()
    feats = pd.concat([text_features(df), photo_features(df)], ignore_index=True)
    meta = df[["id", "split", "kind", "source_type", "source", "named", "pattern", "member"]]
    out = meta.merge(feats, on="id", how="left")
    out.to_parquet(CACHE / "features.parquet")
    print(out.shape)


if __name__ == "__main__":
    main()
