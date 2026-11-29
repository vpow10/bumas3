"""Loading of the P3 records (known / test) and owner sources."""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "p3_student"
MODEL_DIR = DATA / "model"
REF_DIR = Path(__file__).resolve().parent.parent / "ref" / "Qwen3-0.6B-Base"
CACHE = Path(__file__).resolve().parent.parent / "cache"


def load_records(split: str) -> pd.DataFrame:
    """split: 'known' or 'test'. Adds `split`, `named` (owner listed in sources.csv) and `pattern` (A/B/C/single)."""
    rows = [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    df["split"] = split
    if "member" not in df:
        df["member"] = -1
    src = load_sources()
    df["named"] = df["source"].isin(src.index)
    df["pattern"] = df["source"].map(src["pattern"]).fillna("single")
    return df


def load_all() -> pd.DataFrame:
    return pd.concat([load_records("known"), load_records("test")], ignore_index=True)


def load_sources() -> pd.DataFrame:
    """sources.csv + the membership pattern seen in known: A (few known, all non-member),
    B (many known, all non-member), C (many known, some members)."""
    src = pd.read_csv(DATA / "sources.csv").set_index("source")
    rows = [json.loads(line) for line in (DATA / "known.jsonl").read_text().splitlines()]
    kn = pd.DataFrame(rows)
    stats = kn[kn["source"].isin(src.index)].groupby("source")["member"].agg(["size", "sum"])
    max_n = src.groupby("source_type")["n_known"].transform("max")
    src["n_members_known"] = stats["sum"]
    src["pattern"] = "B"
    src.loc[src["n_known"] < max_n, "pattern"] = "A"
    src.loc[src["n_members_known"] > 0, "pattern"] = "C"
    return src
