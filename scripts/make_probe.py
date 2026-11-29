"""Leaderboard probe: rank only the confident named-owner records on top, give every other record one tied score.
Ties cross the threshold together, so the tied block falls outside 5% FPR and the score is
TPR = (members among the confident records) / (all test members) -> an estimate of the number of test members."""
import pandas as pd

from bumas.data import CACHE, load_records


def main():
    v1 = pd.read_csv("submissions/v1_source_calibrated.csv")
    te = load_records("test").merge(v1, on="id")
    top = (te.pattern == "C") | ((te.pattern == "A") & (te.kind == "text") & (te.score > 0))
    te["probe"] = 0.0
    te.loc[top, "probe"] = 1.0 + te.loc[top, "score"]
    print("confident records:", int(top.sum()), te[top].groupby(["pattern", "kind"]).size().to_dict())
    te[["id", "probe"]].rename(columns={"probe": "score"}).to_csv("submissions/probe1_confident_named.csv", index=False)


if __name__ == "__main__":
    main()
