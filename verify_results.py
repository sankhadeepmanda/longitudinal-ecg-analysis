"""Verify weekly metrics from aggregate confusion counts and permutation histograms."""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEEKS = ["Base"] + [f"W{i}" for i in range(1, 7)]


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_results():
    rows = read_rows("weekly_results.csv")
    if [row["week"] for row in rows] != WEEKS:
        raise ValueError("Expected one row per session, in chronological order.")
    histograms = defaultdict(dict)
    for row in read_rows("permutation_counts.csv"):
        week = row["week"]
        score, count = int(row["score_out_of_24"]), int(row["count"])
        if week not in WEEKS or score in histograms[week] or not 0 <= score <= 24 or count < 1:
            raise ValueError(f"Invalid histogram entry for {week}")
        histograms[week][score] = count

    print("Week    Balanced accuracy    Permutations >= observed    Exact p")
    for row in rows:
        week = row["week"]
        tp, fn, tn, fp = (int(row[k]) for k in ("TP", "FN", "TN", "FP"))
        if min(tp, fn, tn, fp) < 0 or tp + fn != 6 or tn + fp != 4:
            raise ValueError(f"Unexpected class counts for {week}")
        # (TP/6 + TN/4)/2 = (2*TP + 3*TN)/24. Integer scores preserve ties.
        observed = 2 * tp + 3 * tn
        ba = observed / 24
        hist = histograms[week]
        total = sum(hist.values())
        if total != math.comb(10, 4) or observed not in hist:
            raise ValueError(f"Incomplete permutation distribution for {week}")
        tail = sum(n for score, n in hist.items() if score >= observed)
        p = tail / total
        for metric, value in (("balanced_accuracy", ba), ("perm_p_BA", p)):
            if not math.isclose(value, float(row[metric]), abs_tol=1e-12):
                raise ValueError(f"{week} {metric} does not match the archived summary")
        print(f"{week:<7} {ba:>10.2%}                 {tail:>3}/{total}                 {p:.4f}")
    print("Verified all seven sessions against the archived summary.")


if __name__ == "__main__":
    check_results()
