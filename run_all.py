#!/usr/bin/env python3
"""run_all.py: re-run the whole MTP analysis, in order, from the raw data.

Plain-English overview
----------------------
1. Checks that the raw data files are the original ones (SHA-256 checksums in data/raw/SHA256SUMS.txt).
2. Builds a fresh "workspace" folder that has the same layout as the project folder, containing ONLY the
   raw inputs (nothing pre-computed).
3. Runs every analysis script in pipeline order:
       raw data -> label audit -> quality control -> aggregation -> statistics -> machine learning
       -> endpoint (heart weight, blood pressure) analysis -> time-response model
       -> reanalysis, confound and exploratory analyses -> figures -> tables / summaries
   Each script receives the workspace location through the MTP_ROOT environment variable, so nothing is
   written outside the workspace. Every script uses fixed random seeds.
4. Compares the headline numbers it just produced with the numbers printed in the report
   (expected_headlines.json) and prints PASS/FAIL for each.

Usage
-----
    python run_all.py                    # full analysis (about 1-2 h on 16 cores; the ML permutation step dominates)
    python run_all.py --only stats       # run a single step (see --list)
    python run_all.py --from model       # resume from a step
    python run_all.py --check-only       # only compare headline numbers of an existing workspace
Options: --workspace PATH (default ./workspace), --jobs N (parallel workers for the ML steps; default 16)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "scripts")
RAW = os.path.join(HERE, "data", "raw")
ECG_XLSX = os.path.join(RAW, "ecg", "ECG_Physiological coded (1).xlsx")
W6_ZIP = os.path.join(RAW, "ecg", "week6 only.zip")

# (step name, script, extra arguments, what it does)
STEPS = [
    ("audit", "stage1_audit.py", ["{W6DIR}", ECG_XLSX, SCRIPTS, "02_Verified_Labels/_label_audit"],
     "Label audit: match every Week-6 file to the coded workbook (verifies animal IDs and groups)"),
    ("qc", "stage2_preprocess.py", [], "Quality control, aggregation to one median per mouse per session, derived variables"),
    ("qc_figures", "stage2_figures.py", [], "Study-design, workflow and QC figures"),
    ("stats", "stage3_4_statistics.py", [], "Longitudinal statistics: exact permutation tests, effect sizes, PERMANOVA, onset"),
    ("stats_summary", "stage3_4_summary.py", [], "Results summary of the statistics"),
    ("ml", "stage5_6_ml.py", [], "Machine learning: leave-one-mouse-out classifiers + whole-pipeline permutation (slow)"),
    ("ml_summary", "stage5_6_summary.py", [], "Results summary of the machine learning"),
    ("endpoint_ingest", "stage12_endpoint_ingest.py", [], "Read HW/BW/TL and BP sheets; join to the verified animal IDs"),
    ("protocol", "stage12_protocol.py", [], "Extract the treadmill protocol from its PDF (needs pdftotext)"),
    ("endpoint_stats", "stage12_endpoint_stats.py", [], "Endpoint and BP statistics, rounding and leave-one-out sensitivity"),
    ("integration", "stage12_integration.py", [], "Endpoint vs ECG correlations; evidence table"),
    ("dataset", "stage12_build_dataset.py", [], "Integrated animal dataset workbook; source manifest"),
    ("model", "stage8_model.py", [], "Time-response model (AICc model selection, bootstrap)"),
    ("repro", "stage13_1_reproducibility.py", [], "Independent re-computation of the headline numbers"),
    ("midsem", "stage13_2_midsem_reconciliation.py", [], "Mid-semester Week-6 reconciliation"),
    ("weekly", "stage13_3_weekly_and_blinded.py", [], "Weekly group tests (90), heatmap, blinded-claim reassessment"),
    ("ml_tables", "stage13_4_ml_group.py", [], "Group-prediction tables and confusion matrices"),
    ("endpoint_ml", "stage13_5_endpoint_prediction.py", [], "Endpoint (HW/TL, HW/BW) prediction from the ECG"),
    ("reanalysis_summary", "stage13_6_summaries.py", [], "Results summaries of the reanalysis"),
    ("confounds", "stage18_confounds.py", [], "Recording-order confound, control HR rise, mice 6 and 7 sensitivity"),
    ("ml_exploratory", "stage19_ml_exploratory.py", [], "Exploratory feature sets, calibration, learning curves"),
    ("confound_summary", "stage18_19_summaries.py", [], "Results summaries of the confound and exploratory analyses"),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw():
    """Stop if any raw file differs from the recorded checksum."""
    if not os.path.isfile(os.path.join(RAW, "SHA256SUMS.txt")):
        sys.exit("Private study inputs are required. See README.md or run python verify_results.py for the public example.")
    bad = []
    for line in open(os.path.join(RAW, "SHA256SUMS.txt")):
        digest, rel = line.strip().split("  ", 1)
        if sha(os.path.join(RAW, rel)) != digest:
            bad.append(rel)
    if bad:
        sys.exit(f"Raw data checksum mismatch: {bad}")
    print("raw data: all checksums match")


def _copy(src, dst):
    """Copy one input file unless an identical copy is already there (inputs may be read-only)."""
    if os.path.exists(dst) and sha(dst) == sha(src):
        return
    if os.path.exists(dst):
        os.chmod(dst, 0o644)
    shutil.copyfile(src, dst)


def make_workspace(ws):
    """Create a project-shaped folder containing only the raw inputs (re-uses an existing workspace)."""
    os.makedirs(ws, exist_ok=True)
    ep = os.path.join(ws, "00_New_Source_Inputs")
    os.makedirs(ep, exist_ok=True)
    for f in os.listdir(os.path.join(RAW, "endpoint")):
        _copy(os.path.join(RAW, "endpoint", f), os.path.join(ep, f))
    os.makedirs(os.path.join(ws, "02_Verified_Labels"), exist_ok=True)
    _copy(os.path.join(RAW, "labels", "master_allocation_table.csv"),
          os.path.join(ws, "02_Verified_Labels", "master_allocation_table.csv"))
    os.makedirs(os.path.join(ws, "01_Original_Data_References"), exist_ok=True)
    _copy(os.path.join(RAW, "references", "source_files_manifest.csv"),
          os.path.join(ws, "01_Original_Data_References", "source_files_manifest.csv"))
    os.makedirs(os.path.join(ws, "08_Scientific_Report"), exist_ok=True)
    w6 = os.path.join(ws, "_week6_extracted")
    if not os.path.isdir(w6):
        with zipfile.ZipFile(W6_ZIP) as z:
            z.extractall(w6)
    return w6


def run_step(ws, w6, name, script, args, jobs):
    env = dict(os.environ, MTP_ROOT=ws, MTP_ECG_XLSX=ECG_XLSX, MTP_W6_ZIP=W6_ZIP, MPLBACKEND="Agg",
               PYTHONHASHSEED="0", MTP_JOBS=str(jobs), MTP_LATEX_OUT=os.path.join(ws, "LATEX_REPORT"))
    cmd = [sys.executable, os.path.join(SCRIPTS, script)] + [a.replace("{W6DIR}", w6) for a in args]
    t0 = time.time()
    with open(os.path.join(ws, "logs", f"{name}.log"), "w") as log:
        rc = subprocess.run(cmd, cwd=ws, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    with open(os.path.join(ws, "logs", "run_log.tsv"), "a") as fh:
        fh.write(f"{name}\t{script}\t{rc}\t{dt:.0f}s\n")
    print(f"  [{'ok' if rc == 0 else 'FAILED'}] {name:<20} {dt:7.0f} s   {script}")
    return rc


# ------------------------------------------------------------------ headline check
def headline_values(ws):
    """Read the headline numbers from the freshly produced outputs (same rounding as the report)."""
    import pandas as pd
    P = lambda *a: os.path.join(ws, *a)  # noqa: E731
    ep = pd.read_csv(P("11_Experimental_Validation", "Statistical_Results", "endpoint_tests_all.csv")).set_index("endpoint")
    wk = pd.read_csv(P("04_Statistical_Analysis", "v2", "S13_weekly_group_differences.csv"))
    g = lambda f, w: wk[(wk.feature == f) & (wk.week == w)].iloc[0]  # noqa: E731
    ml = pd.read_csv(P("05_Machine_Learning", "v2", "S13_group_prediction_summary.csv"))
    prim = ml[ml.config.str.startswith("Primary") & (ml.week == "W5")].iloc[0]
    post = ml[ml.config.str.startswith("Post") & (ml.week == "W5")].iloc[0]
    epm = pd.read_csv(P("05_Machine_Learning", "v2", "S13_endpoint_prediction.csv"))
    e5 = epm[epm.target.str.startswith("HW_TL") & (epm.week == "W5")].iloc[0]
    mw = pd.read_csv(P("03_Cleaned_Data", "mouse_week_long.csv"))
    rc = pd.read_csv(P("03_Cleaned_Data", "recordings_clean.csv"), low_memory=False)
    k18 = json.load(open(P("13_Confound_Analysis", "key_numbers.json")))
    k19 = json.load(open(P("14_ML_Exploratory", "key_numbers.json")))
    mp = pd.read_csv(P("06_Mathematical_Model", "model_parameters.csv"))
    spec40 = mp[(mp.signal == "HR") & mp.selected & (mp.set == "Hyp_specific")
                & mp.parameter.str.startswith("change at day 40")].estimate.iloc[0]
    return {
        "QC-retained ECG segments": f"{len(rc)}",
        "HW/TL % difference": f"{ep.loc['HW/TL', 'pct_diff']:+.1f}",
        "HW/BW % difference": f"{ep.loc['HW/BW', 'pct_diff']:+.1f}",
        "HW/TL exact permutation p": f"{ep.loc['HW/TL', 'perm_p']:.4f}",
        "SBP % difference": f"{ep.loc['SBP', 'pct_diff']:+.1f}",
        "W5 dHR Hedges g (p)": f"{g('HR', 'W5').hedges_g:.2f} ({g('HR', 'W5').exact_perm_p:.3f})",
        "W5 dlog HRV Hedges g (p; Holm)": f"{g('log_HRV', 'W5').hedges_g:.2f} ({g('log_HRV', 'W5').exact_perm_p:.3f}; {g('log_HRV', 'W5').holm_within_feature_6wk:.3f})",
        "Control dHR at W5 (bpm)": f"{mw[(mw.group == 'Control') & (mw.week == 5)].HR_delta.mean():+.1f}",
        "Primary ML W5 BA (p)": f"{prim.balanced_accuracy:.2f} ({prim.perm_p_BA:.3f})",
        "Post hoc ML W5 BA (p)": f"{post.balanced_accuracy:.2f} ({post.perm_p_BA:.3f})",
        "Endpoint HW/TL: ECG W5 R2 / group-only R2": f"{e5.ECG_R2:.2f} / {e5.group_R2:.2f}",
        "Clock-time effect on HR (bpm/h)": f"{k18['beta_HR']['beta']:+.1f}",
        "Exploratory classifiers with p(BA)<0.05": f"{k19['n_exploratory_p_BA_lt_05']}/{k19['n_exploratory_configs']}",
        "Time-response model: exercise-specific HR at day 40 (bpm)": f"{spec40:.0f}",
    }


def check(ws):
    exp = json.load(open(os.path.join(HERE, "expected_headlines.json")))
    try:
        got = headline_values(ws)
    except Exception as e:  # missing outputs
        print("headline check could not run:", e)
        return 1
    n_bad = 0
    print("\nHeadline numbers (expected = value printed in the report):")
    for k, v in exp.items():
        ok = got.get(k) == v
        n_bad += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {k:<58} expected {v:<22} got {got.get(k)}")
    json.dump(got, open(os.path.join(ws, "headline_numbers_obtained.json"), "w"), indent=1)
    print(f"\n{len(exp) - n_bad}/{len(exp)} headline numbers match.")
    return n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=os.path.join(HERE, "workspace"))
    ap.add_argument("--only", choices=[step[0] for step in STEPS], help="run only this step")
    ap.add_argument("--from", choices=[step[0] for step in STEPS], dest="start", help="start from this step")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    steps = STEPS
    if a.list:
        for n, s, _, d in STEPS:
            print(f"{n:<20} {s:<38} {d}")
        return
    ws = os.path.abspath(a.workspace)
    if a.check_only:
        sys.exit(1 if check(ws) else 0)
    verify_raw()
    w6 = make_workspace(ws)
    os.makedirs(os.path.join(ws, "logs"), exist_ok=True)
    names = [s[0] for s in steps]
    if a.only:
        steps = [s for s in steps if s[0] == a.only]
    elif a.start:
        steps = steps[names.index(a.start):]
    print(f"workspace: {ws}\nrunning {len(steps)} steps")
    failed = []
    for name, script, args, _ in steps:
        if run_step(ws, w6, name, script, args, a.jobs) != 0:
            failed.append(name)
            print(f"  -> see {os.path.join(ws, 'logs', name + '.log')}")
    if a.only:
        sys.exit(int(bool(failed)))
    n_bad = check(ws)
    if failed:
        print("FAILED steps:", ", ".join(failed))
    sys.exit(1 if failed or n_bad else 0)


if __name__ == "__main__":
    main()
