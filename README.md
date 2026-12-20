# Longitudinal ECG analysis in exercise-trained mice

Can weekly ECG changes distinguish exercise-trained mice from controls? This IIT Mandi bioengineering project follows **10 mice across seven sessions**, from baseline through week six. Its central challenge is that 1,608 ECG segments come from just ten independent animals.

**Main finding.** The primary classifier reached 79.2% balanced accuracy in week five. Of the 210 possible group assignments, 17 produced a score at least that high (*p* = 0.081). The evidence was inconclusive. No week met the primary 0.05 threshold.

[Check the results](#check-the-results) · [Browse the analysis](scripts/) · [Inspect the weekly counts](weekly_results.csv)

## Check the results

With Python 3.10 or newer, run these commands in the repository root. Both use only the standard library.

```bash
python verify_results.py
python run_all.py --list
```

The [verification script](verify_results.py) recomputes balanced accuracy and exact permutation *p*-values for all seven sessions. It uses [aggregate confusion counts](weekly_results.csv) and [permutation histograms](permutation_counts.csv) from the archived run. Retraining the models requires the original study inputs.

For week five the classifier identified five of six trained mice and three of four controls. Averaging those two rates gives **(5/6 + 3/4) / 2 = 79.2%**. The histogram stores the score multiplied by 24 so ties can be counted exactly.

## From recordings to held-out predictions

1. **Audit and clean.** Match week-six exports to the coded workbook, remove duplicates and apply the study's heart-rate and QRS checks. The pipeline retained **1,587 of 1,608** segments.
2. **Aggregate by mouse.** Calculate session medians and changes from each animal's own baseline. This keeps animals with many recordings from dominating the primary comparison.
3. **Evaluate a held-out mouse.** Fit the scaler and classifier on nine animals and score the tenth. Repeat for all ten. The primary model uses L2-regularized logistic regression on 13 features. Secondary analyses use a linear SVM and random forest.
4. **Test the result.** Repeat the full cross-validation procedure for every possible split of six trained and four control animals. Compare each observed score with the resulting distribution.

![Model evaluation from ECG features to leave-one-mouse-out predictions and permutation testing](S5_ml_pipeline_diagram.png)

## What changed over time?

The strongest weekly difference in log heart-rate variability appeared in week five (Hedges’ *g* = 2.61). Its Holm-adjusted *p* was 0.029 across six weeks for that feature. Across the broader family of 90 feature-by-week comparisons, none survived Benjamini–Hochberg correction. The scope of the correction matters.

![Weekly group differences in 15 ECG measures, with effect sizes and adjusted significance markers](S13_effect_size_heatmap.png)

The small cohort, recording times and changes in control heart rate limit interpretation. The classifier predicts **exercise group membership**. These data do not establish an ECG diagnostic test for cardiac hypertrophy. The exploratory models and post hoc comparisons in the [archived benchmarks](expected_headlines.json) are separate from the primary analysis.

## Explore the code

| Question | Start here |
| --- | --- |
| Which recordings passed quality control? | [Preprocessing](scripts/stage2_preprocess.py) |
| How were repeated measures compared? | [Longitudinal statistics](scripts/stage3_4_statistics.py) |
| How were held-out predictions and null scores generated? | [Machine learning](scripts/stage5_6_ml.py) |
| How did ECG changes relate to endpoint measurements? | [Endpoint prediction](scripts/stage13_5_endpoint_prediction.py) |
| Could measurement timing explain part of the signal? | [Confound analysis](scripts/stage18_confounds.py) |

## Full analysis with authorized study inputs

The original environment used Python 3.12 on Linux and Poppler's `pdftotext`. Install the [pinned packages](requirements.txt) in a virtual environment. Supply the original `data/raw/` directory containing `ecg/`, `endpoint/`, `labels/`, `references/` and `SHA256SUMS.txt`. Use a fresh workspace for a new analysis.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py --jobs 4
python run_all.py --check-only
```

[The runner](run_all.py) verifies input checksums, executes 22 stages and compares 14 rounded results with the archived reference values. Logs and derived tables stay in `workspace/`. The public release excludes raw recordings, individual-level tables, lab documents, private report builders and the original working environment.

## Project credits

**Sankhadeep Mandal · IIT Mandi · Bioengineering**  
The laboratory provided the experimental measurements. The project used Claude Code for analysis code, statistics and figure generation. Codex prepared this public edition and added the aggregate verification script.
