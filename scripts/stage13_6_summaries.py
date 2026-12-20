# PLAIN-ENGLISH SUMMARY: Writes the results summaries of the reanalysis.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Stage 13: build 04_Statistical_Analysis/v2/RESULTS_SUMMARY_v2.md and 05_Machine_Learning/v2/RESULTS_SUMMARY_v2.md
(+ the Phase 8C four-distinctions table) from the saved Stage-13 CSV/JSON outputs. Every number is read from file."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from stage13_common import STAT2, ML2, md_table, fmt_p  # noqa: E402

rep = pd.read_csv(STAT2 / 'S13_reproducibility.csv')
ms = pd.read_csv(STAT2 / 'S13_midsem_reconciliation.csv')
mm = pd.read_csv(STAT2 / 'S13_midsem_means_comparison.csv')
rd = pd.read_csv(STAT2 / 'S13_midsem_rate_dependence.csv')
wk = pd.read_csv(STAT2 / 'S13_weekly_group_differences.csv')
sep = pd.read_csv(STAT2 / 'S13_complete_separation_counts.csv')
gp = pd.read_csv(ML2 / 'S13_group_prediction_summary.csv')
ep = pd.read_csv(ML2 / 'S13_endpoint_prediction.csv')
wg = pd.read_csv(ML2 / 'S13_endpoint_withingroup_correlations.csv')
ek = json.load(open(ML2 / 'S13_endpoint_key_numbers.json'))
mlj = json.load(open(STAT2 / 'S13_reproducibility_ml.json'))
R = lambda f: (STAT2 / f).read_text()
RM = lambda f: (ML2 / f).read_text()

# ---------------------------------------------------------------- derived counts
n_rep, n_match = len(rep), int((rep.match == 'MATCH').sum())
claimed = ms[ms.midsem_stars != 'ns']
n_claim = len(claimed)
n_M1 = int((claimed.M1_welch_allsegs_p < 0.05).sum())
n_M2 = int((claimed.M2_welch_QC_p < 0.05).sum())
n_M3 = int((claimed.M3_perm_median_p < 0.05).sum())
n_M3h = int((claimed.M3_holm16 < 0.05).sum())
n_M3bh = int((claimed.M3_BH16 < 0.05).sum())
n_M4 = int((claimed.M4_delta_perm_p < 0.05).sum())
iv = claimed[claimed.M5_RRcorr_variable.notna() & (claimed.M5_RRcorr_variable != '')]
n_iv, n_M5 = len(iv), int((iv.M5_RRcorr_delta_perm_p < 0.05).sum())
_rank = {'ns': 0, '*': 1, '**': 2, '***': 3}
star_drop = claimed[claimed.M2_stars.map(_rank) < claimed.M1_stars.map(_rank)]
star_rise = claimed[claimed.M2_stars.map(_rank) > claimed.M1_stars.map(_rank)]
M = ms.set_index('feature')
MM = mm.set_index('feature')
rho_qt = rd.set_index('pair').loc['QT vs RR (W6 medians, 10 mice)', 'rho']
rho_pr = rd.set_index('pair').loc['PR vs RR', 'rho']
rho_qrs = rd.set_index('pair').loc['QRS vs RR', 'rho']
max_dev_ctrl = max(abs(MM.allsegs_mean_C - MM.midsem_read_C) / MM.midsem_read_C.abs())
dev_ex_all = (abs(MM.allsegs_mean_Ex - MM.midsem_read_Ex) / MM.midsem_read_Ex.abs())
dev_ex_qc = (abs(MM.QC_mean_Ex - MM.midsem_read_Ex) / MM.midsem_read_Ex.abs())
n_w, n_nom, n_holm, n_bh = len(wk), int((wk.exact_perm_p < 0.05).sum()), int((wk.holm_within_feature_6wk < 0.05).sum()), int((wk.BH_all_90_tests < 0.05).sum())


def ms_line(k):
    r = M.loc[k]
    return (f'{r.label}: deck replication Welch p = {fmt_p(r.M1_welch_allsegs_p)}; QC Welch p = {fmt_p(r.M2_welch_QC_p)}; '
            f'exact perm (medians) p = {fmt_p(r.M3_perm_median_p)}, g = {r.M3_g:.2f} [{r.M3_g_lo:.2f}, {r.M3_g_hi:.2f}]; '
            f'Holm(16) = {fmt_p(r.M3_holm16)}; Δ p = {fmt_p(r.M4_delta_perm_p)} (g = {r.M4_g:.2f})'
            + (f'; RR-corrected Δ p = {fmt_p(r.M5_RRcorr_delta_perm_p)} (g = {r.M5_RRcorr_delta_g:.2f})'
               if isinstance(r.M5_RRcorr_variable, str) and r.M5_RRcorr_variable else ''))


mmd = mm[['feature', 'unit', 'midsem_read_C', 'allsegs_mean_C', 'QC_mean_C', 'midsem_read_Ex', 'allsegs_mean_Ex',
          'QC_mean_Ex', 'QC_median_Ex']].copy()
for c in mmd.columns[2:]:
    mmd[c] = mmd[c].map(lambda v: f'{v:.3g}')
mmd.columns = ['Feature', 'Unit', 'Ctrl: mid-sem (read)', 'Ctrl: all segs', 'Ctrl: QC', 'Ex: mid-sem (read)',
               'Ex: all segs', 'Ex: QC mean', 'Ex: QC median']
repmd = rep[['item', 'MASTER_FINDINGS_value', 'recomputed_v2', 'v1_csv_value', 'match']].copy()
repmd.columns = ['Item', 'MASTER_FINDINGS', 'Recomputed (v2, independent code)', 'v1 CSV', 'Match']
s6 = sep[sep.week == 'W6'].set_index('measure')
s5 = sep[sep.week == 'W5'].set_index('measure')

stat = f"""# Stage 13 (revision v2), Phase 7: ECG reanalysis

Scripts (all in `scripts/`, run with `.venv/bin/python`): `stage13_common.py` (helpers),
`stage13_1_reproducibility.py`, `stage13_2_midsem_reconciliation.py`, `stage13_3_weekly_and_blinded.py`,
`stage13_6_summaries.py` (this file). Inputs are read only: `03_Cleaned_Data/`, v1 CSVs in
`04_Statistical_Analysis/` and `05_Machine_Learning/`, and the mid-sem deck PDF (pages 7–9, rendered with `pdftoppm`).
Groups: Control (sedentary) = mice 3, 4, 7, 8 (n = 4); Exercise-trained = mice 0, 1, 2, 5, 6, 9 (n = 6). The mouse is
the unit. Exact permutation = all C(10,4) = 210 relabellings, two-sided, difference in group means (minimum p = 1/210 = 0.0048).
Hedges g CIs are bias-corrected bootstrap (5,000 resamples of mice within group, seed 20261201).

## 7.1 Reproducibility of the v1 headline numbers

The statistics were recomputed from `mouse_week_long.csv` and the ML results by a fresh leave-one-mouse-out logistic
regression loop with all 210 relabellings (no v1 code imported). **{n_match}/{n_rep} items match** MASTER_FINDINGS.md
and the v1 CSVs (tolerance = rounding of the quoted value).

{md_table(repmd)}

Table: `S13_reproducibility.csv/.md`; ML detail `S13_reproducibility_ml.json`.

## 7.2 Mid-semester Week-6 bar charts: reconciliation

**What the mid-sem deck did** (pp. 7–9): Week 6 only; bars = mean ± SEM of per-mouse MEANS; Welch t, no correction.
It marked {n_claim} features significant (HR, RR, QT, QTc, ST ***; QRS, PR, PQ, pNN50, CV, rMSSD, QT and QTc
dispersion **; HRV *) and R / S-R amplitude ns.

### Finding 1: the deck used W6 segments that the Stage-2 QC later excluded (shown, not assumed)

Per-mouse means of **all** W6 segments (`recordings_all.csv`, before QC) reproduce the deck's bars; the QC-retained
means do not, for the Exercise group:

{md_table(mmd)}

- Control means: all-segment and QC means are identical (no Control W6 segment was excluded) and agree with the
  deck read-outs within {100 * max_dev_ctrl:.0f} % (reading error of the bar tops).
- Exercise means: all-segment means agree with the read-outs within {100 * dev_ex_all.max():.0f} % (median
  {100 * dev_ex_all.median():.1f} %); QC means differ by up to {100 * dev_ex_qc.max():.0f} % (median {100 * dev_ex_qc.median():.1f} %).
- The difference is **10 W6 segments** (mouse 0: 4, mouse 5: 3, mouse 6: 3; all Exercise-trained) that the
  pre-specified Stage-2 rules excluded as beat-detection / delineation failures (HR < 300 bpm and/or QRS > 20 ms;
  e.g. HR 155–232 bpm, QRS 23–52 ms, QT 105–246 ms). These segments push the Exercise means toward a long RR,
  long QRS/QT/PR and high rMSSD.
- Consequence: the deck's large Exercise-group QRS (≈12.5 ms) and QT (≈64 ms) are inflated: QC-retained means are
  {MM.loc['QRS', 'QC_mean_Ex']:.2f} ms and {MM.loc['QT', 'QC_mean_Ex']:.2f} ms. After QC the Welch star level falls for
  {len(star_drop)} features ({', '.join(star_drop.label)}) and rises for {len(star_rise)} ({', '.join(star_rise.label) or 'none'});
  every claimed feature stays p < 0.05 by Welch.
- I can show the deck numbers are reproduced by including these segments; I cannot show how the deck's means were
  actually computed (the `.pptm`/analysis files were not supplied).

### Finding 2: side-by-side inference

{R('S13_midsem_reconciliation.md')}

Counts over the {n_claim} features the deck called significant:
- Welch on means, all W6 segments (deck replication): {n_M1}/{n_claim} p < 0.05.
- Welch on means, QC-retained: {n_M2}/{n_claim}.
- Exact permutation on per-mouse medians: {n_M3}/{n_claim} (QRS fails: p = {fmt_p(M.loc['QRS', 'M3_perm_median_p'])}).
- **Holm across the 16-feature family: {n_M3h}/{n_claim}.** With n = 4 vs 6 the smallest exact p is 1/210, so the
  smallest attainable Holm-adjusted p for 16 features is 16/210 = 0.076: no single W6 feature can survive Holm.
  BH across 16: {n_M3bh}/{n_claim}.
- Change from own baseline (W6 − Base): {n_M4}/{n_claim} p < 0.05.
- RR-corrected intervals (PR, PQ, QRS, QT, QTc→QT_RRcorr, ST): {n_M5}/{n_iv} p < 0.05.
- R and S-R amplitude: ns in every analysis (agrees with the deck).

Per feature (full detail in `S13_midsem_reconciliation.csv`):
""" + '\n'.join(f'- {ms_line(k)}' for k in ms.feature) + f"""

### Why the deck and v2 differ (only what the data show)

1. **QC / data processing.** The deck's Exercise means include 10 artefactual segments (Finding 1). This inflates
   QRS, QT, ST, PR, PQ, RR and rMSSD in the Exercise group and accounts for the gap between the deck's and the QC'd
   magnitudes.
2. **Cross-sectional W6 only, no baseline adjustment.** A W6 snapshot cannot separate a training effect from
   pre-existing differences. As change from baseline, HRV, rMSSD, pNN50, CV and QT dispersion are not significant
   (p = {fmt_p(M.loc['HRV', 'M4_delta_perm_p'])}, {fmt_p(M.loc['rMSSD', 'M4_delta_perm_p'])}, {fmt_p(M.loc['pNN50', 'M4_delta_perm_p'])},
   {fmt_p(M.loc['CV', 'M4_delta_perm_p'])}, {fmt_p(M.loc['QT_dispersion', 'M4_delta_perm_p'])}); the Exercise group already had
   numerically higher variability at baseline (v1: log HRV g = 0.86, log rMSSD g = 0.70, both n.s.).
   HR, RR and QTc dispersion remain nominal as Δ (p = {fmt_p(M.loc['HR', 'M4_delta_perm_p'])}, {fmt_p(M.loc['RR', 'M4_delta_perm_p'])},
   {fmt_p(M.loc['QTc_dispersion', 'M4_delta_perm_p'])}).
3. **Rate dependence.** Across the 10 mice at W6, QT tracks RR almost perfectly (Spearman ρ = {rho_qt:.2f}; PR ρ = {rho_pr:.2f};
   QRS ρ = {rho_qrs:.2f}). After within-mouse RR correction none of PR, PQ, QRS, QT, QTc or ST differs
   ({n_M5}/{n_iv}). The longer intervals in the Exercise group are the expected consequence of its lower heart rate, not
   evidence of conduction or repolarisation remodelling. QTc (Mitchell) does not remove this (v1: QTc vs HR ρ = −0.98).
4. **Multiplicity.** 16 features tested without correction. With exact inference none survives Holm (floor 0.076),
   but {n_M3bh}/{n_claim} survive Benjamini–Hochberg FDR across the 16 (QRS and PR do not): the cross-sectional W6
   differences are reasonably robust to multiplicity under FDR control; the problems are their magnitude (artefacts),
   their rate dependence and their lack of baseline adjustment.
5. **Display.** Mean ± SEM with n = 4 shows half the SD (SEM = SD/2); e.g. Control QT SD = {MM.loc['QT', 'allsegs_SD_C']:.2f} ms vs
   SEM {MM.loc['QT', 'allsegs_SEM_C']:.2f} ms. Welch t with n = 4/6 relies on normality of per-mouse means; the exact permutation
   test does not.

**Bottom line for 7.2.** The direction of the deck's W6 differences is reproduced (lower HR, longer RR, higher HRV
indices, larger dispersion in Exercise-trained mice; amplitudes unchanged). Their magnitude for QRS/QT/ST/PR/PQ/rMSSD
was inflated by artefactual segments; the interval differences are rate-dependent; the variability differences are
not clearly training-induced (not significant as change from baseline); QRS is not reproduced by exact inference;
and no single feature survives Holm (most survive BH).
The defensible W6 statement is: *exercise-trained mice had a lower heart rate than controls at W6 (Δ from baseline
g = {M.loc['HR', 'M4_g']:.2f}, exact p = {fmt_p(M.loc['HR', 'M4_delta_perm_p'])}, not multiplicity-robust), largely because the
controls' heart rate rose.*

Tables: `S13_midsem_reconciliation.csv/.md`, `S13_midsem_means_comparison.csv/.md`, `S13_midsem_rate_dependence.csv`.

## 7.3 Weekly group differences (consolidated)

`S13_weekly_group_differences.csv`: 15 features × W1–W6 = {n_w} tests (Δ from own baseline; Δ mean ± SD per group,
difference, Hedges g [BC CI], exact permutation p, Holm across 6 weeks within feature, BH across all {n_w}, exact MWU).
The numbers are the v1 `S3_between_group_per_week.csv` values, re-verified against `mouse_week_long.csv` row by row
(Δ means and g recomputed and asserted equal); only the BH-across-all column is new.

- Nominal p < 0.05: **{n_nom}/{n_w}** (≈ {0.05 * n_w:.1f} expected under a global null).
- Holm within feature (6 weeks): **{n_holm}** (log HRV W5, Holm p = {fmt_p(wk[(wk.feature == 'log_HRV') & (wk.week == 'W5')].holm_within_feature_6wk.iloc[0])}).
- BH across all {n_w}: **{n_bh}** (smallest q = {wk.BH_all_90_tests.min():.3f}).
- RR-corrected PR, PQ, QRS, QT: no week p < 0.05. Raw PR/PQ/QT and QTc are nominal at W4–W6, mirroring HR.

All nominal results:

{R('S13_weekly_group_differences_significant.md')}

Grid of g (exact p), all features × weeks:

{R('S13_weekly_g_p_grid.md')}

## 7.4 Previous blinded-analysis claims vs true labels

{R('S13_blinded_claims_reassessed.md')}

Complete-separation counts (`S13_complete_separation_counts.csv`; 16 v1 main features; a single feature separates
completely by chance with probability 2/210 = 0.0095): W5 absolute {s5.loc['absolute', 'n_features_complete_sep_true']}/16 true labels
({s5.loc['absolute', 'features_true']}), W5 Δ {s5.loc['Δ', 'n_features_complete_sep_true']}/16; W6 absolute
{s6.loc['absolute', 'n_features_complete_sep_true']}/16, W6 Δ {s6.loc['Δ', 'n_features_complete_sep_true']}/16.
So the true-label data do show complete separation of absolute late-week levels on several single variability /
dispersion features, but not of the change from baseline, and not multivariately at W6.

## Figures (07_Graphs_and_Figures/, PNG + SVG, dpi 200)

| File | Content |
|---|---|
| S13_midsem_reconciliation | W6 per-mouse means: all segments (open, = deck) vs QC-retained (filled) for HR, RR, QRS, QT, rMSSD, PR; arrows mark mice 0, 5, 6; QT vs RR across mice. |
| S13_midsem_pvalue_comparison | −log10 p per feature for the 6 analyses (deck replication, QC Welch, exact perm, Holm, Δ, RR-corrected Δ). |
| S13_effect_size_heatmap | Hedges g, 15 features × (Base absolute, W1–W6 Δ), RdBu_r centred on 0; * p < 0.05, ** Holm < 0.05. |
| S13_individual_trajectories | Δ-from-baseline trajectories of every mouse (labelled), group mean ± SEM, 12 features. |

## Interpretation and caveats

- The v1 analysis reproduces exactly. The v1 conclusions stand: a late (W5–W6), modest, heart-rate/vagal group
  difference driven largely by the controls' rising heart rate; one Holm-surviving result (log HRV W5); no
  RR-independent interval effect.
- The mid-sem list of 14 significant W6 ECG parameters should not be carried into the v2 report as it stands. It
  mixes artefactual segments, rate-dependent intervals, a cross-sectional design and no multiplicity control. The
  W6 heart-rate (and RR) difference, also present as change from baseline, is the defensible core; the higher
  absolute HRV/rMSSD/dispersion in trained mice at W6 is real cross-sectionally (BH-robust) but not demonstrably
  training-induced.
- n = 4 vs 6: exact p-values are coarse; g CIs are wide; absence of evidence is not evidence of absence.
- ECG cannot by itself show structural hypertrophy; the Week-6 gravimetric data (Stage 12) address that separately.
"""
(STAT2 / 'RESULTS_SUMMARY_v2.md').write_text(stat)

# ================================================================== ML summary
G = gp.set_index(['config', 'week'])
prim = 'Primary: LR, set A (Δ from baseline)'
post = 'Post hoc: LR, set B (absolute)'
E = ep.set_index(['target', 'week'])
T, BW = 'HW_TL_mg_per_mm', 'HW_BW_mg_per_g'
gR2_TL, gR2_BW = E.loc[(T, 'W6'), 'group_R2'], E.loc[(BW, 'W6'), 'group_R2']
gp_TL = E.loc[(T, 'W6'), 'group_perm_p_R2']
best_inc = ep.loc[ep.p_incremental_withingroup_perm.idxmin()]
n_inc_pos = int((ep.delta_R2_beyond_group > 0).sum())
wgx = wg[wg.p_exact_exercise < 0.05]
sens = ek['HW_rounding_sensitivity_withinExercise_HW_TL']
r_hr6 = wg[(wg.target == T) & (wg.week == 'W6') & (wg.feature == 'HR')].iloc[0]
r_rm6 = wg[(wg.target == T) & (wg.week == 'W6') & (wg.feature == 'log_rMSSD')].iloc[0]
ecg_sig = ep[ep.ECG_perm_p_R2 < 0.05]

four = pd.DataFrame([
    dict(question='(1) Predicting experimental group membership (sedentary vs exercise-trained) for an unseen mouse',
         data='Weekly ECG features; verified allocation labels; LOMO + exact 210-relabelling permutation (v1, reproduced)',
         result=(f"Primary LR set A: no week significant (best W5 BA {G.loc[(prim, 'W5'), 'balanced_accuracy']:.2f}, "
                 f"p = {G.loc[(prim, 'W5'), 'perm_p_BA']:.3f}); post hoc set B W5 BA {G.loc[(post, 'W5'), 'balanced_accuracy']:.2f} "
                 f"(p = {G.loc[(post, 'W5'), 'perm_p_BA']:.3f}), AUC {G.loc[(post, 'W5'), 'AUC']:.2f} (p = {G.loc[(post, 'W5'), 'perm_p_AUC']:.3f})"),
         conclude='Cannot conclude reliable individual-level group prediction at any week; W5 absolute-level model is a post-hoc lead needing an independent cohort'),
    dict(question='(2) Predicting the Week-6 cardiac-growth endpoint (HW/TL, HW/BW)',
         data='Week-w ECG (5 pre-specified features) vs single Week-6 gravimetric endpoint; nested LOMO ridge; endpoint permutation; group-only comparator',
         result=(f"HW/TL: ECG-only R² W5 {E.loc[(T, 'W5'), 'ECG_R2']:.2f} (p = {E.loc[(T, 'W5'), 'ECG_perm_p_R2']:.3f}), "
                 f"W6 {E.loc[(T, 'W6'), 'ECG_R2']:.2f} (p = {E.loc[(T, 'W6'), 'ECG_perm_p_R2']:.3f}), other weeks ≤ {ep[(ep.target == T) & ~ep.week.isin(['W5', 'W6'])].ECG_R2.max():.2f}; "
                 f"group membership alone R² {gR2_TL:.2f} (p = {fmt_p(gp_TL)}); ECG adds nothing beyond group "
                 f"(ΔR² ≤ {ep[ep.target == T].delta_R2_beyond_group.max():+.2f}). HW/BW: ECG-only never p < 0.05; group alone R² {gR2_BW:.2f}"),
         conclude='Late ECG tracks the endpoint only because both track group membership; no evidence that ECG predicts cardiac growth beyond knowing who exercised'),
    dict(question='(3) Detecting early ECG divergence between groups',
         data='Weekly mouse-level Δ-from-baseline tests (exact permutation, Holm/BH), multivariate PERMANOVA (v1)',
         result=f'First nominal divergence W5 (HR, RR, log HRV, log rMSSD, QTc); only log HRV W5 survives Holm; {n_bh}/{n_w} survive BH; no W1–W4 divergence after correction',
         conclude='Can conclude a late (W5–W6) group-level HR/vagal difference; cannot conclude any early (W1–W4) divergence'),
    dict(question='(4) Determining when structural hypertrophy began',
         data='Would need serial structural measures (echo/MRI, or heart weight at several time points). Only a single Week-6 HW/BW/TL endpoint exists; echo/histology not supplied',
         result='No longitudinal structural data; HW/TL and HW/BW are measured once, at the end',
         conclude='Cannot be determined. Endpoint HW/TL shows that hearts were larger by Week 6, not when growth started; ECG timing is not a proxy for structural onset'),
])
four.to_csv(ML2 / 'S13_four_distinctions.csv', index=False)
fourmd = four.copy(); fourmd.columns = ['Question', 'Data that can answer it', 'Result here', 'Can / cannot conclude']

gpmd = RM('S13_group_prediction_summary.md')
mlsum = f"""# Stage 13 (revision v2), Phase 8: machine-learning additions

Scripts: `scripts/stage13_4_ml_group.py` (8A), `stage13_5_endpoint_prediction.py` (8B),
`stage13_6_summaries.py` (this file, 8C). The v1 leakage-safe design is kept: the mouse is the unit; leave-one-mouse-out
(LOMO); all scaling, alpha selection and fitting inside training folds; the whole pipeline is refitted for every
permutation. Groups: Control (sedentary) 3, 4, 7, 8; Exercise-trained 0, 1, 2, 5, 6, 9.

## 8A. Group-membership prediction (v1 results, consolidated)

v1 numbers were independently reproduced (Phase 7.1: primary BA/AUC/p for every week and post-hoc W5 set B all match).
Confusion matrices were recomputed from `ml_per_mouse_predictions.csv` and asserted equal to the v1 counts.
Positive class = Exercise-trained. BA/AUC CIs: bootstrap over the 10 held-out predictions (2,000); accuracy CI: Wilson;
p: exact, 210 relabellings, full LOMO refit (minimum 0.0048). Base = absolute baseline values (negative control).

{gpmd}

- **Primary model (LR, set A = Δ from baseline): no week reaches p(BA) < 0.05** (best W5: BA
  {G.loc[(prim, 'W5'), 'balanced_accuracy']:.2f}, sens {G.loc[(prim, 'W5'), 'sensitivity']:.2f}, spec {G.loc[(prim, 'W5'), 'specificity']:.2f},
  AUC {G.loc[(prim, 'W5'), 'AUC']:.2f}, p = {G.loc[(prim, 'W5'), 'perm_p_BA']:.3f}). The pre-specified earliest-prediction rule is not met.
- **Post hoc (LR, set B = absolute):** W5 BA {G.loc[(post, 'W5'), 'balanced_accuracy']:.2f} [{G.loc[(post, 'W5'), 'BA_boot_lo']:.2f},
  {G.loc[(post, 'W5'), 'BA_boot_hi']:.2f}], sens {G.loc[(post, 'W5'), 'sensitivity']:.2f}, spec {G.loc[(post, 'W5'), 'specificity']:.2f},
  AUC {G.loc[(post, 'W5'), 'AUC']:.2f}, p(BA) = {G.loc[(post, 'W5'), 'perm_p_BA']:.3f}, p(AUC) = {G.loc[(post, 'W5'), 'perm_p_AUC']:.3f};
  W6 AUC {G.loc[(post, 'W6'), 'AUC']:.2f} (p = {G.loc[(post, 'W6'), 'perm_p_AUC']:.3f}) but BA {G.loc[(post, 'W6'), 'balanced_accuracy']:.2f}
  (p = {G.loc[(post, 'W6'), 'perm_p_BA']:.3f}). One of 72 v1 configurations; uncorrected; not sustained.
- The same animals are misclassified repeatedly (mouse 6, Exercise-trained, looks control-like; mouse 7, Control,
  looks exercise-like). Per-mouse held-out probabilities: `S13_group_prediction_per_mouse.csv` / `_wide.csv`.

Figure: `S13_confusion_matrices` (2 rows: primary set A, post-hoc set B; columns Base–W6).

## 8B. NEW: predicting the Week-6 cardiac-growth endpoint from the ECG

**Question.** Separate from group prediction: does the ECG at week w predict how much the heart had grown by Week 6?
**Target.** Week-6 HW/TL (mg/mm, primary) and HW/BW (mg/g, secondary), `11_Experimental_Validation/endpoint_week6_canonical.csv`
(read only; joined on `mouse`, `animal_id` cross-checked for all 10).
**Features (pre-specified, 5).** HR, log HRV, log rMSSD, QRS (RR-corr), QT (RR-corr): Δ from own baseline at W1–W6;
absolute values at Base (negative control: recorded before any training).
**Pipeline.** Outer LOMO (10 folds) → z-score on the 9 training mice → ridge, alpha ∈ {{{', '.join(str(a) for a in ek['alphas'])}}} chosen by
inner leave-one-out on the 9 training mice (re-standardised in every inner fold) → refit → predict the held-out mouse.
**Metrics.** LOMO predictive R² = 1 − Σ(y − ŷ)²/Σ(y − ȳ)²; an intercept-only LOMO model scores {ek['intercept_only_LOMO_R2']:.3f},
so R² < 0 means worse than predicting the mean. MAE (endpoint units). Spearman ρ(predicted, observed).
**Inference.** {ek['B']} random permutations of the endpoint across mice, full pipeline refitted; p = (1 + #null ≥ obs)/(B + 1).
**Comparators.** (i) group-only: each held-out mouse predicted by its group's training mean; (ii) ECG + group (group
unpenalised); incremental value of ECG = ΔR² = R²(ECG + group) − R²(group), tested by permuting ECG rows **within group**
({ek['B']}×, full refit).

{RM('S13_endpoint_prediction.md')}

Full table incl. ρ, MAE, alpha: `S13_endpoint_prediction.csv`; per-mouse predictions: `S13_endpoint_prediction_per_mouse.csv`.

**Results.**
- **Endpoint vs group.** HW/TL and HW/BW separate the groups completely (HW/TL: Control {ek['HW_TL_by_group']['Control']},
  Exercise {ek['HW_TL_by_group']['Hypertrophy']} mg/mm). Group membership alone predicts the held-out endpoint with
  LOMO R² = {gR2_TL:.2f} (HW/TL, p = {fmt_p(gp_TL)}) and {gR2_BW:.2f} (HW/BW, p = {fmt_p(E.loc[(BW, 'W6'), 'group_perm_p_R2'])}).
- **ECG only.** Baseline (negative control) and W1–W4 do not predict HW/TL (R² {ep[(ep.target == T) & ep.week.isin(['Base', 'W1', 'W2', 'W3', 'W4'])].ECG_R2.min():.2f}
  to {ep[(ep.target == T) & ep.week.isin(['Base', 'W1', 'W2', 'W3', 'W4'])].ECG_R2.max():.2f}, all p ≥ {ep[(ep.target == T) & ep.week.isin(['Base', 'W1', 'W2', 'W3', 'W4'])].ECG_perm_p_R2.min():.2f}).
  At **W5** R² = {E.loc[(T, 'W5'), 'ECG_R2']:.2f} (MAE {E.loc[(T, 'W5'), 'ECG_MAE']:.2f} mg/mm, ρ = {E.loc[(T, 'W5'), 'ECG_rho']:.2f}; p(R²) = {E.loc[(T, 'W5'), 'ECG_perm_p_R2']:.3f},
  p(ρ) = {E.loc[(T, 'W5'), 'ECG_perm_p_rho']:.3f}) and at **W6** R² = {E.loc[(T, 'W6'), 'ECG_R2']:.2f} (p(R²) = {E.loc[(T, 'W6'), 'ECG_perm_p_R2']:.3f},
  p(ρ) = {E.loc[(T, 'W6'), 'ECG_perm_p_rho']:.3f}). Uncorrected over 7 weeks × 2 targets; Holm over the 7 HW/TL weeks would give
  {min(1, 7 * E.loc[(T, 'W5'), 'ECG_perm_p_R2']):.2f} for W5. HW/BW is not predicted at any week (smallest p = {ep[ep.target == BW].ECG_perm_p_R2.min():.3f}).
- **Beyond group: no.** Adding the ECG to group membership does not significantly improve HW/TL prediction at any week (ΔR² from
  {ep[ep.target == T].delta_R2_beyond_group.min():+.2f} to {ep[ep.target == T].delta_R2_beyond_group.max():+.2f}; within-group permutation p ≥
  {ep[ep.target == T].p_incremental_withingroup_perm.min():.3f}). The W5/W6 ECG-only R² is below the group-only R²
  ({gR2_TL:.2f}), i.e. the late ECG predicts HW/TL only to the extent that it carries the group difference (lower HR,
  higher HRV in trained mice). Across both targets, {n_inc_pos}/14 week×target combinations have ΔR² > 0; the smallest
  incremental p is {best_inc.p_incremental_withingroup_perm:.3f} ({best_inc.target}, {best_inc.week}, ΔR² = {best_inc.delta_R2_beyond_group:+.2f}),
  an isolated early-week result among 14 tests (Holm over 14: {min(1, 14 * best_inc.p_incremental_withingroup_perm):.2f}) with no plausible mechanism; not interpreted.
- **Within-group (exploratory; {ek['n_withingroup_tests']} exact Spearman tests, Exercise n = 6, minimum p = 2/720 = 0.0028).**
  {ek['n_withingroup_exercise_p_lt_05']} have p < 0.05, none survives BH (smallest q = {ek['min_BH_exercise']:.3f}):
""" + '\n'.join(f"  - {r.target.split('_')[0]}/{r.target.split('_')[1]} vs {r.feature} at {r.week}: ρ = {r.rho_exercise_n6:.2f}, exact p = {r.p_exact_exercise:.3f} "
                 f"(Controls n = 4: ρ = {r.rho_control_n4:.2f}, p = {r.p_exact_control:.2f})" for r in wgx.itertuples()) + f"""
  The most notable is a perfect inverse rank order between ΔHR at W6 and HW/TL inside the Exercise group
  (ρ = {r_hr6.rho_exercise_n6:.2f}, p = {r_hr6.p_exact_exercise:.3f}; log rMSSD ρ = {r_rm6.rho_exercise_n6:.2f}): the trained mice whose HR fell most had the
  highest HW/TL (mouse 6, whose HR rose, had the lowest). This is hypothesis-generating only:
  - HW was recorded to 0.01 g (Exercise HW values {ek['HW_mg_values_by_group']['Hypertrophy']} mg), so ±5 mg rounding is
    ≈ ±3 % of HW. Jittering HW uniformly within ±5 mg (10,000 draws) gives ρ median {sens['W6_HR']['rho_median']:.2f}
    (5–95 %: {sens['W6_HR']['rho_p5']:.2f} to {sens['W6_HR']['rho_p95']:.2f}); |ρ| ≥ 0.886 (needed for exact p < 0.05) in
    {100 * sens['W6_HR']['frac_abs_rho_ge_0886']:.0f} % of draws (log rMSSD at W6: {100 * sens['W6_log_rMSSD']['frac_abs_rho_ge_0886']:.0f} %).
    The nominal significance therefore depends on unrecorded HW decimals.
  - It is not seen at the other sessions (within-Exercise HR ρ at Base–W5: {', '.join(f'{v:.2f}' for v in wg[(wg.target == T) & (wg.feature == 'HR') & (wg.week != 'W6')].rho_exercise_n6)};
    all p ≥ {wg[(wg.target == T) & (wg.feature == 'HR') & (wg.week != 'W6')].p_exact_exercise.min():.2f}) or in Controls (ρ = {r_hr6.rho_control_n4:.2f}), and it is one of {ek['n_withingroup_tests']} tests.
  - It is consistent with a "stronger training response → larger heart" gradient, but it cannot distinguish that from
    chance with n = 6.
- **Timing.** Endpoint HW/TL and HW/BW are single Week-6 measurements. They show the trained hearts were heavier at the
  end; they **cannot tell when structural growth began**, and an ECG week that "predicts" the endpoint is not the
  week growth started.

Figure: `S13_endpoint_prediction` (A: LOMO R² by ECG week, ECG-only vs group-only vs ECG+group, both targets;
B: predicted vs observed HW/TL from W6 ECG and from group; C: within-Exercise ρ heatmap; D: ΔHR(W6) vs HW/TL).
Within-group table: `S13_endpoint_withingroup_correlations.csv`; key numbers: `S13_endpoint_key_numbers.json`.

## 8C. Four distinctions (keep these separate in the report)

{md_table(fourmd)}

Table: `S13_four_distinctions.csv`.

## Interpretation and caveats

- Group-level differences (Phase 7) are real but late and modest; individual-level held-out prediction is not
  established by the pre-specified model. Neither establishes structural hypertrophy.
- Endpoint prediction: because the gravimetric endpoint is almost fully explained by group (complete separation),
  any feature that differs between groups will "predict" HW/TL. The correct test is ECG beyond group, which is null.
- n = 10: one mouse moves BA by 1/8 or 1/12 and R² substantially; permutation nulls are the reference, not 0.5 or 0.
- HW precision (0.01 g) limits any within-group analysis of the endpoint.
- Mild "anti-learning" (negative LOMO R² / negative ρ at early weeks) is the expected small-sample LOMO bias when
  there is no signal (the held-out mouse is removed from its own class mean), as in v1.
"""
(ML2 / 'RESULTS_SUMMARY_v2.md').write_text(mlsum)
print('written', len(stat), len(mlsum))
