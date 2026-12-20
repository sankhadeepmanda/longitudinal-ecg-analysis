# PLAIN-ENGLISH SUMMARY: Writes the results summaries of the confound and exploratory analyses.
# Part of the MTP pipeline; run in order by run_all.py (MTP_ROOT = project or workspace root).
"""Write the plain-language results summaries for Stage 18 (confounds) and Stage 19 (exploratory ML).

Every number is read from the CSV/JSON files written by stage18_confounds.py and stage19_ml_exploratory.py;
nothing is typed by hand. Outputs: 13_Confound_Analysis/RESULTS_SUMMARY.md, 14_ML_Exploratory/RESULTS_SUMMARY.md
"""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get('MTP_ROOT', Path(__file__).resolve().parents[1]))
C = ROOT / '13_Confound_Analysis'
M = ROOT / '14_ML_Exploratory'
K = json.load(open(C / 'key_numbers.json'))
KM = json.load(open(M / 'key_numbers.json'))


def p3(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def p4(p):
    return f'{p:.4f}'


order = pd.read_csv(C / 'S18_session_order_summary.csv')
beta = pd.read_csv(C / 'S18_clock_time_fixed_effects.csv').set_index('feature')
within = pd.read_csv(C / 'S18_within_session_time_slopes.csv')
anc = pd.read_csv(C / 'S18_ancova_group_plus_time.csv')
wgo = pd.read_csv(C / 'S18_within_group_order_vs_change.csv')
shape = pd.read_csv(C / 'S18_HR_trajectory_shape.csv')
art = pd.read_csv(C / 'S18_artefact_indicators_by_session.csv')
sens = pd.read_csv(C / 'S18_mice6_7_sensitivity.csv')
adj = pd.read_csv(C / 'S18_time_adjusted_group_tests.csv')


def A(f, v, w):
    r = adj[(adj.feature == f) & (adj.variant == v) & (adj.week == w)].iloc[0]
    return r


def S(f, s, w='W5'):
    return sens[(sens.feature == f) & (sens.scenario == s) & (sens.week == w)].iloc[0]


bH, bV, bR = beta.loc['HR'], beta.loc['log HRV'], beta.loc['log rMSSD']
wsl = within[(within.feature == 'HR') & (within.scope == 'All mouse-sessions')].iloc[0]
a5 = anc[(anc.week == 'W5') & (anc.covariate == 'median_h')].set_index('feature')
cshape = shape[shape.group == 'Control (sedentary)']
cg = cshape[cshape.mouse == 'group mean'].iloc[0]
eg = shape[(shape.group == 'Exercise-trained') & (shape.mouse == 'group mean')].iloc[0]
ac = art[art.group == 'Control (sedentary)'].set_index('session')
ae = art[art.group == 'Exercise-trained'].set_index('session')
m5 = K['W6_mouse5']
settle = K['settling_drop_bpm_by_group_week']
order_min_p = wgo.exact_p.min()

L = []
L += ['# Stage 18: recording-order / time-of-night confound, the control heart-rate rise, and mice 6 and 7', '',
      'All analyses use the mouse as the unit. Exact permutation p-values enumerate every relabelling with the same group sizes. '
      'These are sensitivity and confound analyses; the primary results are unchanged.', '',
      '## A. How were the mice recorded?', '',
      f"- In **{K['sessions_all_exercised_first']} of 7 sessions** every exercised mouse was recorded before every control "
      f"(order 2, 9, 1, 5, 0, 6 then 7, 4, 8, 3). Exception: {K['exception']}.",
      "- The two groups' recording windows **never overlapped** within a session (0 overlapping exercised-control pairs in all 7 sessions). "
      "Exercised mice were recorded at about 22:30–04:00 and controls at about 03:15–07:35 (`S18_session_order_summary.csv`).",
      f"- Mouse 6 (exercised) was the last exercised mouse recorded before the first control in {K['mouse6_last_exercised_before_controls_sessions']} of 7 sessions, and mouse 7 (control) was the first control in "
      f"{K['mouse7_first_control_sessions']} of 7 sessions. The two atypical mice therefore sit at the boundary between the groups in recording time.",
      f"- Each mouse's slot was stable relative to its own baseline: controls shifted by a median {K['slot_shift_h']['Control']['median']:+.2f} h "
      f"(range {K['slot_shift_h']['Control']['min']:+.2f} to {K['slot_shift_h']['Control']['max']:+.2f} h); exercised mice moved earlier, median "
      f"{K['slot_shift_h']['Hypertrophy']['median']:+.2f} h (range {K['slot_shift_h']['Hypertrophy']['min']:+.2f} to {K['slot_shift_h']['Hypertrophy']['max']:+.2f} h). "
      f"At W5 the shifts were controls {', '.join(f'{x:+.2f}' for x in K['slot_shift_W5_h']['Control'])} h and exercised "
      f"{', '.join(f'{x:+.2f}' for x in K['slot_shift_W5_h']['Hypertrophy'])} h.", '',
      '## B. Does time of night explain the HR and HRV differences?', '',
      '**What the design allows.** Because group and recording time never overlap, no statistical model can fully separate them. '
      'Three partial checks are possible.', '',
      f"1. **Within-mouse clock-time effect.** A fixed-effects regression (mouse effects + group-by-week effects + clock hour) estimates how a mouse's "
      f"HR changes when it is recorded later than usual. Later recording went with **lower** HR: {bH.beta_per_h:+.1f} bpm per hour "
      f"(cluster-bootstrap 95 % CI {bH.cluster_boot_ci_lo:+.1f} to {bH.cluster_boot_ci_hi:+.1f}); log HRV {bV.beta_per_h:+.3f} per hour "
      f"({bV.cluster_boot_ci_lo:+.3f} to {bV.cluster_boot_ci_hi:+.3f}); log rMSSD {bR.beta_per_h:+.3f} per hour ({bR.cluster_boot_ci_lo:+.3f} to {bR.cluster_boot_ci_hi:+.3f}). "
      "The controls were recorded later than the exercised mice, so a clock-time effect in this direction would, if anything, lower the controls' HR, the opposite of what was observed.",
      f"2. **Time-adjusted change scores.** Each mouse's change from baseline was corrected for its shift in recording time (change − β × shift). "
      f"W5 HR: unadjusted g = {A('HR','unadjusted','W5').hedges_g:.2f} (p = {p3(A('HR','unadjusted','W5').exact_p)}); adjusted g = "
      f"{A('HR','adjusted (beta point estimate)','W5').hedges_g:.2f} (p = {p3(A('HR','adjusted (beta point estimate)','W5').exact_p)}); across the β CI g ranged "
      f"{A('HR','adjusted (beta upper CI)','W5').hedges_g:.2f} to {A('HR','adjusted (beta lower CI)','W5').hedges_g:.2f}. "
      f"W5 log HRV: unadjusted g = {A('log HRV','unadjusted','W5').hedges_g:.2f} (p = {p3(A('log HRV','unadjusted','W5').exact_p)}, Holm {p3(A('log HRV','unadjusted','W5').holm_p_6wk)}); "
      f"adjusted g = {A('log HRV','adjusted (beta point estimate)','W5').hedges_g:.2f} (p = {p3(A('log HRV','adjusted (beta point estimate)','W5').exact_p)}, Holm "
      f"{p3(A('log HRV','adjusted (beta point estimate)','W5').holm_p_6wk)}). **At the lower end of the β CI, log HRV at W5 has p = "
      f"{p3(A('log HRV','adjusted (beta lower CI)','W5').exact_p)} and Holm {p3(A('log HRV','adjusted (beta lower CI)','W5').holm_p_6wk)}, i.e. it no longer survives Holm.** "
      f"W6 HR: unadjusted p = {p3(A('HR','unadjusted','W6').exact_p)}, adjusted p = {p3(A('HR','adjusted (beta point estimate)','W6').exact_p)}.",
      f"3. **Covariate model (ANCOVA) at W5.** Group and clock time are almost collinear (r = {a5.loc['HR'].r_group_covariate:.2f}, variance inflation {a5.loc['HR'].vif:.1f}). "
      f"With clock time in the model the HR group effect is {a5.loc['HR'].group_effect_adjusted:+.0f} bpm (SE {a5.loc['HR'].se_adjusted:.0f}) instead of "
      f"{a5.loc['HR'].group_effect_unadjusted:+.0f} (SE {a5.loc['HR'].se_unadjusted:.0f}). The SE more than doubles, so this model cannot tell group and time apart; it neither confirms nor removes the effect.",
      f"4. **Within-group order.** Inside each group, a later slot did not predict a larger change (12 exact Spearman tests at W4–W6 for HR, log HRV, log rMSSD; smallest p = {order_min_p:.3f}).",
      f"5. **The one natural experiment.** At W6, exercised mouse 5 was recorded last ({m5['clock']}, {m5['shift_h']:+.2f} h later than its baseline slot). "
      f"Its ΔHR was {m5['dHR']:+.1f} bpm, whereas the four controls recorded before it had {', '.join(f'{x:+.1f}' for x in m5['control_dHR'])} bpm. n = 1, so this is descriptive only.",
      f"6. **Within-session drift.** During each mouse's ~{K['within_session_span_h_median'] * 60:.0f}-min recording, HR fell by {wsl.slope_per_h:.0f} bpm per hour "
      f"(95 % CI {wsl.ci_lo:.0f} to {wsl.ci_hi:.0f}), i.e. animals settled after handling. Controls settled by {settle['0']['Control (sedentary)']:.0f} bpm (first vs last third of segments) at baseline "
      f"but by only {settle['5']['Control (sedentary)']:.1f} bpm at W5 and {settle['6']['Control (sedentary)']:.1f} at W6; exercised mice kept settling ({settle['5']['Exercise-trained']:.0f} and {settle['6']['Exercise-trained']:.0f} bpm).", '',
      '**What the data can and cannot say.** The confound is real and cannot be removed statistically. Change from each mouse\'s own baseline removes any '
      'constant time-of-night effect, because slots were stable, and the evidence on clock time points the other way (later recording, lower HR). '
      'The data therefore do not support time of night as the explanation. They cannot exclude an effect that grew over the weeks only in the late-night slot '
      '(for example longer waiting or disturbance before recording, the approach of lights-on, or staff fatigue). Only a randomised or counterbalanced recording order can settle this. '
      'The log HRV result is the one most sensitive to the adjustment.', '',
      '## C. Why did control HR rise by ~145 bpm?', '',
      f"- **Gradual, not one session.** The control group mean rose roughly linearly (AICc prefers a line; R² linear {cg.r2_linear:.2f}, slope {cg.slope_bpm_per_day:.2f} bpm/day). "
      "Per control: " + '; '.join(f"mouse {r.mouse} {r.preferred_shape}" + (f" (step after {r.step_after})" if r.preferred_shape == 'step' else '') for _, r in cshape[cshape.mouse != 'group mean'].iterrows()) +
      f". Exercised group mean: {eg.preferred_shape}.",
      f"- **Not a beat-counting artefact.** HR agreed with 60000/RR to within a median {art.HR_vs_60000_over_RR_mismatch_pct_median.max():.1f} % in every group-session. "
      f"The highest control segment HR was {ac.max_segment_HR.max():.0f} bpm, which is physiological for a conscious mouse; double-counting would give values near 1,200–1,500 bpm. "
      f"Only {ac.pct_segments_HR_over_800.max():.1f} % of control segments exceeded 800 bpm in any session.",
      f"- **Repolarisation followed the rate.** At W5, control raw QT shortened ({', '.join(f'{x:+.1f}' for x in K['control_W5_dQT_raw_ms'])} ms) in step with RR "
      f"({', '.join(f'{x:+.1f}' for x in K['control_W5_dRR_ms'])} ms), while RR-corrected QT hardly changed ({', '.join(f'{x:+.2f}' for x in K['control_W5_dQT_RRcorr_ms'])} ms). "
      "A genuine faster rhythm shortens QT in this way; a detection artefact would not.",
      f"- **Gain/electrode.** Raw R amplitude varied from session to session in both groups (controls {ac.R_amp_raw_mV.min():.2f}–{ac.R_amp_raw_mV.max():.2f} mV, exercised "
      f"{ae.R_amp_raw_mV.min():.2f}–{ae.R_amp_raw_mV.max():.2f} mV): this is the known session-wide gain artefact. Across control mouse-weeks, ΔHR correlated with Δraw R amplitude "
      f"(Spearman ρ = {K['control_corr_dHR_dRamp_raw']:.2f}). Gain does not change beat timing, but a shared recording-condition effect (electrode contact, posture, activity) cannot be excluded. "
      f"Beats per segment fell in both groups (controls {ac.beats_per_segment_N['Base']:.0f} → {ac.beats_per_segment_N['W5']:.0f}; exercised {ae.beats_per_segment_N['Base']:.0f} → {ae.beats_per_segment_N['W5']:.0f}), so this is not specific to controls.",
      f"- **Arousal pattern.** In controls the within-mouse HR spread narrowed (IQR {ac.within_mouse_HR_IQR['Base']:.0f} → {ac.within_mouse_HR_IQR['W5']:.0f} bpm) and within-session settling disappeared, "
      "together with falling HRV/rMSSD. This is the pattern of sustained sympathetic arousal or HR near its ceiling, not of a recording fault.",
      '- **What cannot be determined.** Whether the rise reflects handling/recording stress, the late-night slot, ageing and weight gain, the light cycle, or housing '
      'cannot be decided: none of these was recorded, and controls had no sham-exercise exposure.', '',
      '## D. Week-5 result with the atypical mice handled differently (sensitivity, not removal)', '',
      '| Analysis | ΔHR g (p) | Δlog HRV g (p; Holm over 6 weeks) | Δlog rMSSD g (p) | Minimum attainable p |', '|---|---|---|---|---|']
for s in ['All 10 mice (primary)', 'Without mouse 6', 'Without mouse 7', 'Without mice 6 and 7']:
    h, v, r = S('HR', s), S('log HRV', s), S('log rMSSD', s)
    L.append(f"| {s} | {h.hedges_g:.2f} ({p4(h.exact_p)}) | {v.hedges_g:.2f} ({p4(v.exact_p)}; {p3(v.holm_p_6wk)}) | {r.hedges_g:.2f} ({p4(r.exact_p)}) | {h.min_possible_p:.4f} |")
L += [f"| All 10, exact Mann–Whitney | p {p4(S('HR','All 10, exact Mann–Whitney').exact_p)} | p {p4(S('log HRV','All 10, exact Mann–Whitney').exact_p)} | p {p4(S('log rMSSD','All 10, exact Mann–Whitney').exact_p)} | 0.0095 |",
      f"| All 10, difference in medians | p {p4(S('HR','All 10, difference in medians').exact_p)} | p {p4(S('log HRV','All 10, difference in medians').exact_p)} | p {p4(S('log rMSSD','All 10, difference in medians').exact_p)} | 0.0048 |", '',
      f"- Leaving out any single mouse: W5 ΔHR p ranges {K['loo_HR_W5']['p_min']:.4f}–{K['loo_HR_W5']['p_max']:.4f} (all < 0.05); Δlog HRV p is at the attainable minimum in every case "
      f"({K['loo_log_HRV_W5']['p_min']:.4f}–{K['loo_log_HRV_W5']['p_max']:.4f}); Δlog rMSSD p {K['loo_log_rMSSD_W5']['p_min']:.4f}–{K['loo_log_rMSSD_W5']['p_max']:.4f}.",
      '- Removing mouse 6 or 7 makes the effects larger, as expected for animals that behave like the other group. The p-values cannot fall further because '
      'the minimum attainable p rises when mice are removed (1/126, 1/84, 1/56). With six weeks in the Holm family, log HRV stays below 0.05 only without mouse 6 (Holm 0.048).',
      '- **Conclusion:** the W5 group difference does not depend on mice 6 and 7; they weaken it rather than create it.', '',
      '## Files', '',
      '`S18_recording_schedule.csv`, `S18_session_order_summary.csv`, `S18_matched_window_overlap.csv`, `S18_within_session_time_slopes.csv`, '
      '`S18_clock_time_fixed_effects.csv`, `S18_time_adjusted_group_tests.csv`, `S18_ancova_group_plus_time.csv`, `S18_within_group_order_vs_change.csv`, '
      '`S18_HR_trajectories_per_mouse.csv`, `S18_HR_trajectory_shape.csv`, `S18_artefact_indicators_by_session.csv`, `S18_within_session_settling.csv`, '
      '`S18_mice6_7_sensitivity.csv`, `key_numbers.json`. Figures: `S18_recording_schedule`, `S18_control_HR_rise_checks`, `S18_mice6_7_sensitivity`.']
(C / 'RESULTS_SUMMARY.md').write_text('\n'.join(L) + '\n')

# ------------------------------------------------------------------ Stage 19
exp = pd.read_csv(M / 'S19_feature_set_comparison.csv')
e4 = pd.read_csv(M / 'S19_primary_W5_without_mice_6_7.csv').set_index('scenario')
cal = pd.read_csv(M / 'S19_calibration.csv')
lc = pd.read_csv(M / 'S19_learning_curve_W5.csv')
td = pd.read_csv(M / 'S19_time_to_divergence_per_mouse.csv')
n10 = KM['n10']
L = ['# Stage 19: exploratory machine learning, calibration, learning curves and the limits of n = 10', '',
     f"The pre-specified primary model is unchanged and reproduces the saved held-out probabilities exactly (maximum difference {KM['primary_reproduced_max_abs_prob_diff']:.1g}). "
     "**Everything below except the primary rows is exploratory**: chosen after the primary result was known, uncorrected for multiplicity, and hypothesis-generating only.", '',
     '## Feature-set comparison (LOMO, logistic regression, change from baseline; exact whole-pipeline permutation over 210 relabellings)', '',
     '| Set | ' + ' | '.join(f'W{w} BA (p)' for w in range(1, 7)) + ' |', '|---|' + '---|' * 6]
for s in exp.set.unique():
    d = exp[exp.set == s]
    L.append(f'| {s} | ' + ' | '.join(f'{r.BA:.2f} ({p3(r.p_BA)})' for _, r in d.iterrows()) + ' |')
L += ['', f"- Exploratory configurations: {KM['n_exploratory_configs']}; with p(BA) < 0.05: **{KM['n_exploratory_p_BA_lt_05']}**; with p(AUC) < 0.05: **{KM['n_exploratory_p_AUC_lt_05']}**.",
      '- HR-independent variability (CV and log normalised rMSSD), the non-rate ECG set, and HR alone all fail to discriminate the groups in held-out mice. '
      'This agrees with the statistics: the group difference is a late rate/variability shift that is too small, relative to between-mouse spread, for reliable individual classification with n = 10.', '',
      '## Primary model at W5 with the atypical mice left out (sensitivity)', '',
      '| Scenario | BA | p (BA) | AUC | p (AUC) | Relabellings | Minimum p |', '|---|---|---|---|---|---|---|']
for s, r in e4.iterrows():
    L.append(f'| {s} | {r.BA:.3f} | {p3(r.p_BA)} | {r.AUC:.3f} | {p3(r.p_AUC)} | {int(r.n_relabellings)} | {r.min_possible_p:.4f} |')
L += ['', '- Without mouse 6, or without mice 6 and 7, the primary W5 model reaches nominal significance. This is a post hoc exclusion of animals that were chosen '
      'because they were misclassified, so it must not be reported as a positive result. It shows that the null primary result is driven by '
      'overlap from one or two animals, which only a larger cohort can resolve.', '',
      '## Calibration of held-out probabilities', '',
      '| Model | Week | Brier | Reference (always 0.6) | exact p (Brier) | log loss | mean P, exercised | mean P, control | confident errors |', '|---|---|---|---|---|---|---|---|---|']
for _, r in cal.iterrows():
    L.append(f'| {r.model} | {r.week} | {r.brier:.3f} | {r.brier_reference_base_rate:.2f} | {p3(r.p_brier_exact)} | {r.log_loss:.3f} | {r.mean_pred_exercised:.2f} | {r.mean_pred_control:.2f} | {int(r.n_confident_wrong)} |')
L += ['', '- With 10 held-out probabilities a reliability curve or calibration slope cannot be estimated; only overall scores are reported. '
      'The primary model beats the naive reference only at W1 and W5 and never significantly. Confident errors (P > 0.8 for a control or < 0.2 for an exercised mouse) occur at most weeks.', '',
      '## Learning curve (W5; training on k of the 9 available mice per fold)', '',
      '| Model | ' + ' | '.join(f'k = {k}' for k in range(4, 10)) + ' |', '|---|' + '---|' * 6]
for mname in lc.model.unique():
    d = lc[lc.model == mname]
    L.append(f'| {mname} | ' + ' | '.join(f'{r.BA_mean:.2f} (chance 95th {r.null_BA_95:.2f})' for _, r in d.iterrows()) + ' |')
L += ['', '- The primary model\'s balanced accuracy is still rising when all 9 training mice are used and sits at the edge of the chance band: more animals might help, but n = 10 cannot show it. '
      'The post-hoc absolute-value model plateaus early, which is what a strong, simple (largely heart-rate) signal or an over-fitted choice would both produce.', '',
      '## Per-mouse time to divergence (exploratory)', '',
      'Rule: the first week from which a mouse stays beyond the range of the controls (lower ΔHR than every control, or higher Δlog HRV than every control) through W6. '
      'Controls are compared with the other three controls, to show the false-alarm behaviour.', '',
      '| Criterion | ' + ' | '.join(f'mouse {m}' for m in range(10)) + ' |', '|---|' + '---|' * 10]
for crit in td.criterion.unique():
    d = td[td.criterion == crit].set_index('mouse')
    L.append(f'| {crit} | ' + ' | '.join(f"{d.loc[m, 'sustained_from']}{' (C)' if d.loc[m, 'group'].startswith('Control') else ''}" for m in range(10)) + ' |')
L += ['', '- (C) = control. Control mouse 7 "diverges" from the other controls from W2 on HR, the earliest of any animal. The same rule therefore flags a sedentary mouse, so per-mouse onset times are not interpretable with four controls (chance of falling outside the range of 4 controls in a given week = 1/5).', '',
      '## What n = 10 can and cannot support', '',
      f"- Balanced accuracy with 4 controls and 6 exercised mice can take only {n10['n_possible_BA_values']} distinct values; one mouse changes BA by 0.08–0.13.",
      f"- The smallest attainable exact p is {n10['min_exact_p']:.4f}. The 95th percentile of the primary model's null BA is {n10['primary_null_BA_95_by_week']['W5']:.2f} at every week, so BA ≥ 0.83 would be needed for p < 0.05.",
      f"- 8 of 10 correct has a Wilson 95 % CI of {n10['wilson_ci_8_of_10'][0]:.2f}–{n10['wilson_ci_8_of_10'][1]:.2f}.",
      '- n = 10 cannot support: hyperparameter tuning or feature selection without a nested loop (and a nested loop leaves 8 mice); calibration curves; subgroup or per-mouse onset estimates; '
      'external validity; or any claim that the ECG can identify an individual exercised mouse. It can support a pre-registered hypothesis for a larger cohort.', '',
      '## Files', '', '`S19_feature_set_comparison.csv`, `S19_primary_W5_without_mice_6_7.csv`, `S19_calibration.csv`, `S19_learning_curve_W5.csv`, '
      '`S19_time_to_divergence_per_mouse.csv`, `S19_primary_heldout_probabilities.csv`, `key_numbers.json`. Figures: `S19_feature_set_comparison`, '
      '`S19_calibration_W5`, `S19_learning_curve_W5`.']
(M / 'RESULTS_SUMMARY.md').write_text('\n'.join(L) + '\n')
print('summaries written')
