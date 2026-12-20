# ECG analysis scripts

Run `python run_all.py --list` from the repository root to see the execution order. The numbers in filenames correspond to the original research stages. Some stages share a module, so alphabetical order differs from execution order.

| Stage | Files | Purpose |
| --- | --- | --- |
| 1–2 | `stage1_audit.py`, `readx.py`, `stage2_*.py` | Check labels, reconcile exports, filter segments and calculate mouse-week medians. |
| 3–4 | `stage3_4_*.py` | Estimate group differences, test permutations and summarize changes over time. |
| 5–6 | `stage5_6_*.py` | Evaluate logistic regression, linear SVM and random forests with an entire mouse held out. |
| 8 | `stage8_model.py` | Compare time-response curves using AICc and bootstrap estimates. |
| 12 | `stage12_*.py` | Link ECG summaries to endpoint measurements, check input consistency and assemble an integrated dataset. |
| 13 | `stage13_*.py` | Recheck earlier results, correct for multiple testing and compare endpoint prediction models. |
| 18–19 | `stage18_*.py`, `stage19_*.py` | Assess recording order, sensitivity to individual animals, calibration and exploratory feature sets. |

The runner sets the workspace and input paths. Running individual modules directly may write outputs or fail if previous stages have not run. For a check that needs no study data, use `python verify_results.py` from the repository root.
