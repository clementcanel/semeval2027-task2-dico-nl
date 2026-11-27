## Learning-rate grid (seed 1, independent decoding)

| model | lr | best epoch | val F1 | val HardCons | dev F1 | dev HardCons |
|---|---|---|---|---|---|---|
| bart-large | 5e-06 * | 5 | 0.415 | 0.392 | 0.450 | 0.426 |
| bart-large | 1e-05 | 3 | 0.346 | 0.224 | 0.351 | 0.213 |
| bart-large | 2e-05 | 5 | 0.374 | 0.216 | 0.373 | 0.184 |
| deberta-v3-base | 1e-05 | 5 | 0.718 | 0.720 | 0.758 | 0.769 |
| deberta-v3-base | 2e-05 | 5 | 0.782 | 0.768 | 0.792 | 0.791 |
| deberta-v3-base | 3e-05 * | 5 | 0.814 | 0.816 | 0.811 | 0.830 |
| opt-125m | 1e-05 | 4 | 0.705 | 0.688 | 0.700 | 0.693 |
| opt-125m | 3e-05 * | 4 | 0.763 | 0.688 | 0.744 | 0.690 |
| opt-125m | 5e-05 | 4 | 0.734 | 0.720 | 0.724 | 0.708 |

\* selected by validation F1

## Main results (dev; mean ± std over seeds)

| system | decoding | seeds | weighted F1 | SoftCons | HardCons |
|---|---|---|---|---|---|
| baseline_features_lr | indep | – | 0.522 | 0.968 | 0.679 |
| baseline_features_lr | joint | – | 0.518 | 1.000 | 0.686 |
| baseline_length_rule | indep | – | 0.467 | 1.000 | 0.614 |
| baseline_majority | indep | – | 0.129 | 0.000 | 0.000 |
| baseline_random | indep | – | 0.256 | 0.206 | 0.061 |
| bart-large (lr 5e-06) | indep | 3 | 0.412 ± 0.039 | 0.531 ± 0.077 | 0.345 ± 0.078 |
| bart-large (lr 5e-06) | joint | 3 | 0.473 ± 0.039 | 1.000 ± 0.000 | 0.615 ± 0.051 |
| deberta-v3-base (lr 3e-05) | indep | 3 | 0.811 ± 0.008 | 0.887 ± 0.004 | 0.828 ± 0.008 |
| deberta-v3-base (lr 3e-05) | joint | 3 | 0.812 ± 0.011 | 0.928 ± 0.010 | 0.851 ± 0.015 |
| opt-125m (lr 3e-05) | indep | 3 | 0.738 ± 0.006 | 0.757 ± 0.010 | 0.691 ± 0.009 |
| opt-125m (lr 3e-05) | joint | 3 | 0.752 ± 0.009 | 0.905 ± 0.018 | 0.782 ± 0.006 |
