# Experiments

Chronological. ROC AUC is the test score, averaged over the benchmark's train/test splits
(split seed = repeat index) unless stated. Settings by name: `stumps` 10 x 4 leaves lr 0.5,
`fast` 30 x 15 lr 0.2, `medium` 80 x 31 lr 0.08, `wide` 80 x 63 lr 0.1, `small_slow` 300 x 7
lr 0.05, `long` 200 x 31 lr 0.1, `long_wide` 200 x 63 lr 0.05, `longer` 500 x 63 lr 0.05.
"Ratio" = HGB fit time / library fit time at the same setting, geometric mean over the 8
settings (> 1 means the library is faster).

E1 to E5 and E13 used preprocessing and settings that were later replaced, and their results
are no longer in the PR (they are in its git history). The final results are E21 to E23.

## E1. First run, intel-laptop, passive wait (2026-10-08)

160 cases (5 classification datasets x 8 settings x 4 libraries), "hgb" preprocessing (native
categoricals capped at 252 for every library), no L2, ~1h50, no failures. XGBoost with
`min_child_weight=1e-3` (ogrisel's choice).

| dataset | XGBoost ratio [min, max] | LightGBM ratio |
|---|---|---|
| bank_marketing (36k x 16) | 1.9x [1.7, 2.5] | 2.3x [2.1, 2.9] |
| amazon_employee_access (26k x 9) | 1.7x [1.5, 1.8] | 2.5x [1.6, 3.1] |
| kick (58k x 32) | 1.4x [1.3, 1.6] | 2.0x [1.9, 2.4] |
| kddcup09_churn (40k x 207) | 1.2x [0.9, 2.2] | 2.1x [1.8, 2.3] |
| covtype (465k x 12, 7 classes) | 1.4x [1.1, 1.5] | 1.8x [1.3, 2.0] |

covtype `longer`: HGB 163s, XGBoost 106s, LightGBM 82s per fit. HGB `stumps` on covtype: 0.685
(others 0.82 to 0.87). The probe dropped a 1000-tree setting (HGB 450s per covtype fit,
overfit elsewhere) and added `small_slow` (10 small trees beat every wide setting on
kddcup09_churn).

## E2. Forced active wait, intel-laptop (2026-10-09)

Same 120 OpenMP cases with `GOMP_SPINCOUNT=300000`, `KMP_BLOCKTIME=200ms`: ~30 min vs 1h50.
Speed-up from active wait (geomean [min, max]):

| dataset | HGB | XGBoost | LightGBM |
|---|---|---|---|
| bank_marketing | 6.1x [1.1, 11.5] | 5.8x [1.3, 10.8] | 6.1x [1.3, 10.9] |
| amazon_employee_access | 6.2x [1.3, 11.6] | 3.8x [1.4, 5.6] | 5.0x [1.4, 7.6] |
| kick | 3.9x [0.8, 8.4] | 3.2x [1.2, 4.9] | 3.9x [1.1, 6.9] |
| kddcup09_churn | 2.6x [0.9, 3.9] | 2.1x [1.0, 2.9] | 2.8x [1.1, 4.1] |
| covtype | 3.4x [1.0, 5.3] | 2.7x [1.3, 3.8] | 3.1x [1.3, 4.4] |

HGB bank_marketing `longer`: 18.9s to 1.7s. ROC AUC changes by at most 0.007.

## E3. HGB (PR) on intel-laptop (2026-10-09)

80 cases (both wait policies), ~20 min. Without active wait: 1.8x to 6x faster than released,
faster than LightGBM on 4 of 5 (covtype `longer`: released 163s, PR 36s, LightGBM 82s). With
active wait: 1.0x to 1.5x faster than released.

`tree_n_threads` from the records (kddcup09_churn): 16 for both builds with active wait; the PR
picks 4 without it, and its gain there is mostly apply split (`longer`: 5.06s to 0.39s) and
split finding (7.45s to 2.34s).

## E4. kddcup09_churn back to back: 1.9.1 vs `main` vs PR (2026-10-09)

16 cases (8 settings x 2 policies), 10 repeats, same session on intel-laptop, records deleted
afterwards. With active wait (median):

| setting | 1.9.1 | `main` | PR | `main` / PR |
|---|---|---|---|---|
| stumps | 0.31s | 0.23s | 0.23s | 0.99x |
| fast | 0.50s | 0.43s | 0.46s | 0.94x |
| medium | 0.99s | 1.01s | 1.00s | 1.01x |
| wide | 1.34s | 1.25s | 1.39s | 0.89x |
| small_slow | 1.68s | 1.84s | 1.82s | 1.01x |
| long | 2.48s | 2.55s | 2.58s | 0.99x |
| long_wide | 3.58s | 3.62s | 3.52s | 1.03x |
| longer | 8.92s | 8.67s | 8.68s | 1.00x |

Without active wait: PR 1.2x to 2.4x faster than `main` on 7 of 8 (`longer` 30.3s to 12.9s),
`stumps` ~8% slower (0.260s vs 0.241s).

`wide` rerun, 20 repeats, `main` (`116ae1`) then PR (`3a7d42`): 1.348s [1.231 to 1.403] vs
1.356s [1.313 to 1.480], both 16 threads. Histograms 0.711 vs 0.757s, apply split 0.085 vs
0.059s, the rest the same. Records in `raw/kddcup_wide_check_records/`.

## E5. Regression and the GNR, old preprocessing (2026-10-09)

Added ames_housing, california_housing, medical_charges_nominal, year_prediction_msd with R2.
XGBoost `min_child_weight=20` is an exact match of 20 samples per leaf for squared error
(hessian 1). GNR: 288 `gbdt` + 72 PR cases at its default active wait. The first GNR
ames_housing run failed on a stale data cache (see traps.md).

## E6. Why CatBoost wins on kddcup09_churn (local, 2026-10-09)

`scripts/experiments/ablation.py`, 3 splits, std ~0.005 to 0.01:

| variant | `small_slow` | `wide` |
|---|---|---|
| CatBoost (benchmark) | 0.738 | 0.730 |
| HGB / LightGBM / XGBoost (benchmark) | 0.692 / 0.701 / 0.671 | 0.670 / 0.680 / 0.637 |
| HGB, categoricals as plain numbers | 0.735 | 0.721 |
| HGB, `TargetEncoder` | 0.737 | 0.724 |
| HGB, categoricals dropped | 0.714 | 0.699 |
| LightGBM / XGBoost, plain numbers | 0.726 / 0.736 | 0.713 / 0.719 |
| CatBoost, plain numbers | 0.725 | 0.716 |
| CatBoost, `l2_leaf_reg=0` | 0.737 | 0.719 |
| CatBoost, `random_strength=0` | 0.735 | 0.733 |
| HGB / LightGBM, L2 = 3 | 0.691 / 0.700 | 0.667 / 0.679 |
| XGBoost, `min_child_weight=20` | 0.674 | 0.647 |

Native only for columns with at most 50 categories (21 columns), plain numbers for the other 13:
0.733; up to 100: 0.722. 8 of the 13 are at the 252 cap.

## E7. Native + plain + target on kddcup09_churn (local)

`combined.py`, `small_slow` / `wide`:

| categorical features | HGB | LightGBM | XGBoost |
|---|---|---|---|
| native (benchmark) | 0.692 / 0.670 | 0.701 / 0.680 | 0.671 / 0.637 |
| plain | 0.735 / 0.721 | 0.726 / 0.713 | 0.736 / 0.721 |
| target | 0.737 / 0.725 | 0.738 / 0.727 | 0.736 / 0.727 |
| plain + target | 0.738 / 0.725 | 0.734 / 0.719 | 0.736 / 0.725 |
| native + target | 0.687 / 0.662 | 0.702 / 0.682 | 0.674 / 0.631 |
| native + plain + target | 0.686 / 0.662 | 0.702 / 0.683 | 0.674 / 0.631 |

CatBoost: 0.738 / 0.730. For XGBoost, adding plain copies to native + target changes nothing to
the 4th decimal.

## E8. skore's baseline on kddcup09_churn (local, `GOMP_SPINCOUNT=300000`)

`skrub_baseline.py`, skrub 0.11.0, raw data (no 252 cap):

| HGB setting | `tabular_pipeline`, raw data | HGB, "hgb" preprocessing |
|---|---|---|
| defaults, early stopping (skore's baseline) | 0.724 (11.3s/fit) | 0.679 (0.9s) |
| `small_slow` | 0.734 (15.5s) | 0.692 (3.1s) |
| `wide` | 0.715 (15.1s) | 0.670 (4.5s) |

`TableVectorizer.fit_transform`: 6.0s on 40k rows, 207 to 613 features (14 columns x 30
`StringEncoder` components). 20 of 34 categorical columns have at most 40 values; the largest
has 15,415.

## E9. `StringEncoder` vs `TargetEncoder` in `tabular_pipeline` (local)

`skrub_target.py`, `skrub_target_any.py`; default HGB / `wide` / `small_slow`, s per fit:

| dataset, categorical columns | > 40 `StringEncoder` (skore) | > 40 `TargetEncoder` | all `TargetEncoder` |
|---|---|---|---|
| kddcup09_churn | 0.725 / 0.715 / 0.733 (12 to 20s) | 0.731 / 0.725 / 0.736 (3 to 6s) | 0.734 / 0.726 / 0.740 (3 to 6s) |
| amazon_employee_access | 0.862 / 0.864 / 0.841 (3.5 to 7.4s) | 0.862 / 0.862 / 0.863 (0.7 to 1.4s) | 0.862 / 0.862 / 0.863 |
| kick | 0.774 / 0.774 / 0.772 (4.0 to 5.4s) | 0.773 / 0.776 / 0.772 (1.2 to 1.7s) | 0.772 / 0.773 / 0.772 |

Reference, native with 252 cap: amazon 0.843 / 0.848 / 0.843, kick 0.766 / 0.762 / 0.771.
This contradicted an earlier claim of mine that target encoding hurts on amazon_employee_access
(CatBoost's last place there came from the 252 cap, see E13).

## E10. `max_categories` sweep, HGB native splits (local)

`max_categories.py`, default HGB / `wide` / `small_slow`:

| cap | kddcup09_churn | amazon_employee_access | kick |
|---|---|---|---|
| 8 | 0.731 / 0.723 / 0.737 | 0.707 / 0.708 / 0.698 | 0.771 / 0.772 / 0.770 |
| 20 | 0.732 / 0.724 / 0.736 | 0.787 / 0.794 / 0.775 | 0.771 / 0.773 / 0.771 |
| 40 | 0.723 / 0.715 / 0.732 | 0.820 / 0.822 / 0.802 | 0.770 / 0.768 / 0.771 |
| 100 | 0.705 / 0.695 / 0.720 | 0.836 / 0.839 / 0.830 | 0.767 / 0.767 / 0.773 |
| 252 (repo) | 0.679 / 0.670 / 0.692 | 0.844 / 0.848 / 0.843 | 0.764 / 0.762 / 0.771 |
| all `TargetEncoder` | 0.734 / 0.726 / 0.740 | 0.862 / 0.862 / 0.863 | 0.772 / 0.773 / 0.772 |

Fit times barely change with the cap.

## E11. Cap 20 + target encoding (Arthur's idea, local)

`cap_plus_target.py`, default HGB / `wide` / `small_slow`:

| variant | kddcup09_churn | amazon_employee_access | kick |
|---|---|---|---|
| cap 20 + target | 0.735 / 0.723 / 0.739 | 0.871 / 0.868 / 0.868 | 0.772 / 0.772 / 0.772 |
| target only | 0.734 / 0.727 / 0.740 | 0.867 / 0.865 / 0.863 | 0.772 / 0.773 / 0.771 |
| cap 20 only | 0.731 / 0.724 / 0.736 | 0.789 / 0.794 / 0.775 | 0.774 / 0.773 / 0.771 |
| cap 252 + target | 0.671 / 0.665 / 0.686 | 0.857 / 0.859 / 0.861 | 0.764 / 0.758 / 0.770 |
| cap 252 only | 0.680 / 0.670 / 0.692 | 0.841 / 0.848 / 0.843 | 0.764 / 0.762 / 0.771 |

Became `hgb_target`. The target-encoded copy is fit on the uncapped string categories, with
missing values as their own category.

## E12. XGBoost `min_child_weight` with `hgb_target` (local)

`xgb_mcw.py`, `wide` / `small_slow`, mean ± std over 3 splits:

| `min_child_weight` | kddcup09_churn | amazon_employee_access | kick |
|---|---|---|---|
| 0.001 | 0.667 / 0.677 | 0.801 / 0.826 | 0.769 / 0.771 |
| 0.1 | 0.675 / 0.682 | 0.791 / 0.824 | 0.770 / 0.771 |
| 1 | 0.679 / 0.689 | 0.786 / 0.820 | 0.771 / 0.772 |
| 5 | 0.682 / 0.699 | 0.788 / 0.825 | 0.771 / 0.772 |

HGB, LightGBM and CatBoost reach ~0.739 on kddcup09_churn `small_slow`. Kept 1e-3 and
documented the gap (Arthur's choice).

## E13. Rerun with the new preprocessing (2026-10-09)

1,008 cases (intel-laptop 504 + 144 PR, GNR 288 + 72), no failures. Accuracy within ~0.01
across libraries except XGBoost (amazon, kddcup, ~0.04 lower) and CatBoost on covtype (~0.02
lower). CatBoost amazon_employee_access 0.809 to 0.870. HGB's best covtype dropped from 0.995
to 0.990, which led to E14.

## E14. The covtype drop (intel-laptop, then local)

Variants of the 2 categorical columns (`Soil_Type` 40 categories, `Wilderness_Area` 4), HGB at
500 x 63 leaves, 2 splits: old preprocessing 0.9968, `hgb_target` 0.9966, cap 20 alone 0.9968.
So not the cap. The benchmark's lower mean came from repeat 1 (split seed 1, `random_state=1`)
collapsing: 0.9755 on the laptop, 0.9819 on the GNR, same for released and PR, training ROC
AUC down too.

Leaf dumps (`covtype_leaf.py`, `covtype_first_trees.py`, `covtype_diag.py`): largest leaf per
tree goes from below 1 to 551 at tree 130 and 108,526 at tree 190; training loss rises from
tree 160. First big step: second tree of class 2, G = -8.0, H = 0.012.

## E15. Hessian scaling on covtype (intel-laptop)

`hgb_scaled.py`, `hgb_target`, split seed = `random_state` = 0, 1, 2:

| hessian | 200 x 63 | 500 x 63 |
|---|---|---|
| p(1 - p) (HGB) | 0.9920 / 0.9689 / 0.9926 | 0.9966 / 0.9755 / 0.9965 |
| K/(K - 1) p(1 - p) (LightGBM) | 0.9916 / 0.9917 / 0.9915 | 0.9960 / 0.9962 / 0.9962 |
| 2 p(1 - p) (XGBoost) | 0.9880 / 0.9878 / 0.9878 | 0.9937 / 0.9937 / 0.9936 |

## E16. 20 seeds on covtype (local, 3 processes x 4 threads, spinning)

`covtype_seeds.py`, lr 0.05, 63 leaves, 200 and 500 trees, no early stopping. Collapse = test
ROC AUC < 0.99. Raw: `raw/covtype_seeds_all.txt`.

| variant | collapses | largest leaf when collapsed |
|---|---|---|
| HGB, plain native (old preprocessing) | 5 of 20 | up to ~195,000 |
| HGB, `hgb_target` | 4 of 20 | ~220,000 to 240,000 |
| HGB with K/(K - 1), `hgb_target` | 2 of 20 (partly other seeds) | |

Collapsed seeds over both preprocessings: 1, 2, 5, 8, 9, 10, 14. Collapsed fits: 0.973 to 0.988
(seed 1 plain: partial, 0.9954, leaf 6,335). Normal fits: ~0.9966.

## E17. Step cap on covtype (local)

`hgb_capped.py` clips the raw Newton step at +-cap before the learning rate. First run with caps
100, 20, 5, 1 on seeds 1, 2, 5 (`raw/covtype_cap_first.txt`), then only cap 100 (Arthur: spare
electricity).

| seed (preprocessing) | no cap | 100 | 20 | 5 | 1 |
|---|---|---|---|---|---|
| 1 (`hgb_target`) | 0.9819 | 0.9968 | 0.9966 | 0.9967 | 0.9953 |
| 2 (plain) | 0.9872 | 0.9968 | 0.9967 | 0.9967 | 0.9957 |
| 5 (plain) | 0.9880 | 0.9969 | 0.9969 | 0.9969 | 0.9956 |
| 2 (`hgb_target`, stable) | 0.9965 | 0.9967 | 0.9967 | 0.9966 | 0.9951 |

Cap 100 on all 9 collapsed fits (plus seed 1 plain, partial): 0.9966 to 0.9969. The
fits that didn't collapse move by at most +-0.0004. With the cap, the largest leaf is exactly 5.0 (100 x lr 0.05) in
every fit: the first rare-class steps (~200 raw) are clipped too, which seems to be enough to
stop the cascade.

## E18. Step cap on OpenML multiclass datasets (local)

`multiclass_cap.py`, HGB defaults (lr 0.1, 31 leaves) except `max_iter=2000` and
`n_iter_no_change=20` (early stopping on the validation loss), 5 seeds, L2 = 0. Raw:
`raw/multiclass_cap_all.txt`.

| dataset | log loss, no cap to cap 100 | accuracy | trees | largest leaf, no cap |
|---|---|---|---|---|
| letter | 0.1293 to 0.1293 | 0.9641 | 110 | 2.7 |
| satimage | 0.2415 to 0.2415 | 0.9213 | 60 | 1.0 |
| pendigits | 0.0431 to 0.0431 | 0.9902 | 77 | 1.0 |
| connect-4 | 0.3476 to 0.3476 | 0.8643 | 733 | 1.7 |
| shuttle | 0.6898 to 0.0012 | 0.9806 to 0.9998 | 21 to 99 | 30,076 |

Identical seed by seed where nothing diverges.

## E19. Library defaults on shuttle, cap on binary datasets (local, `benchlock all`, 1 thread per process)

`defaults_and_binary.py`, 5 seeds. Raw: `raw/defaults_and_binary_all.txt`.

| shuttle, library defaults | test log loss | accuracy |
|---|---|---|
| HGB | 0.257 | 0.9933 |
| HGB + cap 100 | 0.0012 | 0.9998 |
| LightGBM | 2.784 | 0.9227 |
| XGBoost | 0.0009 | 0.9998 |
| CatBoost | 0.0004 | 0.9999 |

Same splits as E18, but true defaults (`n_iter_no_change=10`): HGB stops after ~11 trees with
leaves of ~5,000, so its log loss (0.257) is lower than in E18 (0.690), where 20 rounds of
patience let leaves reach 17,000 to 30,000.

Binary, HGB defaults: fraud ROC AUC 0.771 without cap, 0.956 with. kddcup09_churn,
bank_marketing, kick, amazon_employee_access: identical, largest leaf below 2.9. Reproducer
checked on 1.9.1: `n_iter_` 11, largest leaf 4,998, validation loss 0.47 at iteration 1 to 9.24
at 11, test log loss 0.213.

## E20. L2 study (local, `benchlock all`, 12 single-thread processes)

`l2_study.py`, L2 = 0 baselines reused from E16 to E19 (identical fits). Raw: `raw/l2_study.log`.

Covtype, the 10 diverging fits, 500 trees: L2 = 0 0.973 to 0.995; L2 = 0.1 0.9966 to 0.9970;
L2 = 1 0.9965 to 0.9967; cap 100 0.9966 to 0.9969. Largest leaf ~9 at L2 = 0.1, ~7 at 1. The 3
stable controls move by +-0.0002.

| defaults (5 seeds), (trees) | L2 = 0 | 0.1 | 1 | cap 100 |
|---|---|---|---|---|
| shuttle log loss | 0.257 (11) | 0.0012 (81) | 0.0007 (99) | 0.0012 (77) |
| fraud ROC AUC | 0.771 (11) | 0.947 (40) | 0.980 (51) | 0.956 (48) |
| 4 well-behaved binary | baseline | +-0.003 | +-0.001 to +0.003 | identical |

| multiclass, early stopping | L2 = 0 | 0.1 | 1 |
|---|---|---|---|
| letter | 0.129 (110) | 0.121 (234) | 0.120 (452) |
| satimage | 0.242 (60) | 0.235 (59) | 0.231 (71) |
| pendigits | 0.043 (77) | 0.039 (327) | 0.035 (1,049) |
| connect-4 | 0.348 (733) | 0.347 (754) | 0.341 (871) |

## E21. Final multithreaded results, L2 = 0.1 (2026-10-10, `benchlock all`)

`l2_regularization=0.1` for HGB, `reg_lambda=0.1` for XGBoost and LightGBM, CatBoost keeps
`l2_leaf_reg=3`. intel-laptop 504 + 144 PR cases, GNR 288 + 72, no failures. Every covtype
repeat 0.9965 to 0.9967 on both machines and builds. Numbers in findings 5 to 7 and the
dashboard.

## E22. Single thread on the GNR (2026-10-11, `benchlock all`)

288 cases, 96 orchestrators each pinned to one physical core and its NUMA node's memory
(`runs/run_single_thread.sh`), 37 min. Longest fit: CatBoost covtype `longer`, 655s.
`analyze_single.py`. Records got hardware hash `7e7d2b` (aliased).

| released HGB vs | 1 thread | 172 threads |
|---|---|---|
| LightGBM | 1.4x to 2.9x faster (as fast on year_prediction_msd) | 1.2x to 2.1x faster |
| XGBoost | up to 1.4x faster | 1.0x to 1.35x faster |
| CatBoost | 1.5x to 5.5x slower | 0.3x to 1.2x HGB's speed |

## E23. HGB (PR) single thread on the GNR (2026-10-12, `benchlock all`)

72 cases, 72 pinned processes (`runs/run_single_thread_pr.sh`), 13 min, separate clone with its
own `sklearn-src` built by `scripts/setup_sklearn_ref.sh`. `analyze_single_pr*.py`.

| dataset | released / PR, 1 thread (geomean [min, max]) | 172 threads |
|---|---|---|
| bank_marketing | 1.23 [1.10, 1.62] | 3.19 |
| amazon_employee_access | 1.23 [1.12, 1.54] | 4.42 |
| kick | 1.28 [1.07, 2.22] | 2.14 |
| kddcup09_churn | 1.22 [1.01, 1.64] | 1.64 |
| covtype | 1.20 [1.06, 1.41] | 1.28 |
| ames_housing | 1.07 [0.90, 1.17] | 2.90 |
| california_housing | 1.30 [1.12, 1.83] | 7.37 |
| medical_charges_nominal | 1.29 [1.10, 1.93] | 3.22 |
| year_prediction_msd | 1.56 [1.15, 2.69] | 1.18 |

PR HGB / library on 1 thread: LightGBM 0.65 to 2.68, XGBoost 0.70 to 1.16, CatBoost 0.17 to
0.43. Max score difference vs released per repeat: 3.7e-4. PR on 1 thread vs 172: faster on
bank_marketing, amazon_employee_access, ames_housing, california_housing (0.4x to 0.6x the
time), slower on kddcup09_churn, covtype, year_prediction_msd (2.3x to 4.6x).

## E24. HGB phase breakdown vs LightGBM, 1 thread (local, 2026-10-12, `benchlock all`)

Released HGB 1.9.1 and LightGBM 4.7.0 (`gbdt` env), `OMP_NUM_THREADS=1`, pinned to a P-core
(`taskset -c 2`), one fit each, `hgb_target` data with split seed 0. HGB phases from
`verbose=1`. `scripts/lightgbm_speed/breakdown.py`.

| case | HGB fit | histograms | find splits | apply splits | LightGBM | ratio |
|---|---|---|---|---|---|---|
| ames_housing `longer` | 1.77s | 1.08s | 0.37s | 0.10s | 0.61s | 2.90 |
| kddcup09_churn `longer` | 28.52s | 24.27s | 2.71s | 0.55s | 6.07s | 4.70 |
| kddcup09_churn `small_slow` | 9.02s | 8.12s | 0.31s | 0.12s | 1.64s | 5.49 |
| bank_marketing `longer` | 2.08s | 1.20s | 0.21s | 0.33s | 1.20s | 1.74 |
| california_housing `longer` | 0.85s | 0.21s | 0.19s | 0.23s | 0.50s | 1.71 |
| year_prediction_msd `wide` | 21.39s | 16.45s | 0.75s | 0.93s | 17.20s | 1.24 |
| covtype `wide` | 25.18s | 18.40s | 0.58s | 3.05s | 11.92s | 2.11 |

Binning is under 0.6s everywhere but year_prediction_msd (3.0s, LightGBM's dataset
construction 3.5s). `scripts/lightgbm_speed/scal_frac.py` gives the histogram share in the
`hgb_scalability.py` records (intel-laptop): 19% to 86% on 1 thread, ~20% to 70% on 16.

## E25. LightGBM ablation and histogram layout (local, 2026-10-12, `benchlock all`)

`scripts/lightgbm_speed/lgb_ablate.py`, train time without dataset construction, 1 thread.
"plain" = `force_col_wise=True, enable_bundle=False, is_enable_sparse=False`.

| case | default | `force_col_wise` | `force_row_wise` | plain |
|---|---|---|---|---|
| kddcup09_churn `small_slow` | 1.08s | 1.69s | 1.11s | 6.71s |
| ames_housing `longer` | 0.51s | 0.61s | 0.51s | 0.66s |
| covtype `wide` | 11.00s | 17.48s | 11.37s | 17.01s |
| bank_marketing `longer` | 1.03s | 1.38s | 1.04s | 1.46s |

`enable_bundle=False` or `is_enable_sparse=False` alone change train times by at most ~10%,
and `feature_pre_filter=False` on top of "plain" by at most 0.02s. Layout picked by LightGBM (`lgb_debug.py`,
`verbosity=2`):

| dataset | layout | entries in the most frequent bin | total bins | HGB bins |
|---|---|---|---|---|
| kddcup09_churn | row-wise, sparse rows | 66% | 19,040 | 61,696 |
| ames_housing | row-wise, sparse rows | 28% | 4,115 | 31,232 |
| covtype | row-wise, dense rows | 17% | 3,047 | 6,656 |
| bank_marketing | row-wise, dense rows | 24% | 1,225 | 6,400 |
| year_prediction_msd | col-wise | 0% | 22,950 | 23,040 |

LightGBM's dense kernels (`dense_bin.hpp`, `multi_val_dense_bin.hpp`) are as simple as HGB's;
its histogram entries are 16 bytes (gradient, hessian; counts are estimated from hessians)
vs 20 in HGB.

## E26. Row-wise, sparse rows and unused bins in HGB (local, 2026-10-12, `benchlock all`)

Prototype on upstream `main` (`102e5daf66`), [prototype/hgb_rowwise_histograms.patch](prototype/hgb_rowwise_histograms.patch),
built into a venv on top of the `sklearn-dev` env (`prototype/build.sh`, and
`prototype/sitecustomize.py` to drop the shared env's editable hooks). Env vars select the
variant at fit time, so all variants run interleaved in one process:
`SKLEARN_HGB_ROWWISE=1` (dense rows) or `sparse`, `SKLEARN_HGB_USED_BINS=1`. 1 thread,
P-core, median of 3, `scripts/lightgbm_speed/ab.py`. "+ub" = unused bins skipped.

| case | column-wise (main) | col + ub | dense rows + ub | sparse rows + ub |
|---|---|---|---|---|
| kddcup09_churn `small_slow` | 7.49s | 1.05x | 1.32x | **4.15x** |
| kddcup09_churn `longer` | 25.67s | 1.25x | 1.62x | **3.18x** |
| ames_housing `longer` | 1.39s | 1.31x | **1.57x** | 1.56x |
| california_housing `longer` | 0.87s | 1.12x | 1.07x | 1.03x |
| bank_marketing `longer` | 2.05s | 1.10x | **1.52x** | 1.39x |
| kick `longer` | 4.94s | 1.14x | **1.46x** | 1.23x |
| amazon_employee_access `longer` | 1.37s | 1.05x | **1.30x** | 1.25x |
| medical_charges_nominal `longer` | 3.79s | 1.03x | **1.33x** | 1.19x |
| covtype `wide` | 23.89s | 1.05x | **1.49x** | 0.85x |
| year_prediction_msd `wide` | 18.50s | 0.98x | **1.40x** | 0.97x |

Speed-ups are column-wise time / variant time. Dense rows without "+ub" (two earlier runs,
`raw/lightgbm_speed_ab1.txt`, `ab2.txt`): 1.0x to 1.45x, so skipping unused bins adds most on
kddcup09_churn and ames_housing. Predictions are bit-identical for "col + ub" and dense rows on
every case. Sparse rows differ by rounding (up to 4e-15 on bank_marketing, 0.022 in
probability on covtype from near-tied splits).

## E27. Prototype checks (local, `benchlock all`)

- scikit-learn's HGB tests (`prototype/tests.sh`, without `test_compare_lightgbm.py`): 344
  passed, 5 skipped, for column-wise, dense rows + ub, and sparse rows + ub.
- covtype `wide`, split seed 0: test accuracy 0.89474 / 0.89474 / 0.89475 and log loss 0.28009
  for all three (`scripts/lightgbm_speed/score.py`).
