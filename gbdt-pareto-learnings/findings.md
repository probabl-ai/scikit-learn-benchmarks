# Findings

Ordered roughly by importance. Each point says where it was measured. "E<n>" points to
[experiments.md](experiments.md).

## 1. HGB's log loss fits can diverge, with default parameters (upstream issue)

A leaf's value is the Newton step `-G / (H + l2_regularization)`, and nothing bounds it when
the hessian sum `H` is tiny. That happens on samples the model already predicts with
near-certainty, typically a rare class after the first trees. Leaf values then reach 10^3 to
10^5, the training loss goes back up, and the model ends much worse.

Mechanism, from leaf dumps on covtype (E14):
- the first trees take a step of about `1/p` (`p` the class prior, up to ~200 for covtype's
  0.47% class) on leaves full of the rare class, so those samples become "certain";
- their hessians `p(1 - p)` are then tiny in every class, and any leaf mixing them with a few
  misclassified samples gets a huge step. First one on covtype: 22 samples, 8 of the class,
  `G = -8.0`, `H = 0.012`, raw step 643, while the step minimizing that leaf's loss is ~7;
- it cascades: leaf values up to ~240,000, training loss rising from tree ~160.

How often:
- covtype, lr 0.05, 63 leaves, 500 trees, no early stopping: 5 of 20 seeds with the plain
  native preprocessing, 4 of 20 with `hgb_target` (E16). Collapsed fits end at test ROC AUC
  0.973 to 0.988 instead of ~0.9966. It happens on released 1.9.1 and on #34935 (based on `main`).
- OpenML shuttle (`data_id=40685`, 7 classes, smallest has 10 rows), **HGB defaults**: every
  seed (E18, E19). Test log loss 0.26 (mean of 5 seeds) vs ~0.001 for XGBoost and CatBoost.
- fraud (0.17% positives, binary), HGB defaults: every seed, ROC AUC 0.771 vs 0.956 with a cap (E19).
- Never on letter, satimage, pendigits, connect-4, kddcup09_churn, bank_marketing, kick,
  amazon_employee_access (largest leaf below 3).
- It depends on the seed through HGB's binning subsample (it bins on 200k rows above that), so
  `random_state` changes whether a fit collapses.

Other libraries with defaults on shuttle (E19): **LightGBM diverges too** (log loss 2.78,
accuracy 0.92; same `-G/(H + lambda_l2)`, `min_sum_hessian_in_leaf=1e-3`, `max_delta_step` off).
XGBoost is protected by `min_child_weight=1` (a minimum hessian sum 1000x HGB's
`min_hessian_to_split=1e-3`), CatBoost by `l2_leaf_reg=3`.

Fixes tested (E17 to E20):
- **Step cap of 100** on the raw Newton step, before shrinkage (like `max_delta_step`): fixes
  every diverging fit (covtype 0.9966 to 0.9969, shuttle 0.0012, fraud 0.956). Where nothing
  diverges, models are identical seed by seed: the cap never triggers. Caps of 20 and 5 also
  work; a cap of 1 slows learning (0.995 to 0.996 on covtype). Only makes sense for log losses,
  where the raw prediction is in log-odds.
- **`l2_regularization=0.1` or 1**: also fixes every diverging fit, and L2 = 1 is better than the
  cap on fraud (0.980 vs 0.956) and shuttle (0.0007). But it changes every model: binary ROC
  AUC moves by up to 0.003, multiclass log loss improves (letter 0.129 to 0.121/0.120), and with
  early stopping the number of trees grows a lot (pendigits 77 to 327/1,049).
- A larger minimum hessian per leaf (XGBoost-style): **not tested**.

So the cap is the minimal fix and L2 the more effective but more invasive one. The issue
draft is in [issue/issue.md](issue/issue.md). This repo's gbdt_pareto configs now use L2 = 0.1,
which removed the collapses from the benchmark (every covtype repeat at 0.9965 to 0.9967).

## 2. K/(K - 1) on multiclass hessians is a learning-rate rescale, not a fix

LightGBM (since 3.0, microsoft/LightGBM#3256), Friedman's algorithm and scikit-learn's own
`GradientBoostingClassifier` scale the multiclass step by (K - 1)/K. HGB doesn't, and its tests
compensate for it (`_hist_gradient_boosting/utils.py` scales LightGBM's learning rate by
K/(K - 1)). XGBoost uses `2 p(1 - p)`, which upper-bounds the Hessian.

- It is mathematically sound: it gives the exact Newton step at uniform probabilities, and for
  K = 2 it equals the binary Newton step (today's multiclass step is 2x that).
- But with `l2_regularization=0` it is exactly `learning_rate * (K - 1)/K`: leaf values and
  split choices are identical (gains scale by a constant). Only `min_hessian_to_split` and a
  non-zero L2 break the equivalence.
- On covtype it seemed to fix the collapse on 3 repeats (E15), but over 20 seeds it still
  collapses on 2, partly different ones (E16). It moves the threshold, it doesn't bound the step.
- Christian Lorentzen questioned the derivation on the LightGBM PR (2023) with an example where
  each sample has its own pure leaf. There the optimum is infinite, so the bigger step always
  wins. With shared mixed leaves, the scaled step wins in 98% (K = 3) to 76% (K = 7) of random
  leaves.

Decision (Arthur, 2026-10-10): dropped. It would silently change every multiclass fit and is
very hard to get accepted.

## 3. Native categorical splits overfit high-cardinality columns

On kddcup09_churn (40k rows, 207 columns, 34 categorical, 7% positives), CatBoost reached
~0.738 ROC AUC while HGB, LightGBM and XGBoost stayed at 0.67 to 0.70 with native splits on
columns capped at 252 categories (E6):
- dropping the 34 categorical columns makes HGB *better* (0.692 to 0.714); plain ordinal codes
  are better still (0.735); the same holds for LightGBM and XGBoost;
- CatBoost's edge is its (ordered) target statistics: HGB with a cross-fitted `TargetEncoder`
  matches it (0.737 vs 0.738), and CatBoost without its encoding drops to 0.725;
- L2, `random_strength` and XGBoost's `min_child_weight` barely matter;
- the damage comes from the high-cardinality columns: native splits only up to 50 categories
  gives 0.733, up to 100 gives 0.722;
- why: with few positives, the best 2-way partition of ~250 categories fits noise, and
  `min_samples_leaf` counts samples per leaf, not per category.

Adding native columns next to good encodings doesn't help: as soon as native high-cardinality
columns are in the feature set, every library falls back to the native-only score (E7). The
greedy split search picks their inflated training gain. (Not verified by counting splits.)

There is no good single cap (E10): kddcup09_churn wants 8 to 20 categories, amazon_employee_access
wants as many as possible (0.70 at 8, 0.84 at 252) because the signal is in specific IDs, kick
doesn't care. Native columns **capped at 20 plus a target-encoded copy on all categories** is
best or tied-best on all three (E11), and is now the `hgb_target` preprocessing. CatBoost gets
uncapped ordinal codes (`catboost`), which also lifted it on amazon_employee_access from 0.809
to 0.870.

XGBoost is the exception: with `hgb_target` it stays at ~0.677 on kddcup09_churn while HGB,
LightGBM and CatBoost reach ~0.739, and `min_child_weight` from 1e-3 to 5 doesn't fix it (E12).
With target encoding alone (no native columns) it reached 0.736. Not explained.

## 4. skore's baseline handles this well, and TargetEncoder would make it better and faster

skore's baseline is skrub's `tabular_pipeline(HistGradientBoostingClassifier())`: columns with at
most 40 values get native splits, the others `StringEncoder` (TF-IDF of character n-grams + SVD,
30 features per column, target never used). On kddcup09_churn it gets 0.734 (`small_slow`),
close to CatBoost, but costs ~11s per fit vs ~1s (E8), mostly `TableVectorizer.fit_transform`
(6s) and 613 features instead of 207.

Replacing `StringEncoder` with `TargetEncoder` for the high-cardinality columns (E9) is never
meaningfully worse on kddcup09_churn, amazon_employee_access and kick (worst -0.002, best
+0.023), and fits 2x to 5x faster. skrub calls `fit_transform(X, y)` per column, so the
`TargetEncoder` cross-fits and doesn't leak. Not reported to skore/skrub.

## 5. The OpenMP wait policy dominates multithreaded fit times, for all three OpenMP libraries

On the Intel Core Ultra laptop, conda-forge libgomp sleeps idle threads right away. Forcing
active wait (`GOMP_SPINCOUNT=300000`) makes HGB, XGBoost and LightGBM ~2x to 9x faster on every
dataset but year_prediction_msd (up to ~1.5x), up to ~11x for wide settings on small data
(E2, E21). XGBoost and LightGBM link the same libgomp as sklearn in the `gbdt` env, so it's not
an HGB-only problem. CatBoost doesn't use OpenMP and isn't affected, so it looks fast without
active wait (faster than released HGB on 6 of 9 datasets) and slow with it (~1.4x to 3.5x slower).

## 6. scikit-learn#34935 ("HGB (PR)") is faster everywhere measured, including on 1 thread

Final numbers (L2 = 0.1 run, geometric mean over a dataset's 8 settings):
- laptop, no active wait: ~1.2x to 6x faster than released HGB (~13x on california_housing),
  faster than LightGBM on 7 of 9 datasets. On kddcup09_churn it uses 4 tree threads instead of
  16, and apply-split and split-finding times drop the most (E3);
- laptop, active wait: ~1.1x to 2.3x faster than released, LightGBM stays ~1.3x to 2.2x faster
  except on year_prediction_msd;
- GNR (active wait by default): ~1.2x to 7x faster than released, faster than LightGBM on 7 of
  9 (as fast on year_prediction_msd, slower on covtype);
- GNR, 1 thread: ~1.1x to 1.6x faster than released (1.07x on ames_housing), so the gain isn't
  only about threads (binning, single-threaded `split_indices` path, newer `main`). Level with
  XGBoost, 1.1x to 2.7x slower than LightGBM on 8 of 9, 1.5x faster than LightGBM on
  year_prediction_msd (E23);
- accuracy: same as released (within 1e-4 multithreaded; up to 4e-4 per repeat on 1 thread, so
  not bit-identical).

No slowdown beyond noise vs `main` in back-to-back runs on kddcup09_churn (E4), except
`stumps` without active wait (~8%, 0.26s vs 0.24s). A ~12% `wide` gap with 10 repeats
disappeared with 20 (1.356s vs 1.348s). The other datasets were only compared with released
1.9.1 across days (covtype `stumps` 9% slower, the rest same or faster).

## 7. Library ranking

Multithreaded, released HGB as reference:
- LightGBM ~1.4x to 2.6x faster on the laptop (most datasets), ~1.2x to 2.1x on the GNR;
- XGBoost ~1.1x to 2.2x faster on the laptop (except year_prediction_msd with active wait,
  ~1.4x slower), up to ~1.35x on the GNR.

Single thread on the GNR (E22), what a parallel hyperparameter search sees: LightGBM 1.4x to
2.9x faster than released HGB (as fast on year_prediction_msd), XGBoost up to 1.4x faster,
CatBoost 1.5x to 5.5x slower.

Accuracy: best scores within ~0.01 across libraries on every dataset, except XGBoost on
amazon_employee_access and kddcup09_churn (~0.04 lower, finding 3) and CatBoost on covtype
(~0.02 lower). CatBoost is the most accurate on amazon_employee_access and kick.

## 8. All 172 cores are often slower than one

On the GNR, HGB, LightGBM and XGBoost on all 172 cores are 5x to 10x *slower* than on 1 thread
on bank_marketing, amazon_employee_access, ames_housing and california_housing. Only covtype
and year_prediction_msd gain, by ~1.6x to 7x (E22). The single-thread fits ran 96 at a time and shared
memory bandwidth, so the comparison is if anything conservative. Accuracy doesn't depend on
the thread count (at most 0.0008).

## 9. Linear preprocessing bug: TargetEncoder treated integer regression targets as multiclass

`TargetEncoder(target_type="auto")` infers multiclass from integer targets. ames_housing
(integer `SalePrice` + categorical columns) gave Ridge 25,253 features instead of 657
(preprocessing 2.05s to 0.08s, fit 1.04s to 0.10s, R2 0.875 to 0.870). Fixed on `main` in
`0e5acafa` (`task_preprocessing_kwargs` passes `target_type="continuous"` for regression to
any preprocessor taking it, decided from the estimator). The 34 affected records (20 Ridge
ames_housing + 14 hptuning) and 11 profiles were deleted from `main` in `dc971f3f`, so they get
rerun. The `hptuning.py` comment saying this case is "too slow" for sklearnex probably came
from the bug (TODO added in `f88a376d`).

## 10. Why LightGBM is faster on 1 thread, and what HGB could take from it

On 1 thread on the GNR, PR HGB is faster than LightGBM on `stumps` and on most `fast` cases,
but 1.2x to 4.3x slower from `medium` on, except on year_prediction_msd (0.6x to 1.0x the
time). The gap is largest with many features: kddcup09_churn (241 features, 55% missing on
average) 2.5x to 4.3x, ames_housing (122 features, 1,168 rows) 2.7x to 3.5x (E22, E23).

Histogram building takes 58% to 90% of HGB's fit on 6 of 7 local cases, but 25% on
california_housing (E24). That share depends on the data: in the 1-thread records of the
scalability breakdown dashboard it ranges from 19% (1,000 x 10 synthetic) to 86%
(kddcup09_churn), and it's lower with more threads.

LightGBM's own ablation (E25) points to its histogram layout. HGB doesn't do these three things;
I prototyped each one in HGB (E26, [prototype/](prototype/)):

1. **Unused bins.** HGB's histograms have 256 bins per feature, and it zeroes and subtracts all
   of them at every node, even for a feature with 5 values. LightGBM only stores the bins each
   feature uses (19,040 vs 61,696 on kddcup09_churn). Skipping unused bins in non-root nodes
   gives identical models and 1.0x to 1.3x faster fits (ames_housing 1.31x).
2. **Row-wise histograms.** HGB loops over features, then over the node's samples, so it reads
   the sample indices, gradients and hessians again for every feature. LightGBM picks row-wise
   on 4 of the 5 datasets checked: one pass over the node's samples, reading each row's bins
   from a row-major copy and adding its gradient to all the features' histograms. In HGB, with
   unused bins skipped: 1.3x to 1.6x faster on 9 of 10 cases (california_housing 1.07x),
   identical models. That includes year_prediction_msd (1.4x), where LightGBM picks col-wise.
3. **Sparse rows.** On kddcup09_churn, LightGBM's rows skip the entries equal to their
   feature's most frequent bin (66% of them), and that bin is recovered from the node's totals.
   In HGB: 3.2x to 4.2x faster on kddcup09_churn, but slower than or level with dense rows
   everywhere else, down to 0.85x of column-wise on covtype. So it needs a per-dataset choice (LightGBM: sparse
   rows when on average >= 25% of entries are the most frequent bin). Not bit-identical
   (rounding), same covtype score.

With the best variant per dataset, local HGB vs LightGBM: kddcup09_churn `small_slow` 1.8s vs
1.6s and `longer` 8.1s vs 6.1s, covtype `wide` 16.1s vs 11.9s, bank_marketing 1.35s vs 1.20s,
ames_housing 0.88s vs 0.61s, california_housing 0.78s vs 0.50s, year_prediction_msd 13.3s
vs 17.2s (HGB from E26, LightGBM from E24, same day). Not explained yet: covtype, where HGB
still spends 10.6s in histograms and ~3s applying splits, and the small datasets.

How easy each one is to land in HGB:
- unused bins: ~40 lines in `histogram.pyx`, no change in results, works with threads as is.
  The obvious first PR.
- dense row-wise: the kernel is ~40 lines, plus a row-major copy of the binned data (as large
  as `X_binned`). The prototype only runs on 1 thread. With threads, either per-thread
  histograms and a reduction (LightGBM), or one block of features per thread with each thread
  row-wise over its block (no reduction, gradients read once per block). It also needs a rule
  for when to use it; LightGBM times both layouts on the first tree.
- sparse rows: more work (building the rows, choosing when, rounding), and a large gain only
  on very sparse data like kddcup09_churn.
