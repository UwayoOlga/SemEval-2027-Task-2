# ST2 baseline: source / target-prior blend

The reference baseline for Subtask 2. It predicts the target language's
positive share as a blend of the source language's share and the target
language's average share on the training paintings:

```
q = w · source_share + (1 − w) · prior[target_language]
```

`w` is chosen on the training pairs to minimise log loss (`w = 0.55`).

## Results (development data)

Log loss in bits per annotator, aggregated as the competition scores it
(lower is better).

| System | Log loss |
|---|---|
| Copy the source share | 1.054 |
| Predict 0.5 everywhere | 1.000 |
| Target-language prior alone | 0.880 |
| **Blend (this baseline)** | **0.795** |

## Run

From this folder, using `../../annotations/` and `../../phase_inputs/`. Runs in
seconds on a CPU.

```bash
pip install -r requirements.txt
python3 blend.py --phase dev      # or --phase test once released
```

It writes `results/<phase>/predictions.csv` and
`results/st2_<phase>_submission.zip`, ready to upload to Codabench.

## Data preparation helpers

`data.py` provides reusable ST2 loading and preprocessing functions:

- `load_annotations()` loads the annotation fields used by ST2.
- `aggregate_sentiment_shares()` defaults to the `train` split to reduce
  leakage risk. It excludes ambiguous labels, aggregates positive counts by
  painting and language, and applies the five-annotator eligibility threshold.
  Pass `split="val"` for validation or `split=None` only when intentionally
  aggregating both splits.
- `build_source_target_pairs(shares)` creates ordered cross-language training
  pairs. Its target count and share columns are gold labels and must not be
  passed to a model as input features.
- `load_st2_input(path)` validates phase inputs and returns only the four
  permitted input columns.

## Validation scoring

`evaluation.py` builds validation inputs from the published development file
and keeps validation target counts separate from model inputs. It scores
predictions using the official hierarchy: average rows per source-target
language pair, average eligible source partners per target, then macro-average
eligible target languages. After generating a development `predictions.csv`,
run `python3 evaluation.py` (or `py -3 evaluation.py` on Windows) from this
folder to report the score and per-target results.

## Painting-grouped cross-validation

`cross_validation.py` compares the source/prior baseline with the multi-source
candidate using only training paintings. Each repeat holds out complete
paintings in five folds, then randomly partitions each held-out painting's
eligible languages into disjoint revealed-source and hidden-target sets. All
revealed source shares are available for each hidden target; target counts are
kept separate and used only for scoring. Results use the official hierarchical
log loss.

Run from this folder with `py -3 cross_validation.py` on Windows or
`python3 cross_validation.py` elsewhere. Defaults are five folds, three repeats
and seed 42. The script writes overall and per-target results under `results/`.
This is a training-only estimate; it does not replace final evaluation on the
competition's held-out paintings.

Run all focused tests with `py -3 -m unittest test_data.py test_evaluation.py
test_multisource_blend.py test_fetch_images.py test_cross_validation.py` on
Windows or `python3 -m unittest test_data.py test_evaluation.py
test_multisource_blend.py test_fetch_images.py test_cross_validation.py`
elsewhere.

## Multi-source candidate

`multisource_blend.py` learns a single transfer weight from training paintings,
then predicts each target using the mean deviation of all revealed source
languages from their own training priors. For development, run
`py -3 multisource_blend.py --phase dev` on Windows or
`python3 multisource_blend.py --phase dev` elsewhere. It writes
`results/dev/multisource_predictions.csv` and reports the validation score.

This candidate scored **0.747578 bits per annotator** on development, compared
with **0.795384** for the supplied blend baseline, using the same evaluator.
This is a development result, not a guarantee of evaluation-phase performance.

On three repeats of five-fold painting-grouped cross-validation using training
paintings only, the source/prior blend averaged **0.754322 ± 0.005853** bits
per annotator; the multi-source blend averaged **0.708850 ± 0.014443**. Each
repeat uses a fresh random revealed/hidden language partition for held-out
paintings. This is encouraging evidence, not a guarantee of leaderboard
performance.
