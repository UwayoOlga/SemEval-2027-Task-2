"""Painting-grouped cross-validation for ST2 source-transfer models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import (
    aggregate_sentiment_shares,
    build_source_target_pairs,
    load_annotations,
)
from evaluation import (
    PREDICTION_COLUMNS,
    TRIPLE_COLUMNS,
    score_predictions,
)
from multisource_blend import MultiSourceBlend


class SourcePriorBlend:
    """Reference source-share / target-language-prior model."""

    def __init__(self) -> None:
        self.weight = 0.0
        self.language_priors = pd.Series(dtype=float)
        self.overall_prior = 0.5

    def fit(self, training_shares: pd.DataFrame) -> "SourcePriorBlend":
        if training_shares.empty:
            raise ValueError("training_shares must not be empty")

        self.language_priors = (
            training_shares.groupby("language")["k"].sum()
            / training_shares.groupby("language")["n"].sum()
        )
        self.overall_prior = float(
            training_shares["k"].sum() / training_shares["n"].sum()
        )
        pairs = build_source_target_pairs(training_shares)
        target_prior = pairs["target_language"].map(self.language_priors)
        best_loss = float("inf")
        for weight in np.linspace(0, 1, 21):
            probability = (
                weight * pairs["source_p_positive"]
                + (1 - weight) * target_prior
            ).clip(0.01, 0.99)
            loss = -(
                pairs["target_k"] * np.log2(probability)
                + (pairs["target_n"] - pairs["target_k"])
                * np.log2(1 - probability)
            ) / pairs["target_n"]
            mean_loss = float(loss.mean())
            if mean_loss < best_loss:
                best_loss = mean_loss
                self.weight = float(weight)
        return self

    def predict(self, inputs: pd.DataFrame) -> pd.DataFrame:
        result = inputs[TRIPLE_COLUMNS].copy()
        target_prior = result["target_language"].map(self.language_priors)
        result["p_positive"] = (
            self.weight * inputs["source_p_positive"]
            + (1 - self.weight) * target_prior.fillna(self.overall_prior)
        ).clip(0.01, 0.99)
        return result[PREDICTION_COLUMNS]


def make_painting_folds(
    paintings: list[str], n_folds: int, seed: int
) -> list[set[str]]:
    """Partition painting IDs into reproducible, non-overlapping folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if n_folds > len(paintings):
        raise ValueError("n_folds cannot exceed the number of paintings")
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(paintings, dtype=object)[rng.permutation(len(paintings))]
    return [
        set(str(painting) for painting in fold)
        for fold in np.array_split(shuffled, n_folds)
    ]


def make_holdout_pairs(
    heldout_shares: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate revealed and hidden languages without exposing target shares.

    For each held-out painting, eligible languages are randomly divided into
    non-empty source and target sets. Every revealed source is paired with
    every hidden target, and only source shares are included in model inputs.
    """
    rng = np.random.default_rng(seed)
    input_rows = []
    target_rows = []

    for painting, group in heldout_shares.groupby("painting", sort=True):
        group = group.sort_values("language").reset_index(drop=True)
        language_count = len(group)
        if language_count < 2:
            continue
        source_count = int(rng.binomial(language_count, 0.5))
        source_count = min(max(source_count, 1), language_count - 1)
        source_indices = set(
            int(index) for index in rng.choice(language_count, source_count, replace=False)
        )
        source = group.iloc[sorted(source_indices)]
        target = group.drop(index=sorted(source_indices))

        for source_row in source.itertuples(index=False):
            for target_row in target.itertuples(index=False):
                input_rows.append(
                    {
                        "painting": painting,
                        "source_language": source_row.language,
                        "target_language": target_row.language,
                        "source_p_positive": source_row.p_positive,
                    }
                )
                target_rows.append(
                    {
                        "painting": painting,
                        "source_language": source_row.language,
                        "target_language": target_row.language,
                        "target_k": target_row.k,
                        "target_n": target_row.n,
                        "target_p_positive": target_row.p_positive,
                    }
                )

    inputs = pd.DataFrame(
        input_rows,
        columns=TRIPLE_COLUMNS + ["source_p_positive"],
    )
    targets = pd.DataFrame(
        target_rows,
        columns=TRIPLE_COLUMNS + ["target_k", "target_n", "target_p_positive"],
    )
    return inputs, targets


def run_cross_validation(
    shares: pd.DataFrame,
    n_folds: int = 5,
    repeats: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare both models on repeated painting-held-out evaluation rows."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    paintings = sorted(shares["painting"].unique().tolist())
    all_fold_scores = []
    per_target_scores = []

    for repeat in range(repeats):
        repeat_seed = seed + repeat
        folds = make_painting_folds(paintings, n_folds, repeat_seed)
        seen_paintings: set[str] = set()
        repeat_inputs = []
        repeat_targets = []
        repeat_baseline_predictions = []
        repeat_multisource_predictions = []

        for fold_index, heldout_paintings in enumerate(folds):
            if seen_paintings & heldout_paintings:
                raise RuntimeError("Painting appeared in multiple validation folds")
            seen_paintings.update(heldout_paintings)
            training_shares = shares[
                ~shares["painting"].isin(heldout_paintings)
            ].reset_index(drop=True)
            heldout_shares = shares[
                shares["painting"].isin(heldout_paintings)
            ].reset_index(drop=True)
            inputs, targets = make_holdout_pairs(
                heldout_shares,
                seed=repeat_seed * 1000 + fold_index,
            )
            if inputs.empty:
                raise ValueError(
                    "No cross-language pairs in fold {}".format(fold_index)
                )

            baseline = SourcePriorBlend().fit(training_shares)
            multisource = MultiSourceBlend().fit(training_shares)
            repeat_inputs.append(inputs)
            repeat_targets.append(targets)
            repeat_baseline_predictions.append(baseline.predict(inputs))
            repeat_multisource_predictions.append(multisource.predict(inputs))

        if seen_paintings != set(paintings):
            raise RuntimeError("Some paintings were not held out in this repeat")

        combined_inputs = pd.concat(repeat_inputs, ignore_index=True)
        combined_targets = pd.concat(repeat_targets, ignore_index=True)
        for model_name, prediction_parts in (
            ("source_prior_blend", repeat_baseline_predictions),
            ("multisource_blend", repeat_multisource_predictions),
        ):
            predictions = pd.concat(prediction_parts, ignore_index=True)
            report = score_predictions(
                combined_inputs, combined_targets, predictions
            )
            all_fold_scores.append(
                {
                    "repeat": repeat + 1,
                    "seed": repeat_seed,
                    "model": model_name,
                    "log_loss_bits": report["log_loss_bits"],
                }
            )
            target_scores = report["target_scores"].copy()
            target_scores["repeat"] = repeat + 1
            target_scores["model"] = model_name
            per_target_scores.append(target_scores)

    return pd.DataFrame(all_fold_scores), pd.concat(
        per_target_scores, ignore_index=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare ST2 transfer models with painting-grouped cross-validation."
        )
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()

    shares = aggregate_sentiment_shares(load_annotations(), split="train")
    scores, target_scores = run_cross_validation(
        shares,
        n_folds=args.folds,
        repeats=args.repeats,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.output_dir / "grouped_cv_scores.csv"
    targets_path = args.output_dir / "grouped_cv_per_target.csv"
    scores.to_csv(scores_path, index=False)
    target_scores.to_csv(targets_path, index=False)
    summary = (
        scores.groupby("model")["log_loss_bits"]
        .agg(["mean", "std"])
        .sort_values("mean")
    )
    print(summary.to_string())
    print("Wrote {}".format(scores_path))
    print("Wrote {}".format(targets_path))


if __name__ == "__main__":
    main()
