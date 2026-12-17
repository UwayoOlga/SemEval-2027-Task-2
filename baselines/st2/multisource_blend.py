"""ST2 candidate blending all revealed source-language shares."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import (
    aggregate_sentiment_shares,
    build_source_target_pairs,
    load_annotations,
    load_st2_input,
    prepare_st2_input,
)
from evaluation import (
    PREDICTION_COLUMNS,
    TRIPLE_COLUMNS,
    build_validation_data,
    score_predictions,
)


class MultiSourceBlend:
    """Transfer the mean source-language deviation to each target prior."""

    def __init__(self) -> None:
        self.weight = 0.0
        self.language_priors = pd.Series(dtype=float)
        self.overall_prior = 0.5

    def fit(self, training_shares: pd.DataFrame) -> "MultiSourceBlend":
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
        source_prior = pairs["source_language"].map(self.language_priors)
        target_prior = pairs["target_language"].map(self.language_priors)
        pair_codes = pairs.groupby(
            ["source_language", "target_language"], sort=True
        ).ngroup().to_numpy()
        pair_groups = pairs.groupby(
            ["source_language", "target_language"], sort=True
        )
        pair_targets = pair_groups["target_language"].first().to_numpy()
        pair_counts = np.bincount(pair_codes)
        target_codes, _ = pd.factorize(pair_targets, sort=True)
        target_pair_counts = np.bincount(target_codes)
        target_prior_values = target_prior.to_numpy()
        source_deviation = (
            pairs["source_p_positive"] - source_prior
        ).to_numpy()
        positive_counts = pairs["target_k"].to_numpy()
        annotator_counts = pairs["target_n"].to_numpy()
        best_score = float("inf")
        for weight in np.linspace(0, 1, 101):
            probability = np.clip(
                target_prior_values + weight * source_deviation, 0.01, 0.99
            )
            row_loss = -(
                positive_counts * np.log2(probability)
                + (annotator_counts - positive_counts)
                * np.log2(1 - probability)
            ) / annotator_counts
            pair_loss = np.bincount(
                pair_codes, weights=row_loss
            ) / pair_counts
            target_loss = np.bincount(
                target_codes, weights=pair_loss
            ) / target_pair_counts
            macro_loss = float(target_loss.mean())
            if macro_loss < best_score:
                best_score = macro_loss
                self.weight = float(weight)
        return self

    def predict(self, phase_input: pd.DataFrame) -> pd.DataFrame:
        inputs = prepare_st2_input(phase_input)
        sources = inputs[
            ["painting", "source_language", "source_p_positive"]
        ].drop_duplicates()
        source_counts = sources.groupby(
            ["painting", "source_language"]
        )["source_p_positive"].nunique()
        if (source_counts > 1).any():
            raise ValueError(
                "A source language has inconsistent shares for the same painting"
            )

        unknown_sources = sorted(
            set(sources["source_language"]) - set(self.language_priors.index)
        )
        if unknown_sources:
            raise ValueError(
                "No training prior for source language(s): {}".format(
                    ", ".join(unknown_sources)
                )
            )

        sources["source_prior"] = sources["source_language"].map(
            self.language_priors
        )
        sources["source_deviation"] = (
            sources["source_p_positive"] - sources["source_prior"]
        )
        expanded = inputs[TRIPLE_COLUMNS].merge(
            sources[
                ["painting", "source_language", "source_deviation"]
            ].rename(columns={"source_language": "revealed_language"}),
            on="painting",
            how="left",
        )
        expanded = expanded[expanded["revealed_language"] != expanded["target_language"]]
        mean_deviation = expanded.groupby(TRIPLE_COLUMNS)["source_deviation"].mean()

        predictions = inputs[TRIPLE_COLUMNS].copy()
        predictions["target_prior"] = predictions["target_language"].map(
            self.language_priors
        ).fillna(self.overall_prior)
        predictions = predictions.merge(
            mean_deviation.rename("source_deviation").reset_index(),
            on=TRIPLE_COLUMNS,
            how="left",
            validate="one_to_one",
        )
        predictions["source_deviation"] = predictions["source_deviation"].fillna(0)
        predictions["p_positive"] = (
            predictions["target_prior"]
            + self.weight * predictions["source_deviation"]
        ).clip(0.01, 0.99)
        return predictions[PREDICTION_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the ST2 multi-source blend candidate."
    )
    parser.add_argument("--phase", default="dev", help="phase input to predict")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "results"
        / "dev"
        / "multisource_predictions.csv",
    )
    args = parser.parse_args()

    annotations = load_annotations()
    training_shares = aggregate_sentiment_shares(annotations, split="train")
    model = MultiSourceBlend().fit(training_shares)
    phase_input = load_st2_input(
        Path(__file__).resolve().parents[2]
        / "phase_inputs"
        / args.phase
        / "st2_test.csv"
    )
    predictions = model.predict(phase_input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print("Selected training weight: {:.2f}".format(model.weight))
    print("Wrote {}".format(args.output))

    if args.phase == "dev":
        validation_inputs, validation_targets = build_validation_data(
            annotations, phase_input
        )
        report = score_predictions(
            validation_inputs, validation_targets, predictions
        )
        print(
            "ST2 development log loss: {:.6f} bits per annotator".format(
                report["log_loss_bits"]
            )
        )


if __name__ == "__main__":
    main()
