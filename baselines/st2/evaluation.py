"""Leakage-safe validation data construction and official ST2 scoring."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import (
    REPOSITORY_ROOT,
    aggregate_sentiment_shares,
    load_annotations,
    load_st2_input,
    prepare_st2_input,
)

TRIPLE_COLUMNS = ["painting", "source_language", "target_language"]
PREDICTION_COLUMNS = TRIPLE_COLUMNS + ["p_positive"]
TARGET_COLUMNS = TRIPLE_COLUMNS + ["target_k", "target_n", "target_p_positive"]
MIN_RANKED_SOURCE_PARTNERS = 5
MIN_RANKED_PAINTINGS = 3


def build_validation_data(
    annotations: pd.DataFrame, phase_input: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return allowed model inputs and separately held-out validation targets."""
    shares = aggregate_sentiment_shares(annotations, split="val")
    inputs = prepare_st2_input(phase_input)[
        ["painting", "source_language", "target_language", "source_p_positive"]
    ].copy()

    source_shares = shares[
        ["painting", "language", "p_positive"]
    ].rename(
        columns={
            "language": "source_language",
            "p_positive": "gold_source_p_positive",
        }
    )
    checked_sources = inputs.merge(
        source_shares,
        on=["painting", "source_language"],
        how="left",
        validate="many_to_one",
    )
    if checked_sources["gold_source_p_positive"].isna().any():
        raise ValueError("A validation source share has no eligible validation pair")
    if not np.isclose(
        checked_sources["source_p_positive"],
        checked_sources["gold_source_p_positive"],
        rtol=0,
        atol=1e-6,
    ).all():
        raise ValueError("Validation input source shares do not match validation data")

    targets = shares[
        ["painting", "language", "k", "n", "p_positive"]
    ].rename(
        columns={
            "language": "target_language",
            "k": "target_k",
            "n": "target_n",
            "p_positive": "target_p_positive",
        }
    )
    checked_targets = inputs[TRIPLE_COLUMNS].merge(
        targets,
        on=["painting", "target_language"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if (checked_targets["_merge"] != "both").any():
        raise ValueError("A validation target has no eligible validation labels")
    return inputs.reset_index(drop=True), checked_targets[TARGET_COLUMNS].reset_index(
        drop=True
    )


def score_predictions(
    inputs: pd.DataFrame,
    targets: pd.DataFrame,
    predictions: pd.DataFrame,
    min_source_partners: int = MIN_RANKED_SOURCE_PARTNERS,
    min_paintings: int = MIN_RANKED_PAINTINGS,
) -> dict[str, object]:
    """Score predictions with ST2's hierarchical log loss in bits per annotator.

    The score is averaged over rows within each source-target language pair,
    then over eligible source partners per target, then over eligible targets.
    """
    if min_source_partners < 1 or min_paintings < 1:
        raise ValueError("Ranking thresholds must be at least 1")
    for frame, required, name in (
        (inputs, TRIPLE_COLUMNS, "inputs"),
        (targets, TARGET_COLUMNS, "targets"),
        (predictions, PREDICTION_COLUMNS, "predictions"),
    ):
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(
                "{} is missing required columns: {}".format(
                    name, ", ".join(missing)
                )
            )

    keys = inputs[TRIPLE_COLUMNS]
    if keys.duplicated().any():
        raise ValueError("inputs contain duplicate painting/language triples")
    if targets[TRIPLE_COLUMNS].duplicated().any():
        raise ValueError("targets contain duplicate painting/language triples")
    if predictions[TRIPLE_COLUMNS].duplicated().any():
        raise ValueError("predictions contain duplicate painting/language triples")

    predictions = predictions[PREDICTION_COLUMNS].copy()
    predictions["p_positive"] = pd.to_numeric(
        predictions["p_positive"], errors="raise"
    )
    probability = predictions["p_positive"].to_numpy(dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("p_positive predictions must be finite")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("p_positive predictions must be between 0 and 1")

    labeled = keys.merge(
        targets,
        on=TRIPLE_COLUMNS,
        how="left",
        validate="one_to_one",
        indicator="_target_match",
    )
    if (labeled["_target_match"] != "both").any():
        raise ValueError("targets do not cover every input triple")
    labeled = labeled.drop(columns="_target_match")

    scored = labeled.merge(
        predictions,
        on=TRIPLE_COLUMNS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (scored["_merge"] != "both").any():
        missing = int((scored["_merge"] == "left_only").sum())
        extra = int((scored["_merge"] == "right_only").sum())
        raise ValueError(
            "Prediction triples do not match inputs ({} missing, {} unexpected)"
            .format(missing, extra)
        )
    if (scored["target_n"] < 1).any() or (
        (scored["target_k"] < 0) | (scored["target_k"] > scored["target_n"])
    ).any():
        raise ValueError("Target counts must satisfy 0 <= target_k <= target_n")

    q = scored["p_positive"].clip(0.01, 0.99)
    scored["row_log_loss_bits"] = -(
        scored["target_k"] * np.log2(q)
        + (scored["target_n"] - scored["target_k"]) * np.log2(1 - q)
    ) / scored["target_n"]

    pair_scores = (
        scored.groupby(["source_language", "target_language"], as_index=False)
        .agg(
            log_loss_bits=("row_log_loss_bits", "mean"),
            triples=("painting", "size"),
            paintings=("painting", "nunique"),
        )
    )
    target_scores = (
        pair_scores.groupby("target_language", as_index=False)
        .agg(
            log_loss_bits=("log_loss_bits", "mean"),
            source_partners=("source_language", "nunique"),
        )
    )
    target_paintings = scored.groupby("target_language")["painting"].nunique()
    target_scores["paintings"] = target_scores["target_language"].map(
        target_paintings
    )
    target_scores["ranked"] = (
        (target_scores["source_partners"] >= min_source_partners)
        & (target_scores["paintings"] >= min_paintings)
    )
    ranked_scores = target_scores.loc[target_scores["ranked"], "log_loss_bits"]
    if ranked_scores.empty:
        raise ValueError("No target languages meet the ranking coverage thresholds")

    return {
        "log_loss_bits": float(ranked_scores.mean()),
        "target_scores": target_scores.sort_values("target_language").reset_index(
            drop=True
        ),
        "pair_scores": pair_scores.sort_values(
            ["target_language", "source_language"]
        ).reset_index(drop=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ST2 development predictions against validation labels."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(__file__).resolve().parent
        / "results"
        / "dev"
        / "predictions.csv",
        help="CSV with painting, source_language, target_language, p_positive",
    )
    args = parser.parse_args()

    phase_input = load_st2_input(
        REPOSITORY_ROOT / "phase_inputs" / "dev" / "st2_test.csv"
    )
    inputs, targets = build_validation_data(load_annotations(), phase_input)
    predictions = pd.read_csv(args.predictions)
    report = score_predictions(inputs, targets, predictions)
    print("ST2 development log loss: {:.6f} bits per annotator".format(
        report["log_loss_bits"]
    ))
    print(report["target_scores"].to_string(index=False))


if __name__ == "__main__":
    main()
