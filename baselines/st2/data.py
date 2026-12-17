"""Data loading and preprocessing helpers for ST2."""

from pathlib import Path

import pandas as pd

POSITIVE_EMOTIONS = frozenset(
    {"amusement", "awe", "contentment", "excitement"}
)
NEGATIVE_EMOTIONS = frozenset({"anger", "disgust", "fear", "sadness"})
MIN_ANNOTATORS = 5

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATIONS_PATH = (
    REPOSITORY_ROOT / "annotations" / "artelingo28_train_val.csv"
)

ANNOTATION_COLUMNS = (
    "painting",
    "language",
    "emotion",
    "split",
    "image_name",
)
ST2_INPUT_COLUMNS = (
    "painting",
    "source_language",
    "target_language",
    "source_p_positive",
)


def _require_columns(data: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError("Missing required columns: {}".format(", ".join(missing)))


def _normalize_language(language: pd.Series) -> pd.Series:
    values = language.astype("string").str.strip()
    canonical = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
    return values.map(lambda value: canonical.get(value.casefold(), value))


def prepare_annotations(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize ST2 annotation fields without modifying the input frame."""
    _require_columns(data, ANNOTATION_COLUMNS)
    if data[list(ANNOTATION_COLUMNS)].isna().any().any():
        raise ValueError("Annotation key fields must not contain missing values")
    prepared = data.copy()

    for column in ("painting", "emotion", "split", "image_name"):
        prepared[column] = prepared[column].astype("string").str.strip()
    prepared["language"] = _normalize_language(prepared["language"])
    prepared["emotion"] = prepared["emotion"].str.casefold()
    prepared["split"] = prepared["split"].str.casefold()

    key_columns = ("painting", "language", "emotion", "split", "image_name")
    if prepared[list(key_columns)].isna().any().any():
        raise ValueError("Annotation key fields must not contain missing values")
    if prepared[list(key_columns)].eq("").any().any():
        raise ValueError("Annotation key fields must not be blank")
    return prepared


def load_annotations(path: str | Path | None = None) -> pd.DataFrame:
    """Load only the annotation fields needed for ST2, using the train/val CSV."""
    csv_path = Path(path) if path is not None else DEFAULT_ANNOTATIONS_PATH
    data = pd.read_csv(csv_path, usecols=list(ANNOTATION_COLUMNS))
    return prepare_annotations(data)


def aggregate_sentiment_shares(
    annotations: pd.DataFrame,
    split: str | None = "train",
    min_annotators: int = MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Aggregate binary-mappable labels by painting and language.

    Ambiguous labels are excluded before calculating both the positive count
    and annotator count. The returned share is therefore k / n over only the
    eight positive/negative emotion labels.
    """
    if min_annotators < 1:
        raise ValueError("min_annotators must be at least 1")
    if split is not None and split.casefold() not in {"train", "val"}:
        raise ValueError("split must be 'train', 'val', or None")

    prepared = prepare_annotations(annotations)
    eligible = prepared[
        prepared["emotion"].isin(POSITIVE_EMOTIONS | NEGATIVE_EMOTIONS)
    ].copy()
    if split is not None:
        eligible = eligible[eligible["split"] == split.casefold()]

    eligible["is_positive"] = eligible["emotion"].isin(POSITIVE_EMOTIONS).astype(int)
    shares = (
        eligible.groupby(["painting", "language"], as_index=False, sort=True)
        .agg(
            image_name=("image_name", "first"),
            k=("is_positive", "sum"),
            n=("is_positive", "size"),
        )
    )
    shares = shares[shares["n"] >= min_annotators].copy()
    shares["p_positive"] = shares["k"] / shares["n"]
    return shares[
        ["painting", "language", "image_name", "k", "n", "p_positive"]
    ].reset_index(drop=True)


def build_source_target_pairs(shares: pd.DataFrame) -> pd.DataFrame:
    """Create all ordered, cross-language pairs for each painting.

    `target_k`, `target_n`, and `target_p_positive` are gold values and belong
    only in training/validation data, never in model input features.
    """
    required = ("painting", "language", "k", "n", "p_positive")
    _require_columns(shares, required)
    if shares.duplicated(["painting", "language"]).any():
        raise ValueError("shares must have at most one row per painting/language")

    source = shares[
        ["painting", "language", "p_positive", "k", "n"]
    ].rename(
        columns={
            "language": "source_language",
            "p_positive": "source_p_positive",
            "k": "source_k",
            "n": "source_n",
        }
    )
    target = shares[
        ["painting", "language", "p_positive", "k", "n"]
    ].rename(
        columns={
            "language": "target_language",
            "p_positive": "target_p_positive",
            "k": "target_k",
            "n": "target_n",
        }
    )
    pairs = source.merge(target, on="painting", how="inner")
    pairs = pairs[pairs["source_language"] != pairs["target_language"]]
    return pairs[
        [
            "painting",
            "source_language",
            "target_language",
            "source_p_positive",
            "source_k",
            "source_n",
            "target_p_positive",
            "target_k",
            "target_n",
        ]
    ].reset_index(drop=True)


def prepare_st2_input(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an ST2 phase input without adding target labels."""
    _require_columns(data, ST2_INPUT_COLUMNS)
    prepared = data[list(ST2_INPUT_COLUMNS)].copy()

    for column in ("painting", "source_language", "target_language"):
        prepared[column] = prepared[column].astype("string").str.strip()
    if prepared[list(ST2_INPUT_COLUMNS[:3])].isna().any().any():
        raise ValueError("ST2 input identifiers must not contain missing values")
    if prepared[list(ST2_INPUT_COLUMNS[:3])].eq("").any().any():
        raise ValueError("ST2 input identifiers must not be blank")

    prepared["source_language"] = _normalize_language(prepared["source_language"])
    prepared["target_language"] = _normalize_language(prepared["target_language"])
    prepared["source_p_positive"] = pd.to_numeric(
        prepared["source_p_positive"], errors="raise"
    )
    if not prepared["source_p_positive"].between(0, 1).all():
        raise ValueError("source_p_positive values must be between 0 and 1")
    if (prepared["source_language"] == prepared["target_language"]).any():
        raise ValueError("source_language and target_language must differ")
    if prepared.duplicated(
        ["painting", "source_language", "target_language"]
    ).any():
        raise ValueError("ST2 input contains duplicate painting/language triples")
    return prepared.reset_index(drop=True)


def load_st2_input(path: str | Path) -> pd.DataFrame:
    """Load and validate a phase input CSV."""
    return prepare_st2_input(pd.read_csv(path))
