import unittest

import pandas as pd

from data import (
    aggregate_sentiment_shares,
    build_source_target_pairs,
    prepare_st2_input,
)


def annotation(painting, language, emotion, split="train"):
    return {
        "painting": painting,
        "language": language,
        "emotion": emotion,
        "split": split,
        "image_name": "style/{}.jpg".format(painting),
    }


class AggregateSentimentSharesTests(unittest.TestCase):
    def test_excludes_ambiguous_labels_before_applying_five_annotator_minimum(self):
        rows = [
            annotation("p1", "english", "amusement"),
            annotation("p1", "English", "awe"),
            annotation("p1", "English", "anger"),
            annotation("p1", "English", "something else"),
            annotation("p1", "English", "other"),
            annotation("p1", "English", "fear"),
            annotation("p2", "English", "amusement"),
            annotation("p2", "English", "awe"),
            annotation("p2", "English", "anger"),
            annotation("p2", "English", "fear"),
            annotation("p2", "English", "disgust"),
        ]

        shares = aggregate_sentiment_shares(pd.DataFrame(rows))

        self.assertEqual(shares["painting"].tolist(), ["p2"])
        self.assertEqual(shares.loc[0, "language"], "English")
        self.assertEqual(shares.loc[0, "k"], 2)
        self.assertEqual(shares.loc[0, "n"], 5)
        self.assertEqual(shares.loc[0, "p_positive"], 0.4)

    def test_split_is_applied_before_aggregation(self):
        rows = [
            annotation("p1", "English", "amusement", "train"),
            annotation("p1", "English", "awe", "train"),
            annotation("p1", "English", "anger", "val"),
        ]

        self.assertTrue(
            aggregate_sentiment_shares(
                pd.DataFrame(rows), split="train", min_annotators=3
            ).empty
        )
        val_shares = aggregate_sentiment_shares(
            pd.DataFrame(rows), split="val", min_annotators=1
        )
        self.assertEqual(val_shares.loc[0, "p_positive"], 0)

    def test_defaults_to_training_split_to_reduce_leakage_risk(self):
        rows = [
            annotation("p1", "English", "amusement", "train"),
            annotation("p1", "English", "anger", "train"),
            annotation("p1", "English", "amusement", "val"),
            annotation("p1", "English", "amusement", "val"),
            annotation("p1", "English", "amusement", "val"),
        ]

        shares = aggregate_sentiment_shares(
            pd.DataFrame(rows), min_annotators=1
        )

        self.assertEqual(shares.loc[0, "n"], 2)
        self.assertEqual(shares.loc[0, "p_positive"], 0.5)


class SourceTargetPairTests(unittest.TestCase):
    def test_creates_ordered_pairs_without_same_language_rows(self):
        shares = pd.DataFrame(
            [
                {
                    "painting": "p1",
                    "language": "English",
                    "k": 4,
                    "n": 5,
                    "p_positive": 0.8,
                },
                {
                    "painting": "p1",
                    "language": "Hindi",
                    "k": 2,
                    "n": 5,
                    "p_positive": 0.4,
                },
            ]
        )

        pairs = build_source_target_pairs(shares)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(
            set(zip(pairs["source_language"], pairs["target_language"])),
            {("English", "Hindi"), ("Hindi", "English")},
        )
        self.assertTrue({"target_k", "target_n", "target_p_positive"} <= set(pairs))


class ST2InputTests(unittest.TestCase):
    def test_normalizes_and_keeps_only_valid_input_columns(self):
        data = pd.DataFrame(
            [
                {
                    "painting": " p1 ",
                    "source_language": "english",
                    "target_language": " Hindi ",
                    "source_p_positive": 0.6,
                    "extra": "ignored",
                }
            ]
        )

        prepared = prepare_st2_input(data)

        self.assertEqual(
            list(prepared.columns),
            ["painting", "source_language", "target_language", "source_p_positive"],
        )
        self.assertEqual(prepared.loc[0, "painting"], "p1")
        self.assertEqual(prepared.loc[0, "source_language"], "English")
        self.assertEqual(prepared.loc[0, "target_language"], "Hindi")

    def test_rejects_out_of_range_source_share(self):
        data = pd.DataFrame(
            [
                {
                    "painting": "p1",
                    "source_language": "English",
                    "target_language": "Hindi",
                    "source_p_positive": 1.1,
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            prepare_st2_input(data)


if __name__ == "__main__":
    unittest.main()
