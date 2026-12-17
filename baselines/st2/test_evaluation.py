import math
import unittest

import pandas as pd

from evaluation import build_validation_data, score_predictions


def annotation(painting, language, positive_count, split="val"):
    emotions = ["amusement"] * positive_count + ["anger"] * (5 - positive_count)
    return [
        {
            "painting": painting,
            "language": language,
            "emotion": emotion,
            "split": split,
            "image_name": "style/{}.jpg".format(painting),
        }
        for emotion in emotions
    ]


class ValidationDataTests(unittest.TestCase):
    def test_keeps_gold_target_values_out_of_model_inputs(self):
        annotations = pd.DataFrame(
            annotation("p1", "English", 4) + annotation("p1", "Hindi", 2)
        )
        phase_input = pd.DataFrame(
            [
                {
                    "painting": "p1",
                    "source_language": "English",
                    "target_language": "Hindi",
                    "source_p_positive": 0.8,
                }
            ]
        )

        inputs, targets = build_validation_data(annotations, phase_input)

        self.assertEqual(list(inputs.columns), [
            "painting",
            "source_language",
            "target_language",
            "source_p_positive",
        ])
        self.assertEqual(targets.loc[0, "target_k"], 2)
        self.assertEqual(targets.loc[0, "target_n"], 5)


class HierarchicalScoringTests(unittest.TestCase):
    def test_averages_language_pairs_then_targets(self):
        inputs = pd.DataFrame(
            [
                {"painting": "p1", "source_language": "S1", "target_language": "T"},
                {"painting": "p2", "source_language": "S1", "target_language": "T"},
                {"painting": "p1", "source_language": "S2", "target_language": "T"},
                {"painting": "p1", "source_language": "S1", "target_language": "T2"},
            ]
        )
        targets = inputs.copy()
        targets["target_k"] = [1, 1, 0, 1]
        targets["target_n"] = 1
        targets["target_p_positive"] = targets["target_k"]
        predictions = inputs.copy()
        predictions["p_positive"] = [0.9, 0.9, 0.5, 0.5]

        report = score_predictions(
            inputs,
            targets,
            predictions,
            min_source_partners=1,
            min_paintings=1,
        )
        expected = ((-math.log2(0.9) + 1) / 2 + 1) / 2

        self.assertAlmostEqual(report["log_loss_bits"], expected)
        target_t = report["target_scores"].set_index("target_language").loc["T"]
        self.assertEqual(target_t["source_partners"], 2)

    def test_rejects_missing_prediction_triples(self):
        inputs = pd.DataFrame(
            [
                {"painting": "p1", "source_language": "S1", "target_language": "T"}
            ]
        )
        targets = inputs.assign(target_k=1, target_n=1, target_p_positive=1.0)
        predictions = inputs.assign(p_positive=0.5).iloc[0:0]

        with self.assertRaisesRegex(ValueError, "do not match inputs"):
            score_predictions(
                inputs,
                targets,
                predictions,
                min_source_partners=1,
                min_paintings=1,
            )


if __name__ == "__main__":
    unittest.main()
