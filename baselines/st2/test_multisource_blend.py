import unittest

import numpy as np
import pandas as pd

from data import build_source_target_pairs
from evaluation import TRIPLE_COLUMNS, score_predictions
from multisource_blend import MultiSourceBlend


class MultiSourceBlendTests(unittest.TestCase):
    def test_fast_weight_search_matches_official_grouped_scorer(self):
        shares = pd.DataFrame(
            [
                {"painting": "p1", "language": "English", "k": 4, "n": 5, "p_positive": 0.8},
                {"painting": "p1", "language": "Hindi", "k": 2, "n": 5, "p_positive": 0.4},
                {"painting": "p1", "language": "Korean", "k": 1, "n": 5, "p_positive": 0.2},
                {"painting": "p2", "language": "English", "k": 3, "n": 5, "p_positive": 0.6},
                {"painting": "p2", "language": "Hindi", "k": 1, "n": 5, "p_positive": 0.2},
                {"painting": "p2", "language": "Korean", "k": 4, "n": 5, "p_positive": 0.8},
            ]
        )
        pairs = build_source_target_pairs(shares)
        priors = shares.groupby("language")["k"].sum() / shares.groupby("language")["n"].sum()
        expected_weight = None
        expected_loss = float("inf")
        for weight in np.linspace(0, 1, 101):
            predictions = pairs[TRIPLE_COLUMNS].copy()
            predictions["p_positive"] = (
                pairs["target_language"].map(priors)
                + weight
                * (
                    pairs["source_p_positive"]
                    - pairs["source_language"].map(priors)
                )
            ).clip(0.01, 0.99)
            targets = pairs[
                TRIPLE_COLUMNS + ["target_k", "target_n", "target_p_positive"]
            ]
            inputs = pairs[
                TRIPLE_COLUMNS + ["source_p_positive"]
            ]
            loss = score_predictions(
                inputs,
                targets,
                predictions,
                min_source_partners=1,
                min_paintings=1,
            )["log_loss_bits"]
            if loss < expected_loss:
                expected_loss = loss
                expected_weight = float(weight)

        model = MultiSourceBlend().fit(shares)

        self.assertEqual(model.weight, expected_weight)

    def test_predicts_each_requested_triple_from_revealed_shares(self):
        shares = pd.DataFrame(
            [
                {"painting": "p1", "language": "English", "k": 4, "n": 5, "p_positive": 0.8},
                {"painting": "p1", "language": "Hindi", "k": 2, "n": 5, "p_positive": 0.4},
                {"painting": "p1", "language": "Korean", "k": 1, "n": 5, "p_positive": 0.2},
                {"painting": "p2", "language": "English", "k": 3, "n": 5, "p_positive": 0.6},
                {"painting": "p2", "language": "Hindi", "k": 1, "n": 5, "p_positive": 0.2},
                {"painting": "p2", "language": "Korean", "k": 4, "n": 5, "p_positive": 0.8},
            ]
        )
        phase_input = pd.DataFrame(
            [
                {
                    "painting": "p1",
                    "source_language": "English",
                    "target_language": "Hindi",
                    "source_p_positive": 0.8,
                },
                {
                    "painting": "p1",
                    "source_language": "Korean",
                    "target_language": "Hindi",
                    "source_p_positive": 0.2,
                },
            ]
        )

        model = MultiSourceBlend().fit(shares)
        predictions = model.predict(phase_input)

        self.assertEqual(len(predictions), len(phase_input))
        self.assertEqual(
            predictions[
                ["painting", "source_language", "target_language"]
            ].values.tolist(),
            phase_input[
                ["painting", "source_language", "target_language"]
            ].values.tolist(),
        )
        self.assertTrue(predictions["p_positive"].between(0, 1).all())
        self.assertEqual(predictions["p_positive"].nunique(), 1)


if __name__ == "__main__":
    unittest.main()
