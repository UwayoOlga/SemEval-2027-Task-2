import unittest

import pandas as pd

from multisource_blend import MultiSourceBlend


class MultiSourceBlendTests(unittest.TestCase):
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
