import unittest

import pandas as pd

from cross_validation import make_holdout_pairs, make_painting_folds


class PaintingFoldTests(unittest.TestCase):
    def test_folds_are_reproducible_and_partition_paintings(self):
        paintings = ["p{}".format(index) for index in range(11)]

        first = make_painting_folds(paintings, n_folds=4, seed=7)
        second = make_painting_folds(paintings, n_folds=4, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(set.union(*first), set(paintings))
        self.assertEqual(sum(len(fold) for fold in first), len(paintings))
        self.assertTrue(all(not first[i] & first[j] for i in range(4) for j in range(i)))


class HoldoutPairTests(unittest.TestCase):
    def test_sources_and_targets_are_disjoint_and_target_labels_are_separate(self):
        shares = pd.DataFrame(
            [
                {"painting": "p1", "language": "English", "k": 4, "n": 5, "p_positive": 0.8},
                {"painting": "p1", "language": "Hindi", "k": 2, "n": 5, "p_positive": 0.4},
                {"painting": "p1", "language": "Korean", "k": 1, "n": 5, "p_positive": 0.2},
                {"painting": "p1", "language": "Malay", "k": 3, "n": 5, "p_positive": 0.6},
            ]
        )

        inputs, targets = make_holdout_pairs(shares, seed=13)

        sources = set(inputs["source_language"])
        targets_in_input = set(inputs["target_language"])
        self.assertFalse(sources & targets_in_input)
        self.assertEqual(len(inputs), len(targets))
        self.assertEqual(
            list(inputs.columns),
            [
                "painting",
                "source_language",
                "target_language",
                "source_p_positive",
            ],
        )
        self.assertTrue({"target_k", "target_n"} <= set(targets.columns))


if __name__ == "__main__":
    unittest.main()
