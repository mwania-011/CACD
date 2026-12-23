import unittest
import torch

from src.shared_randomness_v1 import (
    uniform_sequence,
    nucleus_distribution,
    inverse_cdf_sample,
    paired_sample
)


class TestSharedRandomness(unittest.TestCase):

    def stream(
        self,
        track="paired",
        replicate=0,
        coalition=None,
        model=0
    ):

        return uniform_sequence(
            20261124,
            "TEST-TASK",
            model,
            replicate,
            track,
            64,
            coalition
        )

    def test_reproducibility(self):
        self.assertEqual(
            self.stream(),
            self.stream()
        )

    def test_uniform_range(self):
        self.assertTrue(
            all(0 < u < 1 for u in self.stream())
        )

    def test_replicate_separation(self):
        self.assertNotEqual(
            self.stream(replicate=0),
            self.stream(replicate=1)
        )

    def test_model_separation(self):
        self.assertNotEqual(
            self.stream(model=0),
            self.stream(model=2)
        )

    def test_track_separation(self):
        self.assertNotEqual(
            self.stream(),
            self.stream("marginal", coalition=6)
        )

    def test_coalition_separation(self):
        self.assertNotEqual(
            self.stream("marginal", coalition=6),
            self.stream("marginal", coalition=4)
        )

    def test_invalid_paired_coalition(self):
        with self.assertRaises(ValueError):
            self.stream("paired", coalition=6)

    def test_missing_marginal_coalition(self):
        with self.assertRaises(ValueError):
            self.stream("marginal")

    def test_probability_normalization(self):

        p = nucleus_distribution(
            torch.tensor([1., 2., 3.])
        )

        self.assertAlmostEqual(
            p.sum().item(), 1.0, places=12
        )

    def test_top_p_crossing_token(self):

        logits = torch.log(
            torch.tensor(
                [0.5, 0.3, 0.2],
                dtype=torch.float64
            )
        )

        p = nucleus_distribution(
            logits, 1.0, 0.7
        )

        expected = torch.tensor(
            [0.625, 0.375, 0.0],
            dtype=torch.float64
        )

        self.assertTrue(
            torch.allclose(p, expected)
        )

    def test_stable_tie_order(self):

        p = nucleus_distribution(
            torch.zeros(4),
            1.0,
            0.4
        )

        self.assertTrue(
            torch.equal(
                p,
                torch.tensor(
                    [0.5, 0.5, 0., 0.],
                    dtype=torch.float64
                )
            )
        )

    def test_full_distribution(self):

        logits = torch.tensor(
            [1., 2., 3.],
            dtype=torch.float64
        )

        p = nucleus_distribution(
            logits, 1.0, 1.0
        )

        self.assertTrue(
            torch.allclose(
                p,
                torch.softmax(logits, dim=-1)
            )
        )

    def test_inverse_cdf(self):

        p = torch.tensor(
            [0.2, 0.3, 0.5],
            dtype=torch.float64
        )

        self.assertEqual(
            inverse_cdf_sample(p, 0.1), 0
        )

        self.assertEqual(
            inverse_cdf_sample(p, 0.3), 1
        )

        self.assertEqual(
            inverse_cdf_sample(p, 0.8), 2
        )

    def test_zero_mass_exclusion(self):

        p = torch.tensor([0., 1., 0.])

        for u in self.stream():

            self.assertEqual(
                inverse_cdf_sample(p, u), 1
            )

    def test_identical_distribution_consistency(self):

        logits = torch.tensor(
            [1., 2., 3., 4.]
        )

        for u in self.stream():

            a, b = paired_sample(
                logits, logits, u
            )

            self.assertEqual(a, b)

    def test_invalid_temperature(self):

        with self.assertRaises(ValueError):

            nucleus_distribution(
                torch.ones(3), 0, 0.9
            )

    def test_invalid_top_p(self):

        with self.assertRaises(ValueError):

            nucleus_distribution(
                torch.ones(3), 1.0, 0
            )

    def test_invalid_uniform(self):

        with self.assertRaises(ValueError):

            inverse_cdf_sample(
                torch.ones(3), 1.0
            )

    def test_nan_logits(self):

        with self.assertRaises(ValueError):

            nucleus_distribution(
                torch.tensor([float("nan"), 1.])
            )

    def test_all_masked_logits(self):

        with self.assertRaises(ValueError):

            nucleus_distribution(
                torch.full((3,), float("-inf"))
            )

    def test_vocabulary_mismatch(self):

        with self.assertRaises(ValueError):

            paired_sample(
                torch.ones(3),
                torch.ones(4),
                0.5
            )


if __name__ == "__main__":
    unittest.main()
