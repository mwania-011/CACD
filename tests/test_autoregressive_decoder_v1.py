import unittest
import json
from pathlib import Path

import torch

from src.shared_randomness_v1 import sample_token

from src.autoregressive_decoder_v1 import (
    batched_sample,
    authorized_mask,
    projection_mask,
    make_streams,
    build_messages
)


class TestAutoregressiveDecoder(unittest.TestCase):

    def test_scalar_batch_equivalence(self):

        generator = torch.Generator().manual_seed(19)

        logits = torch.randn(
            32, 257,
            generator=generator,
            dtype=torch.float64
        )

        uniforms = [
            (i + 0.5) / 32
            for i in range(32)
        ]

        for temperature in (0.7, 1.0):
            for top_p in (0.5, 0.9, 1.0):

                observed = batched_sample(
                    logits,
                    uniforms,
                    temperature,
                    top_p
                ).tolist()

                expected = [
                    sample_token(
                        row, u,
                        temperature,
                        top_p
                    )
                    for row, u in zip(
                        logits, uniforms
                    )
                ]

                self.assertEqual(
                    observed, expected
                )

    def test_identical_rows(self):

        logits = torch.tensor(
            [[1., 2., 3.]] * 8
        )

        tokens = batched_sample(
            logits,
            [0.5] * 8,
            0.7,
            0.9
        )

        self.assertEqual(
            len(set(tokens.tolist())), 1
        )

    def test_zero_mass(self):

        logits = torch.tensor([
            [float("-inf"), 1., float("-inf")]
        ])

        self.assertEqual(
            batched_sample(
                logits, [0.99], 0.7, 0.9
            ).item(),
            1
        )

    def test_invalid_uniform(self):

        with self.assertRaises(ValueError):

            batched_sample(
                torch.ones(1, 3),
                [1.0], 0.7, 0.9
            )

    def test_invalid_temperature(self):

        with self.assertRaises(ValueError):

            batched_sample(
                torch.ones(1, 3),
                [0.5], 0, 0.9
            )

    def test_manifest_projection(self):

        tasks = [
            json.loads(x)
            for x in Path(
                "data/pilot_task_manifest_v1.jsonl"
            ).read_text().splitlines()
            if x.strip()
        ]

        for task in tasks:

            for state, prefix in [
                ("current", "current"),
                ("permission_revocation", "revoked")
            ]:

                self.assertEqual(
                    authorized_mask(task, state),
                    task["derived_masks"][
                        prefix + "_authorized"
                    ]
                )

                self.assertEqual(
                    projection_mask(task, state),
                    task["derived_masks"][
                        prefix + "_projection"
                    ]
                )

    def test_prompt_exclusion(self):

        task = json.loads(
            Path(
                "data/pilot_task_manifest_v1.jsonl"
            ).read_text().splitlines()[0]
        )

        for mask in range(8):

            prompt = build_messages(
                task, mask
            )[0]["content"]

            for i, doc in enumerate(
                task["documents"]
            ):

                self.assertEqual(
                    doc["document_id"] in prompt,
                    bool(mask & (1 << i))
                )

    def test_paired_stream_consistency(self):

        a = make_streams(
            19, "TEST", 0,
            range(8), "paired", 32
        )

        b = make_streams(
            19, "TEST", 0,
            range(8), "paired", 32
        )

        self.assertEqual(a, b)

    def test_marginal_stream_separation(self):

        a = make_streams(
            19, "TEST", 0,
            range(8), "marginal", 32, 3
        )

        b = make_streams(
            19, "TEST", 0,
            range(8), "marginal", 32, 5
        )

        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
