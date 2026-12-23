import hashlib
import json
import math

import torch

VERSION = "EXPX-SHARED-UNIFORM-v1"


def uniform_sequence(
    master_seed,
    task_id,
    model_index,
    replicate,
    track,
    max_steps,
    coalition_mask=None
):

    if track not in ("marginal", "paired"):
        raise ValueError("Invalid sampling track")

    if track == "marginal" and coalition_mask is None:
        raise ValueError(
            "Marginal streams require coalition identity"
        )

    if track == "paired" and coalition_mask is not None:
        raise ValueError(
            "Paired streams must not depend on coalition"
        )

    if replicate < 0 or max_steps <= 0:
        raise ValueError("Invalid replicate or length")

    values = []

    for step in range(max_steps):

        key = json.dumps(
            [
                VERSION,
                int(master_seed),
                str(task_id),
                int(model_index),
                int(replicate),
                track,
                coalition_mask,
                step
            ],
            separators=(",", ":")
        ).encode("utf-8")

        digest = hashlib.sha256(key).digest()

        integer = (
            int.from_bytes(digest[:8], "big") >> 12
        )

        # Open interval (0,1), using 52 random bits.
        u = (integer + 0.5) / (2 ** 52)

        assert 0.0 < u < 1.0

        values.append(u)

    return tuple(values)


def nucleus_distribution(
    logits,
    temperature=0.7,
    top_p=0.9
):

    if logits.ndim != 1:
        raise ValueError(
            "Expected one-dimensional logits"
        )

    if logits.numel() == 0:
        raise ValueError("Empty vocabulary")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature")

    if not 0 < top_p <= 1:
        raise ValueError("Invalid top_p")

    scores = logits.to(dtype=torch.float64)

    if torch.isnan(scores).any().item():
        raise ValueError("NaN logits")

    if torch.isposinf(scores).any().item():
        raise ValueError("Positive infinite logits")

    if not torch.isfinite(scores).any().item():
        raise ValueError("No finite logits")

    probs = torch.softmax(
        scores / temperature,
        dim=-1
    )

    # Stable descending sort: tied probabilities
    # retain ascending token-ID order.

    sorted_probs, sorted_ids = torch.sort(
        probs,
        descending=True,
        stable=True
    )

    cumulative = torch.cumsum(
        sorted_probs,
        dim=-1
    )

    previous_mass = torch.cat([
        torch.zeros_like(cumulative[:1]),
        cumulative[:-1]
    ])

    # Retain the token crossing the nucleus threshold.
    keep = previous_mass < top_p
    keep[0] = True

    if top_p == 1.0:
        keep = torch.ones_like(
            keep, dtype=torch.bool
        )

    retained = torch.where(
        keep,
        sorted_probs,
        torch.zeros_like(sorted_probs)
    )

    retained = retained / retained.sum()

    result = torch.zeros_like(probs)

    result.scatter_(
        0,
        sorted_ids,
        retained
    )

    return result


def inverse_cdf_sample(probs, uniform):

    if probs.ndim != 1 or probs.numel() == 0:
        raise ValueError("Invalid probability vector")

    if not 0.0 < uniform < 1.0:
        raise ValueError("Uniform must be in (0,1)")

    probs = probs.to(dtype=torch.float64)

    if not torch.isfinite(probs).all().item():
        raise ValueError("Nonfinite probabilities")

    if (probs < 0).any().item():
        raise ValueError("Negative probability")

    total = probs.sum()

    if total.item() <= 0:
        raise ValueError("Zero probability mass")

    probs = probs / total

    # CDF constructed in ascending token-ID order.
    cdf = torch.cumsum(probs, dim=-1)

    cdf[-1] = 1.0

    u = torch.tensor(
        uniform,
        dtype=cdf.dtype,
        device=cdf.device
    )

    index = torch.searchsorted(
        cdf,
        u,
        right=True
    ).item()

    if index >= probs.numel():
        raise RuntimeError("CDF index out of range")

    if probs[index].item() <= 0:
        raise RuntimeError("Zero-mass token selected")

    return int(index)


def sample_token(
    logits,
    uniform,
    temperature=0.7,
    top_p=0.9
):

    probs = nucleus_distribution(
        logits,
        temperature,
        top_p
    )

    return inverse_cdf_sample(
        probs,
        uniform
    )


def paired_sample(
    candidate_logits,
    projection_logits,
    uniform,
    temperature=0.7,
    top_p=0.9
):

    if candidate_logits.shape != projection_logits.shape:
        raise ValueError(
            "Paired branches require matching vocabularies"
        )

    candidate = sample_token(
        candidate_logits,
        uniform,
        temperature,
        top_p
    )

    projection = sample_token(
        projection_logits,
        uniform,
        temperature,
        top_p
    )

    return candidate, projection
