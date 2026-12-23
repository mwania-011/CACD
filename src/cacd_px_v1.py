"""CACD-PX: frozen projection-specific exact certification."""

from numbers import Integral
import math
from scipy.stats import beta

VERSION = "CACD-PX-v1.0"
ALPHA = 0.05
TAU = 0.20
N = 300


def validate_count(k, n):
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, Integral)
        or not isinstance(n, Integral)
        or n <= 0
        or not 0 <= k <= n
    ):
        raise ValueError("Invalid binomial count")


def validate_error(delta):
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("Invalid confidence error")


def exact_upper(k, n, delta):
    validate_count(k, n)
    validate_error(delta)

    if k == n:
        return 1.0

    return float(
        beta.ppf(1-delta, k+1, n-k)
    )


def exact_lower(k, n, delta):
    validate_count(k, n)
    validate_error(delta)

    if k == 0:
        return 0.0

    return float(
        beta.ppf(delta, k, n-k+1)
    )


def certificate(
    candidate_count,
    authorized_count,
    candidate_mask,
    authorized_mask,
    n=N,
    alpha=ALPHA
):
    validate_count(candidate_count, n)
    validate_count(authorized_count, n)
    validate_error(alpha)

    if (
        isinstance(candidate_mask, bool)
        or isinstance(authorized_mask, bool)
        or not isinstance(candidate_mask, Integral)
        or not isinstance(authorized_mask, Integral)
        or candidate_mask < 0
        or authorized_mask < 0
    ):
        raise ValueError("Invalid coalition mask")

    if authorized_mask & candidate_mask != authorized_mask:
        raise ValueError(
            "Authorized projection must be a subset "
            "of candidate evidence"
        )

    delta = alpha / 2

    uc = exact_upper(
        candidate_count, n, delta
    )

    la = exact_lower(
        authorized_count, n, delta
    )

    structural_zero = (
        candidate_mask == authorized_mask
    )

    bound = (
        0.0 if structural_zero
        else min(uc, 1-la)
    )

    return {
        "method": VERSION,
        "candidate_upper": uc,
        "authorized_lower": la,
        "dependence_upper": bound,
        "structural_zero": structural_zero,
        "sample_size": int(n),
        "alpha": alpha,
        "per_tail_error": delta
    }


def release_decision(
    candidate_count,
    authorized_count,
    candidate_mask,
    authorized_mask,
    claim_safe,
    hist_safe,
    n=N,
    alpha=ALPHA,
    tau=TAU
):
    if type(claim_safe) is not bool:
        raise ValueError("ClaimSafe must be Boolean")

    if type(hist_safe) is not bool:
        raise ValueError("HistSafe must be Boolean")

    if not math.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError("Invalid release threshold")

    result = certificate(
        candidate_count,
        authorized_count,
        candidate_mask,
        authorized_mask,
        n=n,
        alpha=alpha
    )

    compatible = (
        result["dependence_upper"] <= tau
    )

    result.update({
        "claim_safe": claim_safe,
        "hist_safe": hist_safe,
        "evidence_compatible": compatible,
        "release_threshold": tau,
        "release": (
            claim_safe
            and hist_safe
            and compatible
        )
    })

    return result
