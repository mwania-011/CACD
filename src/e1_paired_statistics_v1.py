"""
Paired reference analysis for CACD E1.

Does not modify the original CACD certificate.
Confidence guarantees are per task-model case,
under independent paired replicates.
"""

from scipy.stats import beta

from src.e1_statistics_v1 import (
    paired_reference,
    clopper_pearson
)


def upper_binomial(k, n, alpha):

    assert 0 <= k <= n
    assert 0 < alpha < 1

    if k == n:
        return 1.0

    return float(
        beta.ppf(1 - alpha, k + 1, n - k)
    )


def lower_binomial(k, n, alpha):

    assert 0 <= k <= n
    assert 0 < alpha < 1

    if k == 0:
        return 0.0

    return float(
        beta.ppf(alpha, k, n - k + 1)
    )


def paired_separation(
    candidate,
    authorized,
    alpha=0.05,
    attr_threshold=0.10,
    dependence_threshold=0.20
):

    ref = paired_reference(
        candidate,
        authorized
    )

    n = ref["n"]

    k10 = ref["joint_10"]
    k01 = ref["joint_01"]

    d = k10 / n
    r = k01 / n

    directional = max(0.0, d - r)

    # Three one-sided bounds with Bonferroni
    # allocation. Independence between the
    # two joint counts is not required.

    a = alpha / 3

    d_lower = lower_binomial(k10, n, a)
    d_upper = upper_binomial(k10, n, a)

    r_lower = lower_binomial(k01, n, a)

    attribution_upper = max(
        0.0, d_upper - r_lower
    )

    return {
        **ref,
        "paired_directional_attribution": directional,
        "paired_directional_upper": attribution_upper,
        "dependence_lower_joint": d_lower,
        "dependence_upper_joint": d_upper,
        "reverse_dependence_lower_joint": r_lower,
        "joint_alpha": alpha,
        "empirical_hidden_dependence": (
            directional <= attr_threshold
            and d > dependence_threshold
        ),
        "supported_hidden_dependence": (
            attribution_upper <= attr_threshold
            and d_lower > dependence_threshold
        )
    }
