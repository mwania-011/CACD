"""
CACD E1 conditional-discordance reference analysis.

Per-case finite-sample inference under independent
paired replicates and marginal-preserving coupling.

The original CACD certificate is unchanged.
"""

from src.e1_statistics_v1 import paired_reference

from src.e1_paired_statistics_v1 import (
    lower_binomial,
    upper_binomial
)


def conditional_separation(
    candidate,
    authorized,
    alpha=0.05,
    attr_threshold=0.10,
    dependence_threshold=0.20
):

    ref = paired_reference(
        candidate, authorized
    )

    n = ref["n"]

    k10 = ref["joint_10"]
    k01 = ref["joint_01"]

    m = k10 + k01

    d = k10 / n
    r = k01 / n

    a = alpha / 3

    d_lower = lower_binomial(k10, n, a)

    s_upper = upper_binomial(m, n, a)

    theta_upper = (
        upper_binomial(k10, m, a)
        if m > 0 else 1.0
    )

    attr_upper = (
        s_upper
        * max(0.0, 2.0 * theta_upper - 1.0)
    )

    return {
        **ref,
        "discordant_pairs": m,
        "discordance_probability": m / n,
        "conditional_positive_probability": (
            k10 / m if m else None
        ),
        "paired_directional_attribution":
            max(0.0, d-r),
        "directional_attribution_upper":
            attr_upper,
        "dependence_lower_joint": d_lower,
        "discordance_upper": s_upper,
        "conditional_probability_upper":
            theta_upper,
        "joint_alpha": alpha,
        "empirical_hidden_dependence": (
            max(0.0, d-r) <= attr_threshold
            and d > dependence_threshold
        ),
        "supported_hidden_dependence": (
            attr_upper <= attr_threshold
            and d_lower > dependence_threshold
        )
    }
