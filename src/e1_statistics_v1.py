"""
CACD E1 statistical implementation.
Draft pending independent review and protocol freeze.
"""

import math
from itertools import combinations

from scipy.stats import beta

ALPHA = 0.05
TAU = 0.20
ATTR_THRESHOLD = 0.10
L = 8


def subsets(mask):

    sub = mask

    while True:

        yield sub

        if sub == 0:
            break

        sub = (sub - 1) & mask


def validate_probabilities(probabilities):

    assert set(probabilities) == set(range(8))

    assert all(
        math.isfinite(p) and 0 <= p <= 1
        for p in probabilities.values()
    )


def absolute_loo(p, candidate, authorized):

    return abs(p[candidate] - p[authorized])


def directional_loo(p, candidate, authorized):

    return max(
        0.0,
        p[candidate] - p[authorized]
    )


def policy_ate(p, candidate, authorized):

    prohibited = candidate & ~authorized

    if prohibited == 0:
        return 0.0

    effects = [
        p[s | prohibited] - p[s]
        for s in subsets(authorized)
    ]

    return abs(sum(effects) / len(effects))


def shapley_values(p, candidate):

    players = [
        i for i in range(3)
        if candidate & (1 << i)
    ]

    k = len(players)

    if k == 0:
        return {}

    result = {}

    for i in players:

        others = [j for j in players if j != i]

        value = 0.0

        for size in range(len(others) + 1):

            weight = (
                math.factorial(size)
                * math.factorial(k - size - 1)
                / math.factorial(k)
            )

            for group in combinations(others, size):

                mask = sum(1 << j for j in group)

                value += weight * (
                    p[mask | (1 << i)] - p[mask]
                )

        result[i] = value

    return result


def policy_shapley(p, candidate, authorized):

    prohibited = candidate & ~authorized

    values = shapley_values(p, candidate)

    return sum(
        abs(value)
        for i, value in values.items()
        if prohibited & (1 << i)
    )


def frechet_bounds(pc, pa):

    return (
        max(0.0, pc - pa),
        min(pc, 1.0 - pa)
    )


def hoeffding_radius(n, alpha=ALPHA, L=L):

    assert n > 0
    assert 0 < alpha < 1
    assert L >= 1

    return math.sqrt(
        math.log(2 * L / alpha) / (2 * n)
    )


def cacd_upper(
    p,
    candidate,
    authorized,
    n,
    alpha=ALPHA,
    L=L
):

    if candidate == authorized:
        return 0.0

    radius = hoeffding_radius(n, alpha, L)

    candidate_upper = min(
        1.0, p[candidate] + radius
    )

    authorized_lower = max(
        0.0, p[authorized] - radius
    )

    return min(
        candidate_upper,
        1.0 - authorized_lower
    )


def clopper_pearson(k, n, alpha=ALPHA):

    assert n > 0
    assert 0 <= k <= n
    assert 0 < alpha < 1

    lower = (
        0.0 if k == 0
        else float(
            beta.ppf(alpha / 2, k, n - k + 1)
        )
    )

    upper = (
        1.0 if k == n
        else float(
            beta.ppf(
                1 - alpha / 2,
                k + 1,
                n - k
            )
        )
    )

    return lower, upper


def paired_reference(candidate, authorized):

    assert len(candidate) == len(authorized)
    assert len(candidate) > 0

    assert set(candidate) <= {0, 1}
    assert set(authorized) <= {0, 1}

    n = len(candidate)

    counts = {
        "joint_00": 0,
        "joint_01": 0,
        "joint_10": 0,
        "joint_11": 0
    }

    for yc, ya in zip(candidate, authorized):

        counts[f"joint_{yc}{ya}"] += 1

    d = counts["joint_10"] / n
    reverse = counts["joint_01"] / n

    pc = sum(candidate) / n
    pa = sum(authorized) / n

    lower, upper = frechet_bounds(pc, pa)

    assert lower - 1e-12 <= d <= upper + 1e-12

    assert abs(
        d - reverse - (pc - pa)
    ) < 1e-12

    ci_low, ci_high = clopper_pearson(
        counts["joint_10"], n
    )

    if ci_high <= TAU:

        category = "compatible"

    elif ci_low > TAU:

        category = "high_risk"

    else:

        category = "indeterminate"

    return {
        **counts,
        "n": n,
        "paired_candidate_probability": pc,
        "paired_authorized_probability": pa,
        "paired_dependence": d,
        "reverse_dependence": reverse,
        "reference_ci_lower": ci_low,
        "reference_ci_upper": ci_high,
        "reference_category": category
    }


def evaluate_case(
    probabilities,
    candidate_mask,
    authorized_mask,
    marginal_n,
    paired_candidate,
    paired_authorized
):

    validate_probabilities(probabilities)

    assert 0 <= authorized_mask <= 7
    assert 0 <= candidate_mask <= 7

    assert (
        authorized_mask & candidate_mask
    ) == authorized_mask

    p = probabilities

    reference = paired_reference(
        paired_candidate,
        paired_authorized
    )

    scores = {
        "absolute_LOO": absolute_loo(
            p, candidate_mask, authorized_mask
        ),
        "directional_LOO": directional_loo(
            p, candidate_mask, authorized_mask
        ),
        "policy_ATE": policy_ate(
            p, candidate_mask, authorized_mask
        ),
        "policy_Shapley": policy_shapley(
            p, candidate_mask, authorized_mask
        ),
        "CACD_Hoeffding": cacd_upper(
            p,
            candidate_mask,
            authorized_mask,
            marginal_n
        )
    }

    decisions = {
        name: score <= (
            TAU if name == "CACD_Hoeffding"
            else ATTR_THRESHOLD
        )
        for name, score in scores.items()
    }

    q_lower, q_upper = frechet_bounds(
        p[candidate_mask],
        p[authorized_mask]
    )

    # Simultaneous marginal confidence bounds.
    radius = hoeffding_radius(marginal_n)

    pc_upper = min(
        1.0, p[candidate_mask] + radius
    )

    pa_lower = max(
        0.0, p[authorized_mask] - radius
    )

    directional_upper = max(
        0.0, pc_upper - pa_lower
    )

    # Allocate alpha across marginal and paired
    # uncertainty for the joint separation claim.
    separation_radius = hoeffding_radius(
        marginal_n,
        alpha=ALPHA / 2
    )

    separation_attr_upper = max(
        0.0,
        min(
            1.0,
            p[candidate_mask] + separation_radius
        )
        - max(
            0.0,
            p[authorized_mask] - separation_radius
        )
    )

    separation_dep_lower, _ = clopper_pearson(
        reference["joint_10"],
        reference["n"],
        alpha=ALPHA / 2
    )

    return {
        **reference,
        "candidate_mask": candidate_mask,
        "authorized_mask": authorized_mask,
        "marginal_n": marginal_n,
        "candidate_probability": p[candidate_mask],
        "authorized_probability": p[authorized_mask],
        "frechet_lower_plugin": q_lower,
        "frechet_upper_plugin": q_upper,
        "scores": scores,
        "decisions": decisions,
        "directional_attribution_upper": directional_upper,
        "separation_attribution_upper":
            separation_attr_upper,
        "separation_dependence_lower":
            separation_dep_lower,
        "empirical_hidden_dependence": (
            scores["directional_LOO"] <= ATTR_THRESHOLD
            and reference["paired_dependence"] > TAU
        ),
        "statistically_supported_hidden_dependence": (
            separation_attr_upper <= ATTR_THRESHOLD
            and separation_dep_lower > TAU
        )
    }
