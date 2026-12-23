import csv
import json
import numpy as np

from pathlib import Path
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e2"
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
TAU = 0.20

GRID = np.array([
    0, .01, .05, .10, .19, .20, .21,
    .25, .50, .75, .79, .80, .81,
    .90, .95, .99, 1
])

SIZES = [50, 100, 200, 300, 400, 800, 1600]

METHODS = ["CACD_PX", "Sidak_CP", "CACD_JX"]

def critical_count(n, delta):

    k = np.arange(n + 1)
    valid = k[binom.cdf(k, n, TAU) <= delta]

    return int(valid.max()) if len(valid) else -1


def release_probability(n, pc, q, c, b):

    fc = binom.cdf(c, n, pc)
    fz = binom.cdf(c, n, q)

    base = fc + fz - fc * fz

    extension = (
        (binom.cdf(b, n, pc) - fc)
        * (binom.cdf(b, n, q) - fz)
    )

    return float(np.clip(base + extension, 0, 1))


def construct_regions(n):

    cp = critical_count(n, ALPHA / 2)

    sidak = critical_count(
        n, 1 - np.sqrt(1 - ALPHA)
    )

    # Start from the stronger independent CP baseline.
    c = sidak
    b = c

    for k in range(c + 1, n + 1):

        size = release_probability(
            n, TAU, TAU, c, k
        )

        if size <= ALPHA:
            b = k
        else:
            break

    regions = {
        "CACD_PX": (cp, cp),
        "Sidak_CP": (sidak, sidak),
        "CACD_JX": (c, b)
    }

    assert cp <= sidak <= b

    for method, (a, z) in regions.items():

        size = release_probability(
            n, TAU, TAU, a, z
        )

        assert size <= ALPHA + 1e-12

    if b < n:

        assert release_probability(
            n, TAU, TAU, c, b + 1
        ) > ALPHA

    return regions


print("=" * 80)
print("E2 EXACT JOINT CERTIFICATION")
print("=" * 80)

print("Alpha:", ALPHA)
print("Dependence threshold:", TAU)
print("Sampling: independent binomials")
print("Optimization: maximal square extension")

rows = []
summary = []
power_rows = []

for n in SIZES:

    regions = construct_regions(n)

    print("\nSAMPLE SIZE:", n)

    for method, (c, b) in regions.items():

        worst = release_probability(
            n, TAU, TAU, c, b
        )

        group = []

        for pc in GRID:
            for q in GRID:

                Q = min(pc, q)

                permission = release_probability(
                    n, pc, q, c, b
                )

                px_c, px_b = regions["CACD_PX"]

                px_permission = release_probability(
                    n, pc, q, px_c, px_b
                )

                s_c, s_b = regions["Sidak_CP"]

                sidak_permission = release_probability(
                    n, pc, q, s_c, s_b
                )

                if method == "CACD_JX":

                    assert permission >= (
                        px_permission - 1e-12
                    )

                    assert permission >= (
                        sidak_permission - 1e-12
                    )

                group.append({
                    "method": method,
                    "n": n,
                    "candidate_probability": float(pc),
                    "authorized_probability": float(1-q),
                    "robust_dependence": float(Q),
                    "base_critical_count": c,
                    "joint_critical_count": b,
                    "permission_probability": permission,
                    "gain_vs_px":
                        permission - px_permission,
                    "gain_vs_sidak":
                        permission - sidak_permission
                })

        rows.extend(group)

        compatible = [
            r for r in group
            if r["robust_dependence"] <= TAU + 1e-12
        ]

        strict_compatible = [
            r for r in group
            if r["robust_dependence"] < TAU - 1e-12
        ]

        unsafe = [
            r for r in group
            if r["robust_dependence"] > TAU + 1e-12
        ]

        result = {
            "method": method,
            "n": n,
            "base_critical_count": c,
            "joint_critical_count": b,
            "added_square_count_pairs": (b-c)**2,
            "worst_case_null_probability": worst,
            "unused_error_budget": ALPHA-worst,
            "maximum_grid_false_certification": max(
                r["permission_probability"]
                for r in unsafe
            ),
            "mean_compatible_permission": float(np.mean([
                r["permission_probability"]
                for r in compatible
            ])),
            "mean_strict_compatible_permission":
                float(np.mean([
                    r["permission_probability"]
                    for r in strict_compatible
                ])),
            "mean_compatible_gain_vs_px":
                float(np.mean([
                    r["gain_vs_px"]
                    for r in compatible
                ])),
            "maximum_compatible_gain_vs_px": max(
                r["gain_vs_px"]
                for r in compatible
            ),
            "mean_compatible_gain_vs_sidak":
                float(np.mean([
                    r["gain_vs_sidak"]
                    for r in compatible
                ])),
            "maximum_compatible_gain_vs_sidak": max(
                r["gain_vs_sidak"]
                for r in compatible
            ),
            "error_target_met": worst <= ALPHA
        }

        summary.append(result)

        print(json.dumps(result, indent=2))

        # Worst nuisance probability for fixed Q is 1.
        # Balanced alternatives use pc=q=Q.
        for Q in (.05, .10, .15, .19):

            worst_power = release_probability(
                n, Q, 1.0, c, b
            )

            balanced_power = release_probability(
                n, Q, Q, c, b
            )

            power_rows.append({
                "method": method,
                "n": n,
                "Q": Q,
                "worst_nuisance_power": worst_power,
                "balanced_power": balanced_power
            })

assert len(rows) == 6069

print("\n========== POWER AND SAMPLE EFFICIENCY ==========")

efficiency = []

for method in METHODS:

    for Q in (.05, .10, .15, .19):

        g = [
            r for r in power_rows
            if r["method"] == method and r["Q"] == Q
        ]

        result = {
            "method": method,
            "Q": Q,
            "minimum_n_worst_power_80": min(
                (
                    r["n"] for r in g
                    if r["worst_nuisance_power"] >= .80
                ),
                default=None
            ),
            "minimum_n_balanced_power_80": min(
                (
                    r["n"] for r in g
                    if r["balanced_power"] >= .80
                ),
                default=None
            )
        }

        efficiency.append(result)
        print(json.dumps(result))

def save(name, records):

    with (OUT / name).open("w", newline="") as h:

        w = csv.DictWriter(
            h, fieldnames=list(records[0])
        )

        w.writeheader()
        w.writerows(records)

save("joint_exact_results.csv", rows)
save("joint_summary.csv", summary)
save("joint_power_results.csv", power_rows)
save("joint_sample_efficiency.csv", efficiency)

report = {
    "analysis": "exact_joint_release_region",
    "alpha": ALPHA,
    "tau": TAU,
    "exact_evaluations": len(rows),
    "independent_binomial_assumption": True,
    "global_optimality_claimed": False,
    "numeric_upper_certificate_constructed": False,
    "new_gpu_generations": 0,
    "summary": summary,
    "sample_efficiency": efficiency
}

(OUT / "joint_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\nExact evaluations:", len(rows))
print("RESULTS SAVED:", OUT)
print("Additional GPU generations: 0")
print("ANALYSIS COMPLETE")
