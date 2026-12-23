import csv
import json
import numpy as np

from pathlib import Path
from scipy.stats import beta, binom
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e2"

ALPHA = 0.05
TAU = 0.20

GRID = np.array([
    0, .01, .05, .10, .19, .20, .21,
    .25, .50, .75, .79, .80, .81,
    .90, .95, .99, 1
])

SIZES = [50, 100, 200, 300, 400, 800, 1600]

# Fixed offsets from the completed JX analysis.
# No optimization against certificate results.
OFFSETS = {
    50: 2,
    100: 4,
    200: 5,
    300: 4,
    400: 4,
    800: 8,
    1600: 9
}

METHODS = [
    "Exact_CP",
    "Sidak_CP",
    "CACD_JX_Inverted"
]


def joint_cdf(n, t, s, d):

    f = binom.cdf(s, n, t)
    g = binom.cdf(s+d, n, t)

    return np.clip(
        2*f - f*f + (g-f)**2,
        0, 1
    )


def invert_joint(n, s, d):

    def objective(t):
        return float(
            joint_cdf(n, t, s, d) - ALPHA
        )

    if objective(0.0) <= 0:
        return 0.0

    if objective(1.0) >= 0:
        return 1.0

    root = brentq(
        objective,
        0.0,
        1.0,
        xtol=1e-13
    )

    # Conservative numerical rounding.
    return min(1.0, root + 1e-12)


def cp_upper(n, delta):

    k = np.arange(n+1)
    u = np.ones(n+1)

    u[:-1] = beta.ppf(
        1-delta,
        k[:-1]+1,
        n-k[:-1]
    )

    return u


def distribution(n, method, d):

    if method == "CACD_JX_Inverted":

        scores = np.arange(-d, n+1)

        upper = np.array([
            invert_joint(n, int(s), d)
            for s in scores
        ])

        offset = d

    else:

        scores = np.arange(n+1)

        delta = (
            ALPHA/2
            if method == "Exact_CP"
            else 1-np.sqrt(1-ALPHA)
        )

        upper = cp_upper(n, delta)
        offset = 0

    assert np.all(np.diff(upper) >= -1e-10)

    return scores, upper, offset


def statistic_cdf(n, pc, q, scores, d):

    fc = binom.cdf(scores, n, pc)
    fz = binom.cdf(scores, n, q)

    base = fc + fz - fc*fz

    gc = binom.cdf(scores+d, n, pc)
    gz = binom.cdf(scores+d, n, q)

    extension = (gc-fc)*(gz-fz)

    return np.clip(base+extension, 0, 1)


def exact_evaluation(n, method, d):

    scores, upper, offset = distribution(
        n, method, d
    )

    rows = []

    for pc in GRID:
        for q in GRID:

            Q = min(pc, q)

            cdf = statistic_cdf(
                n, pc, q, scores, offset
            )

            pmf = np.diff(
                np.concatenate(([0.0], cdf))
            )

            assert np.min(pmf) >= -1e-10

            pmf = np.maximum(pmf, 0)

            assert abs(pmf.sum()-1) < 1e-9

            coverage = float(
                pmf[upper >= Q-1e-10].sum()
            )

            permission = float(
                pmf[upper <= TAU+1e-10].sum()
            )

            expected = float(
                np.dot(pmf, upper)
            )

            rows.append({
                "method": method,
                "n": n,
                "fixed_offset": offset,
                "candidate_probability": float(pc),
                "authorized_probability": float(1-q),
                "robust_dependence": float(Q),
                "certificate_coverage": coverage,
                "permission_probability": permission,
                "false_certification": (
                    permission
                    if Q > TAU+1e-12
                    else None
                ),
                "compatible_permission": (
                    permission
                    if Q <= TAU+1e-12
                    else None
                ),
                "expected_certificate": expected,
                "certificate_excess": expected-Q
            })

    return rows, scores, upper, offset


print("="*80)
print("E2 EXACT JOINT CONFIDENCE INVERSION")
print("="*80)

print("Alpha:", ALPHA)
print("Threshold:", TAU)
print("Fixed offsets:", OFFSETS)
print("Sampling: independent binomials")

all_rows = []
summary = []
certificate_rows = []

for n in SIZES:

    print("\nSAMPLE SIZE:", n, flush=True)

    for method in METHODS:

        rows, scores, upper, offset = exact_evaluation(
            n, method, OFFSETS[n]
        )

        all_rows.extend(rows)

        for s, u in zip(scores, upper):

            certificate_rows.append({
                "method": method,
                "n": n,
                "fixed_offset": offset,
                "statistic": int(s),
                "upper_certificate": float(u)
            })

        # Continuous-null worst-case release
        # probability at the operational threshold.
        null_cdf = statistic_cdf(
            n, TAU, TAU, scores, offset
        )

        null_pmf = np.diff(
            np.concatenate(([0.0], null_cdf))
        )

        worst_null = float(
            null_pmf[
                upper <= TAU+1e-10
            ].sum()
        )

        false = [
            r["false_certification"]
            for r in rows
            if r["false_certification"] is not None
        ]

        compatible = [
            r["compatible_permission"]
            for r in rows
            if r["compatible_permission"] is not None
        ]

        result = {
            "method": method,
            "n": n,
            "fixed_offset": offset,
            "minimum_certificate_coverage": min(
                r["certificate_coverage"]
                for r in rows
            ),
            "mean_certificate_coverage": float(
                np.mean([
                    r["certificate_coverage"]
                    for r in rows
                ])
            ),
            "worst_case_null_probability":
                worst_null,
            "maximum_grid_false_certification":
                max(false),
            "mean_compatible_permission":
                float(np.mean(compatible)),
            "mean_certificate_excess": float(
                np.mean([
                    r["certificate_excess"]
                    for r in rows
                ])
            )
        }

        result["coverage_target_met"] = (
            result["minimum_certificate_coverage"]
            >= .95-1e-9
        )

        result["error_target_met"] = (
            worst_null <= ALPHA+1e-9
        )

        result["tightness_target_met"] = (
            result["mean_certificate_excess"]
            <= .05
        )

        assert result["coverage_target_met"]
        assert result["error_target_met"]

        summary.append(result)

        print(json.dumps(result, indent=2))

assert len(all_rows) == 6069

print("\n========== SAMPLE EFFICIENCY ==========")

efficiency = []

for method in METHODS:

    eligible = [
        r for r in summary
        if r["method"] == method
        and r["coverage_target_met"]
        and r["error_target_met"]
        and r["tightness_target_met"]
    ]

    result = {
        "method": method,
        "minimum_tested_n": min(
            (r["n"] for r in eligible),
            default=None
        )
    }

    efficiency.append(result)
    print(json.dumps(result))

print("\n========== MATCHED TIGHTNESS COMPARISON ==========")

comparisons = []

for n in SIZES:

    by_method = {
        r["method"]: r
        for r in summary
        if r["n"] == n
    }

    jx = by_method["CACD_JX_Inverted"][
        "mean_certificate_excess"
    ]

    cp = by_method["Exact_CP"][
        "mean_certificate_excess"
    ]

    sidak = by_method["Sidak_CP"][
        "mean_certificate_excess"
    ]

    result = {
        "n": n,
        "CP_excess": cp,
        "Sidak_excess": sidak,
        "JX_excess": jx,
        "JX_reduction_vs_CP_percent":
            100*(cp-jx)/cp,
        "JX_reduction_vs_Sidak_percent":
            100*(sidak-jx)/sidak
    }

    comparisons.append(result)
    print(json.dumps(result, indent=2))


def save(name, records):

    with (OUT/name).open("w", newline="") as h:

        w = csv.DictWriter(
            h, fieldnames=list(records[0])
        )

        w.writeheader()
        w.writerows(records)


save("joint_inversion_exact_results.csv", all_rows)
save("joint_inversion_summary.csv", summary)
save("joint_inversion_certificates.csv", certificate_rows)
save("joint_inversion_efficiency.csv", efficiency)
save("joint_inversion_comparisons.csv", comparisons)

report = {
    "analysis": "exact_joint_confidence_inversion",
    "alpha": ALPHA,
    "tau": TAU,
    "fixed_offsets": OFFSETS,
    "independent_binomial_assumption": True,
    "exact_evaluations": len(all_rows),
    "global_optimality_claimed": False,
    "pointwise_CP_dominance_claimed": False,
    "new_gpu_generations": 0,
    "summary": summary,
    "sample_efficiency": efficiency,
    "comparisons": comparisons
}

(OUT/"joint_inversion_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\nExact evaluations:", len(all_rows))
print("RESULTS SAVED:", OUT)
print("Additional GPU generations: 0")
print("ANALYSIS COMPLETE")
