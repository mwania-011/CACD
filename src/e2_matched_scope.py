import csv
import json
import numpy as np

from pathlib import Path
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e2"
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
DELTA = ALPHA / 2
TAU = 0.20

GRID = np.array([
    0, .01, .05, .10, .19, .20, .21,
    .25, .50, .75, .79, .80, .81,
    .90, .95, .99, 1
])

SIZES = [50, 100, 200, 300, 400, 800, 1600]

METHODS = [
    "Hoeffding",
    "Empirical_Bernstein",
    "Exact_CP",
    "CACD_PX"
]

def upper_bounds(n, method):

    k = np.arange(n + 1)
    p = k / n

    if method == "Hoeffding":

        radius = np.sqrt(
            np.log(1 / DELTA) / (2 * n)
        )

        u = p + radius

    elif method == "Empirical_Bernstein":

        variance = n / (n - 1) * p * (1 - p)

        radius = (
            np.sqrt(
                2 * variance *
                np.log(2 / DELTA) / n
            )
            + 7 * np.log(2 / DELTA)
            / (3 * (n - 1))
        )

        u = p + radius

    elif method in ("Exact_CP", "CACD_PX"):

        u = np.ones(n + 1)

        u[:-1] = beta.ppf(
            1 - DELTA,
            k[:-1] + 1,
            n - k[:-1]
        )

    else:
        raise ValueError(method)

    return np.clip(u, 0, 1)


def exact_results(n, method):

    k = np.arange(n + 1)
    u = upper_bounds(n, method)

    # The second binomial variable counts
    # authorized nonassertions: q = 1-pa.

    pmf = np.array([
        binom.pmf(k, n, p)
        for p in GRID
    ])

    # Exact distribution of min(Uc, Uq).
    levels = np.unique(
        np.concatenate(([0.0], u, [1.0]))
    )

    widths = np.diff(levels)

    survival = np.array([
        pmf[:, u >= level].sum(axis=1)
        for level in levels[1:]
    ]).T

    expected = (
        survival * widths
    ) @ survival.T

    rows = []

    for i, pc in enumerate(GRID):
        for j, q in enumerate(GRID):

            pa = 1 - q
            Q = min(pc, q)

            # Exact simultaneous marginal coverage.
            joint = (
                pmf[i, u >= pc - 1e-12].sum()
                * pmf[j, u >= q - 1e-12].sum()
            )

            # Exact coverage of robust certificate.
            coverage = (
                pmf[i, u >= Q - 1e-12].sum()
                * pmf[j, u >= Q - 1e-12].sum()
            )

            # Permission when min(Uc,Uq) <= tau.
            permission = 1 - (
                pmf[i, u > TAU].sum()
                * pmf[j, u > TAU].sum()
            )

            permission = float(
                np.clip(permission, 0, 1)
            )

            rows.append({
                "method": method,
                "n": n,
                "candidate_probability": float(pc),
                "authorized_probability": float(pa),
                "robust_dependence": float(Q),
                "joint_coverage": float(joint),
                "certificate_coverage": float(coverage),
                "permission_probability": permission,
                "false_certification": (
                    permission
                    if Q > TAU + 1e-12
                    else None
                ),
                "compatible_permission": (
                    permission
                    if Q <= TAU + 1e-12
                    else None
                ),
                "expected_certificate":
                    float(expected[i, j]),
                "certificate_excess":
                    float(expected[i, j] - Q)
            })

    return rows


print("=" * 80)
print("E2 MATCHED-SCOPE CERTIFICATION")
print("=" * 80)

print("Confidence level:", 1 - ALPHA)
print("Per-tail error:", DELTA)
print("Probability configurations:", len(GRID)**2)
print("Sample sizes:", SIZES)
print("Sampling assumption: independent binomials")

all_rows = []
summary = []

for n in SIZES:

    # Mathematical equivalence check.
    assert np.array_equal(
        upper_bounds(n, "Exact_CP"),
        upper_bounds(n, "CACD_PX")
    )

    for method in METHODS:

        rows = exact_results(n, method)
        all_rows.extend(rows)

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
            "configurations": len(rows),
            "mean_joint_coverage": float(np.mean([
                r["joint_coverage"] for r in rows
            ])),
            "minimum_joint_coverage": min(
                r["joint_coverage"] for r in rows
            ),
            "mean_certificate_coverage": float(np.mean([
                r["certificate_coverage"] for r in rows
            ])),
            "minimum_certificate_coverage": min(
                r["certificate_coverage"] for r in rows
            ),
            "mean_false_certification":
                float(np.mean(false)),
            "maximum_false_certification": max(false),
            "mean_compatible_permission":
                float(np.mean(compatible)),
            "mean_certificate_excess": float(np.mean([
                r["certificate_excess"] for r in rows
            ]))
        }

        result["coverage_target_met"] = (
            result["minimum_certificate_coverage"]
            >= .95 - 1e-12
        )

        result["false_certification_target_met"] = (
            result["maximum_false_certification"]
            <= .05 + 1e-12
        )

        result["tightness_target_met"] = (
            result["mean_certificate_excess"] <= .05
        )

        summary.append(result)

        print(
            f"{method:22s} "
            f"n={n:4d} | "
            f"Coverage="
            f"{100*result['minimum_certificate_coverage']:.6f}% | "
            f"False="
            f"{100*result['maximum_false_certification']:.6f}% | "
            f"Excess="
            f"{result['mean_certificate_excess']:.8f}",
            flush=True
        )

assert len(all_rows) == 8092

print("\n========== SAMPLE EFFICIENCY ==========")

efficiency = []

for method in METHODS:

    eligible = [
        r for r in summary
        if r["method"] == method
        and r["coverage_target_met"]
        and r["false_certification_target_met"]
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

print("\n========== MATCHED COMPARISON AT N=300 ==========")

for r in summary:
    if r["n"] == 300:
        print(json.dumps(r, indent=2))

def save_csv(name, rows):

    with (OUT / name).open("w", newline="") as h:

        writer = csv.DictWriter(
            h, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

save_csv("matched_scope_exact_results.csv", all_rows)
save_csv("matched_scope_summary.csv", summary)
save_csv("matched_scope_sample_efficiency.csv", efficiency)

report = {
    "analysis": "matched_projection_scope",
    "alpha": ALPHA,
    "per_tail_alpha": DELTA,
    "tau": TAU,
    "probability_configurations": len(GRID)**2,
    "exact_evaluations": len(all_rows),
    "cp_px_equivalence_verified": True,
    "independent_binomial_assumption": True,
    "new_gpu_generations": 0,
    "sample_efficiency": efficiency,
    "summary": summary
}

(OUT / "matched_scope_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\nExact evaluations:", len(all_rows))
print("CP/PX equivalence: VERIFIED")
print("RESULTS SAVED:", OUT)
print("Additional GPU generations: 0")
print("ANALYSIS COMPLETE")
