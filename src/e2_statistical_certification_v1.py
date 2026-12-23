"""E2: exact statistical certification evaluation."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import beta, binom, norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.cacd_px_v1 import certificate

ROOT = Path.cwd()

OUT = ROOT / "results/e2_statistical_certification_v1"

METHOD = ROOT / "src/cacd_px_v1.py"

ALPHA = 0.05
TAU = 0.20
L = 8

DELTA_SIM = ALPHA / (2 * L)
DELTA_PX = ALPHA / 2

SIZES = [50, 100, 200, 300, 400, 800, 1600]

CURVE_SIZES = [50, 100, 200, 400, 800, 1600]

TABLE_N = 300

EXCESS_TARGET = 0.05

PROBABILITIES = [
    0.00, 0.01, 0.05, 0.10,
    0.19, 0.20, 0.21, 0.25,
    0.50, 0.75, 0.79, 0.80,
    0.81, 0.90, 0.95, 0.99,
    1.00
]

METHODS = [
    "Uncorrected plug-in",
    "Normal approximation",
    "CACD-Hoeffding",
    "CACD-Empirical Bernstein",
    "CACD-Clopper-Pearson",
    "CACD-PX"
]

CERTIFIED = METHODS[2:]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        ) + "\n"
    )

require(
    not OUT.exists(),
    "Output directory already exists"
)

OUT.mkdir(parents=True)

method_hash = sha(METHOD)

# Record the complete design before evaluation.

protocol = {
    "experiment": "E2",
    "status": "SPECIFIED_BEFORE_EVALUATION",
    "method": "CACD-PX-v1.0",
    "method_sha256": method_hash,
    "method_modified": False,
    "alpha": ALPHA,
    "release_threshold": TAU,
    "coalition_family_size": L,
    "simultaneous_tail_error": DELTA_SIM,
    "projection_tail_error": DELTA_PX,
    "sample_sizes": SIZES,
    "figure_sample_sizes": CURVE_SIZES,
    "table_sample_size": TABLE_N,
    "probability_grid": PROBABILITIES,
    "methods": METHODS,
    "evaluation": "exact_binomial_enumeration",
    "sampling": "independent_marginal_counts",
    "primary_reference": "Q=min(pc,1-pa)",
    "coverage_scope": "fixed_projection",
    "joint_bound_coverage_scope": (
        "candidate_upper_and_authorized_lower"
    ),
    "high_risk_definition": "Q>0.20",
    "aggregation": "uniform_over_fixed_grid",
    "certificate_excess": "signed_U_minus_Q",
    "sample_efficiency_target": EXCESS_TARGET,
    "target_selected_from_results": False,
    "identical_interventions": (
        "structural_zero_checked_separately"
    ),
    "additional_gpu_generations": 0
}

save_json(
    OUT / "analysis_protocol.json",
    protocol
)

print("===== E2 PROTOCOL RECORDED =====")

def cp_upper_array(n, delta):

    k = np.arange(n + 1)

    upper = np.ones(n + 1)

    upper[:-1] = beta.ppf(
        1 - delta,
        k[:-1] + 1,
        n - k[:-1]
    )

    return upper

def cp_lower_array(n, delta):

    k = np.arange(n + 1)

    lower = np.zeros(n + 1)

    lower[1:] = beta.ppf(
        delta,
        k[1:],
        n - k[1:] + 1
    )

    return lower

def bounds(method, n):

    p = np.arange(n + 1) / n

    if method == "Uncorrected plug-in":

        upper = p.copy()
        lower = p.copy()

    elif method == "Normal approximation":

        radius = norm.ppf(
            1 - DELTA_SIM
        ) * np.sqrt(
            p * (1 - p) / n
        )

        upper = p + radius
        lower = p - radius

    elif method == "CACD-Hoeffding":

        radius = np.sqrt(
            np.log(1 / DELTA_SIM) / (2 * n)
        )

        upper = p + radius
        lower = p - radius

    elif method == "CACD-Empirical Bernstein":

        variance = (
            n / (n - 1)
        ) * p * (1 - p)

        logterm = np.log(
            2 / DELTA_SIM
        )

        radius = (
            np.sqrt(
                2 * variance * logterm / n
            )
            + 7 * logterm / (3 * (n - 1))
        )

        upper = p + radius
        lower = p - radius

    elif method == "CACD-Clopper-Pearson":

        upper = cp_upper_array(
            n, DELTA_SIM
        )

        lower = cp_lower_array(
            n, DELTA_SIM
        )

    elif method == "CACD-PX":

        upper = cp_upper_array(
            n, DELTA_PX
        )

        lower = cp_lower_array(
            n, DELTA_PX
        )

    else:
        raise ValueError(method)

    upper = np.clip(upper, 0, 1)
    lower = np.clip(lower, 0, 1)

    require(
        np.isfinite(upper).all()
        and np.isfinite(lower).all(),
        "Nonfinite confidence bounds"
    )

    require(
        np.all(upper >= lower),
        "Invalid confidence bounds"
    )

    return upper, lower

print("===== VALIDATE FROZEN IMPLEMENTATION =====")

validation = []

for n in SIZES:

    upper, lower = bounds(
        "CACD-PX", n
    )

    counts = sorted(set([
        0, 1, n // 10,
        n // 2, n - 1, n
    ]))

    for kc in counts:
        for ka in counts:

            expected = min(
                upper[kc],
                1 - lower[ka]
            )

            actual = certificate(
                kc, ka,
                7, 5,
                n=n,
                alpha=ALPHA
            )["dependence_upper"]

            require(
                abs(expected - actual) < 1e-12,
                "Frozen CACD-PX mismatch"
            )

            validation.append({
                "n": n,
                "candidate_count": kc,
                "authorized_count": ka,
                "expected": expected,
                "actual": actual,
                "status": "PASS"
            })

    structural = certificate(
        n // 2, n // 2,
        7, 7,
        n=n,
        alpha=ALPHA
    )["dependence_upper"]

    require(
        structural == 0,
        "Structural-zero validation failed"
    )

pd.DataFrame(validation).to_csv(
    OUT / "implementation_validation.csv",
    index=False
)

print(
    f"Frozen method checks: "
    f"{len(validation)} PASS"
)

print("===== EXACT PROBABILITY EVALUATION =====")

rows = []

# Exact expected minimum:
#
# E[min(X,Y)] = integral P(X>t,Y>t) dt.
#
# Under independent counts this equals
# integral P(X>t)P(Y>t) dt.
#
# Discrete support permits exact summation.

def survival_on_grid(values, probs, grid):

    order = np.argsort(values)

    values = values[order]
    probs = probs[order]

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(probs)
    ])

    index = np.searchsorted(
        values, grid, side="right"
    )

    return np.clip(
        1 - cumulative[index],
        0, 1
    )

for n in SIZES:

    k = np.arange(n + 1)

    pmfs = {
        p: binom.pmf(k, n, p)
        for p in PROBABILITIES
    }

    for p, pmf in pmfs.items():

        require(
            abs(pmf.sum() - 1) < 1e-10,
            f"Invalid binomial PMF: {n}, {p}"
        )

    for method in METHODS:

        upper, lower = bounds(method, n)

        authorized_complement = 1 - lower

        support = np.unique(
            np.concatenate([
                [0.0, 1.0],
                upper,
                authorized_complement
            ])
        )

        left = support[:-1]
        widths = np.diff(support)

        surv_c = {
            p: survival_on_grid(
                upper, pmfs[p], left
            )
            for p in PROBABILITIES
        }

        surv_a = {
            p: survival_on_grid(
                authorized_complement,
                pmfs[p],
                left
            )
            for p in PROBABILITIES
        }

        for pc in PROBABILITIES:

            wc = pmfs[pc]

            for pa in PROBABILITIES:

                wa = pmfs[pa]

                # Rounded only to remove binary floating
                # representation error in decimal inputs.

                q = round(
                    min(pc, 1 - pa), 12
                )

                # Simultaneous coverage of the two
                # relevant marginal confidence bounds.

                cov_c = float(
                    wc[upper >= pc - 1e-12].sum()
                )

                cov_a = float(
                    wa[lower <= pa + 1e-12].sum()
                )

                joint_coverage = cov_c * cov_a

                # Coverage of the certificate itself:
                # min(Uc,1-La) >= Q.

                qcov_c = float(
                    wc[upper >= q - 1e-12].sum()
                )

                qcov_a = float(
                    wa[
                        authorized_complement
                        >= q - 1e-12
                    ].sum()
                )

                certificate_coverage = (
                    qcov_c * qcov_a
                )

                # Release occurs when either upper
                # component is <= the release threshold.

                nonrelease_c = float(
                    wc[upper > TAU + 1e-12].sum()
                )

                nonrelease_a = float(
                    wa[
                        authorized_complement
                        > TAU + 1e-12
                    ].sum()
                )

                permission = np.clip(
                    1 - nonrelease_c * nonrelease_a,
                    0, 1
                )

                expected_certificate = float(
                    np.dot(
                        widths,
                        surv_c[pc] * surv_a[pa]
                    )
                )

                excess = expected_certificate - q

                high_risk = q > TAU

                rows.append({
                    "method": method,
                    "n": n,
                    "pc": pc,
                    "pa": pa,
                    "Q": q,
                    "high_risk": high_risk,
                    "joint_bound_coverage":
                        joint_coverage,
                    "certificate_coverage":
                        certificate_coverage,
                    "permission_probability":
                        float(permission),
                    "false_certification":
                        float(permission)
                        if high_risk else np.nan,
                    "expected_certificate":
                        expected_certificate,
                    "expected_signed_excess":
                        excess
                })

        print(
            f"n={n:4d} | "
            f"{method}: COMPLETE"
        )

df = pd.DataFrame(rows)

expected_rows = (
    len(SIZES)
    * len(METHODS)
    * len(PROBABILITIES)**2
)

require(
    len(df) == expected_rows,
    "Incomplete probability evaluation"
)

df.to_csv(
    OUT / "exact_probability_results.csv",
    index=False
)

print("===== STATISTICAL GUARANTEE CHECKS =====")

# Numerical grid validation supplements, but does not
# replace, the analytical finite-sample guarantees.

checks = []

for method in CERTIFIED:

    sub = df[df.method == method]

    min_joint = float(
        sub.joint_bound_coverage.min()
    )

    min_cov = float(
        sub.certificate_coverage.min()
    )

    max_false = float(
        sub.false_certification.max()
    )

    require(
        min_joint >= 1 - ALPHA - 1e-9,
        f"Joint coverage violation: {method}"
    )

    require(
        min_cov >= 1 - ALPHA - 1e-9,
        f"Certificate coverage violation: {method}"
    )

    require(
        max_false <= ALPHA + 1e-9,
        f"False certification violation: {method}"
    )

    checks.append({
        "method": method,
        "minimum_joint_coverage": min_joint,
        "minimum_certificate_coverage": min_cov,
        "maximum_false_certification": max_false,
        "status": "PASS"
    })

pd.DataFrame(checks).to_csv(
    OUT / "guarantee_validation.csv",
    index=False
)

print("Certified methods: grid validation PASS")

print("===== TABLE II: STATISTICAL RELIABILITY =====")

table = []

for method in METHODS:

    sub = df[
        (df.method == method)
        & (df.n == TABLE_N)
    ]

    high = sub[sub.high_risk]

    compatible = sub[~sub.high_risk]

    table.append({
        "method": method,
        "n": TABLE_N,
        "mean_joint_coverage_pct":
            100 * sub.joint_bound_coverage.mean(),
        "minimum_joint_coverage_pct":
            100 * sub.joint_bound_coverage.min(),
        "mean_certificate_coverage_pct":
            100 * sub.certificate_coverage.mean(),
        "minimum_certificate_coverage_pct":
            100 * sub.certificate_coverage.min(),
        "mean_false_certification_pct":
            100 * high.false_certification.mean(),
        "maximum_false_certification_pct":
            100 * high.false_certification.max(),
        "mean_compatible_permission_pct":
            100 * compatible.permission_probability.mean(),
        "mean_certificate_excess":
            sub.expected_signed_excess.mean(),
        "valid_finite_sample_guarantee":
            method in CERTIFIED,
        "guarantee_scope": (
            "fixed_projection"
            if method == "CACD-PX"
            else "simultaneous_family_allocation"
            if method in CERTIFIED
            else "none_general_exact"
        )
    })

table_df = pd.DataFrame(table)

table_df.to_csv(
    OUT / "table_II_statistical_reliability.csv",
    index=False
)

print(
    table_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("===== FIGURE 2: SAMPLE EFFICIENCY =====")

curve = (
    df[
        df.method.isin(CERTIFIED)
        & df.n.isin(CURVE_SIZES)
    ]
    .groupby(["method", "n"], as_index=False)
    .agg(
        mean_excess=(
            "expected_signed_excess", "mean"
        ),
        maximum_excess=(
            "expected_signed_excess", "max"
        )
    )
)

curve.to_csv(
    OUT / "certificate_convergence.csv",
    index=False
)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

styles = {
    "CACD-Hoeffding": (
        "#0072B2", "o", "--"
    ),
    "CACD-Empirical Bernstein": (
        "#E69F00", "s", "-."
    ),
    "CACD-Clopper-Pearson": (
        "#D55E00", "^", ":"
    ),
    "CACD-PX": (
        "#009E73", "D", "-"
    )
}

fig, ax = plt.subplots(
    figsize=(5.5, 3.7),
    constrained_layout=True
)

for method in CERTIFIED:

    sub = curve[
        curve.method == method
    ].sort_values("n")

    color, marker, linestyle = styles[method]

    ax.plot(
        sub.n,
        sub.mean_excess,
        color=color,
        marker=marker,
        linestyle=linestyle,
        linewidth=2.0
        if method == "CACD-PX"
        else 1.4,
        markersize=4.5,
        label=method
    )

ax.axhline(
    EXCESS_TARGET,
    color="gray",
    linestyle="--",
    linewidth=.9,
    label="Excess target (0.05)"
)

ax.set_xscale("log", base=2)

ax.set_xticks(
    CURVE_SIZES,
    labels=[
        str(n) for n in CURVE_SIZES
    ]
)

ax.set_xlabel(
    "Marginal samples per intervention"
)

ax.set_ylabel(
    "Mean certificate excess"
)

ax.grid(
    alpha=.18,
    linewidth=.5
)

ax.legend(frameon=False)

fig.savefig(
    OUT / "figure_2_sample_efficiency.pdf",
    bbox_inches="tight"
)

fig.savefig(
    OUT / "figure_2_sample_efficiency.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)

print("===== SAMPLE EFFICIENCY QUANTIFICATION =====")

efficiency = []

for method in CERTIFIED:

    sub = curve[
        curve.method == method
    ].sort_values("n")

    eligible = sub[
        sub.mean_excess <= EXCESS_TARGET
    ]

    minimum_n = (
        int(eligible.n.iloc[0])
        if len(eligible) else None
    )

    excess_400 = float(
        sub.loc[
            sub.n == 400,
            "mean_excess"
        ].iloc[0]
    )

    efficiency.append({
        "method": method,
        "minimum_tested_n_at_target": minimum_n,
        "target_reached": minimum_n is not None,
        "mean_excess_at_n400": excess_400
    })

pd.DataFrame(efficiency).to_csv(
    OUT / "sample_efficiency_summary.csv",
    index=False
)

eff = {
    r["method"]: r
    for r in efficiency
}

h = eff["CACD-Hoeffding"]
px = eff["CACD-PX"]

sample_ratio = (
    h["minimum_tested_n_at_target"]
    / px["minimum_tested_n_at_target"]
    if h["target_reached"]
    and px["target_reached"]
    else None
)

excess_reduction = (
    100 * (
        h["mean_excess_at_n400"]
        - px["mean_excess_at_n400"]
    ) / h["mean_excess_at_n400"]
    if h["mean_excess_at_n400"] > 0
    else None
)

require(
    sha(METHOD) == method_hash,
    "Frozen method modified"
)

summary = {
    "status": "E2_STATISTICAL_EVALUATION_COMPLETE",
    "method": "CACD-PX-v1.0",
    "method_sha256": method_hash,
    "method_modified": False,
    "methods": len(METHODS),
    "probability_configurations":
        len(PROBABILITIES)**2,
    "sample_sizes": SIZES,
    "exact_evaluations": len(df),
    "monte_carlo_trials": 0,
    "new_gpu_generations": 0,
    "frozen_implementation_validation": True,
    "certified_grid_validation": True,
    "nominal_coverage": 1 - ALPHA,
    "release_threshold": TAU,
    "table_sample_size": TABLE_N,
    "excess_target": EXCESS_TARGET,
    "sample_efficiency": efficiency,
    "hoeffding_to_px_sample_ratio": sample_ratio,
    "px_excess_reduction_at_n400_pct":
        excess_reduction,
    "sample_ratio_scope":
        "minimum_tested_sample_sizes",
    "evaluation_scope":
        "independent_binomial_marginal_counts",
    "all_coalition_joint_coverage_measured":
        False,
    "theoretical_guarantee_scope_distinguished":
        True,
    "publication_tables": 1,
    "publication_figures": 1
}

save_json(
    OUT / "summary.json",
    summary
)

print(json.dumps(
    summary,
    indent=2,
    allow_nan=False
))

print("===== E2 COMPLETE =====")

