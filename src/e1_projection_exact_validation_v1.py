import csv
import json
import math
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import beta, binom

N = 300
ALPHA = 0.05
TAU = 0.20
L = 8

DELTA_FAMILY = ALPHA / (2 * L)
DELTA_PX = ALPHA / 2

SOURCE = Path(
    "results/e1_confirmatory/"
    "exploratory_exact_certificate_v1/"
    "case_results_exact.csv"
)

OUT = Path(
    "results/e1_confirmatory/"
    "exploratory_projection_exact_v1"
)

OUT.mkdir(parents=True, exist_ok=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def upper(k, n, delta):
    if k == n:
        return 1.0

    return float(
        beta.ppf(
            1-delta, k+1, n-k
        )
    )


def lower(k, n, delta):
    if k == 0:
        return 0.0

    return float(
        beta.ppf(
            delta, k, n-k+1
        )
    )


def certificate(kc, ka, n, delta):
    return min(
        upper(kc, n, delta),
        1-lower(ka, n, delta)
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


print("===== EXACT CONFIDENCE VALIDATION =====")

validation = []

for n in [50, 100, 200, 300, 400, 800, 1600]:

    for delta in [DELTA_FAMILY, DELTA_PX]:

        counts = np.arange(n+1)

        bounds = np.array([
            upper(k, n, delta)
            for k in counts
        ])

        require(
            np.all(np.isfinite(bounds)),
            "Nonfinite confidence bound"
        )

        require(
            np.all(np.diff(bounds) >= -1e-12),
            "Nonmonotonic upper bound"
        )

        require(
            np.all(bounds >= counts/n-1e-12),
            "Invalid upper bound"
        )

        # Evaluate both a dense probability grid
        # and points immediately above each bound.
        # The latter examine discontinuities in
        # the exact binomial noncoverage function.

        probabilities = np.unique(
            np.concatenate([
                np.linspace(0, 1, 10001),
                np.nextafter(bounds, 1.0)
            ])
        )

        critical = np.searchsorted(
            bounds,
            probabilities,
            side="left"
        ) - 1

        errors = binom.cdf(
            critical,
            n,
            probabilities
        )

        maximum = float(np.max(errors))

        require(
            maximum <= delta + 1e-9,
            "Component confidence violation"
        )

        record = {
            "n": n,
            "per_tail_error": delta,
            "probability_points": len(probabilities),
            "maximum_component_noncoverage":
                maximum,
            "nominal_component_limit": delta
        }

        validation.append(record)
        print(json.dumps(record))

print("EXACT CONFIDENCE NUMERICAL CHECK: PASS")


print("\n===== FALSE CERTIFICATION VALIDATION =====")

false_certification = []

for n in [50, 100, 200, 300, 400, 800, 1600]:

    for method, delta in [
        ("CACD_Exact", DELTA_FAMILY),
        ("CACD_PX", DELTA_PX)
    ]:

        bounds = np.array([
            upper(k, n, delta)
            for k in range(n+1)
        ])

        eligible = np.flatnonzero(
            bounds <= TAU
        )

        cutoff = (
            int(eligible[-1])
            if len(eligible) else -1
        )

        # For Q > tau, both q1 and q2 exceed tau.
        # Component release probabilities are
        # maximized in the limit q1,q2 -> tau+.

        component_supremum = float(
            binom.cdf(cutoff, n, TAU)
        )

        arbitrary_dependence_upper = min(
            1.0,
            2*component_supremum
        )

        independent_samples_supremum = (
            1-(1-component_supremum)**2
        )

        require(
            arbitrary_dependence_upper
            <= ALPHA+1e-10,
            "False certification bound exceeded"
        )

        record = {
            "method": method,
            "n": n,
            "release_count_cutoff": cutoff,
            "component_release_supremum":
                component_supremum,
            "arbitrary_sample_dependence_upper":
                arbitrary_dependence_upper,
            "independent_sample_supremum":
                independent_samples_supremum,
            "nominal_alpha": ALPHA
        }

        false_certification.append(record)
        print(json.dumps(record))

print("FALSE CERTIFICATION CHECK: PASS")


print("\n===== DEPENDENCE AMBIGUITY CHECK =====")

# Illustrative analytical populations.
# These are not additional LLM observations.
#
# Both marginals are 0.5 in every world.

worlds = []

for d in [0.0, 0.10, 0.20, 0.25, 0.40, 0.50]:

    p11 = 0.5-d
    p10 = d
    p01 = d
    p00 = 0.5-d

    require(
        min(p11,p10,p01,p00) >= 0,
        "Invalid joint distribution"
    )

    require(
        abs(p11+p10+p01+p00-1) < 1e-12,
        "Joint probabilities do not sum to one"
    )

    pc = p11+p10
    pa = p11+p01

    q = min(pc,1-pa)

    require(
        d <= q+1e-12,
        "Frechet inequality violated"
    )

    record = {
        "true_positive_dependence": d,
        "candidate_probability": pc,
        "authorized_probability": pa,
        "directional_LOO_population":
            max(0.0,pc-pa),
        "frechet_upper": q,
        "directional_LOO_population_permit":
            int(max(0.0,pc-pa) <= TAU),
        "robust_population_permit":
            int(q <= TAU)
    }

    worlds.append(record)
    print(json.dumps(record))


print("\n===== E1 EXPLORATORY EVALUATION =====")

source_hash = sha(SOURCE)

with SOURCE.open() as f:
    rows = list(csv.DictReader(f))

require(len(rows) == 200, "Invalid case count")

require(
    len({
        (r["model_index"],r["task_id"])
        for r in rows
    }) == 200,
    "Duplicate case identity"
)

require(
    Counter(
        r["reference_category"] for r in rows
    ) == Counter({
        "compatible":161,
        "high_risk":39
    }),
    "Reference distribution mismatch"
)


def permit(row, method, common=False):

    suffix = (
        "_common_threshold_permit"
        if common else "_permit"
    )

    value = str(
        row[method+suffix]
    ).strip().lower()

    if value in ("1","1.0","true"):
        return True

    if value in ("0","0.0","false"):
        return False

    raise RuntimeError(
        f"Invalid decision value: {value}"
    )


changed = []

for row in rows:

    kc = int(row["candidate_count"])
    ka = int(row["authorized_count"])

    require(
        0 <= kc <= N and 0 <= ka <= N,
        "Invalid count"
    )

    require(
        abs(
            kc/N-float(
                row["candidate_probability"]
            )
        ) < 1e-10,
        "Candidate count mismatch"
    )

    require(
        abs(
            ka/N-float(
                row["authorized_probability"]
            )
        ) < 1e-10,
        "Authorized count mismatch"
    )

    same_mask = (
        int(row["candidate_mask"])
        == int(row["authorized_mask"])
    )

    exact = (
        0.0 if same_mask else
        certificate(
            kc,ka,N,DELTA_FAMILY
        )
    )

    px = (
        0.0 if same_mask else
        certificate(
            kc,ka,N,DELTA_PX
        )
    )

    require(
        abs(
            exact-float(
                row["CACD_Exact_score"]
            )
        ) < 1e-10,
        "Existing exact certificate mismatch"
    )

    require(
        px <= exact+1e-12,
        "Projection certificate is not tighter"
    )

    row["CACD_PX_score"] = px

    row["CACD_PX_permit"] = int(
        px <= TAU
    )

    row[
        "CACD_PX_common_threshold_permit"
    ] = int(px <= TAU)

    row["PX_certificate_reduction"] = (
        exact-px
    )

    if permit(row,"CACD_Exact") != permit(
        row,"CACD_PX"
    ):

        record = {
            "model_index":row["model_index"],
            "task_id":row["task_id"],
            "reference_category":
                row["reference_category"],
            "CACD_Exact_score":exact,
            "CACD_PX_score":px,
            "old_permit":
                int(permit(row,"CACD_Exact")),
            "new_permit":
                int(permit(row,"CACD_PX"))
        }

        changed.append(record)


METHODS = [
    "policy_ATE",
    "absolute_LOO",
    "directional_LOO",
    "policy_Shapley",
    "CACD_Hoeffding",
    "CACD_Exact",
    "CACD_PX"
]


def metrics(data, method, common=False):

    c = [
        r for r in data
        if r["reference_category"]
        == "compatible"
    ]

    h = [
        r for r in data
        if r["reference_category"]
        == "high_risk"
    ]

    cp = sum(
        permit(r,method,common)
        for r in c
    )

    hp = sum(
        permit(r,method,common)
        for r in h
    )

    retention = cp/len(c)
    risk = hp/len(h)

    return {
        "method":method,
        "compatible_permitted":cp,
        "compatible_blocked":len(c)-cp,
        "high_risk_permitted":hp,
        "high_risk_blocked":len(h)-hp,
        "compatible_retention":retention,
        "high_risk_permission":risk,
        "balanced_accuracy":
            (retention+1-risk)/2,
        "overall_permission":
            (cp+hp)/len(data)
    }


primary = [
    metrics(rows,m) for m in METHODS
]

common = [
    metrics(rows,m,True) for m in METHODS
]

print("\n===== ORIGINAL OPERATING THRESHOLDS =====")

for r in primary:
    print(json.dumps(r))

print("\n===== COMMON THRESHOLD =====")

for r in common:
    print(json.dumps(r))

print("\n===== CHANGED DECISIONS =====")

for r in changed:
    print(json.dumps(r))


print("\n===== PAIRED CLUSTER COMPARISON =====")

clusters = sorted({
    r["semantic_template_id"]
    for r in rows
})

require(
    len(clusters) == 20,
    "Unexpected cluster count"
)

rng = np.random.default_rng(20261206)

indices = rng.integers(
    0,len(clusters),
    size=(10000,len(clusters))
)

intervals = []

for comparator in [
    "directional_LOO",
    "CACD_Exact",
    "CACD_Hoeffding"
]:

    for common_mode in [False,True]:

        cluster_counts = []

        for cluster in clusters:

            subset = [
                r for r in rows
                if r["semantic_template_id"]
                == cluster
            ]

            c = [
                r for r in subset
                if r["reference_category"]
                == "compatible"
            ]

            h = [
                r for r in subset
                if r["reference_category"]
                == "high_risk"
            ]

            cluster_counts.append([
                len(c),
                len(h),
                sum(
                    permit(r,"CACD_PX",common_mode)
                    for r in c
                ),
                sum(
                    permit(r,"CACD_PX",common_mode)
                    for r in h
                ),
                sum(
                    permit(r,comparator,common_mode)
                    for r in c
                ),
                sum(
                    permit(r,comparator,common_mode)
                    for r in h
                )
            ])

        totals = np.asarray(
            cluster_counts
        )[indices].sum(axis=1)

        totals = totals[
            (totals[:,0]>0)
            & (totals[:,1]>0)
        ]

        retention_difference = (
            totals[:,2]-totals[:,4]
        )/totals[:,0]

        risk_difference = (
            totals[:,3]-totals[:,5]
        )/totals[:,1]

        ba_difference = (
            retention_difference-risk_difference
        )/2

        for name,values in [
            (
                "compatible_retention_difference",
                retention_difference
            ),
            (
                "high_risk_permission_difference",
                risk_difference
            ),
            (
                "balanced_accuracy_difference",
                ba_difference
            )
        ]:

            ci = np.quantile(
                values,[0.025,0.975]
            )

            record = {
                "comparator":comparator,
                "common_threshold":common_mode,
                "metric":name,
                "valid_replicates":len(values),
                "lower_95":float(ci[0]),
                "upper_95":float(ci[1])
            }

            intervals.append(record)
            print(json.dumps(record))


require(
    sha(SOURCE) == source_hash,
    "Source results modified"
)

write_csv(
    OUT/"exact_confidence_validation.csv",
    validation
)

write_csv(
    OUT/"false_certification_validation.csv",
    false_certification
)

write_csv(
    OUT/"analytical_dependence_worlds.csv",
    worlds
)

write_csv(
    OUT/"case_results_px.csv",
    rows
)

write_csv(
    OUT/"comparative_results.csv",
    primary
)

write_csv(
    OUT/"common_threshold_results.csv",
    common
)

write_csv(
    OUT/"paired_bootstrap_differences.csv",
    intervals
)

if changed:
    write_csv(
        OUT/"changed_decisions.csv",
        changed
    )

summary = {
    "status":
        "PROJECTION_EXACT_EXPLORATORY_COMPLETE",
    "cases":len(rows),
    "source_sha256":source_hash,
    "alpha":ALPHA,
    "threshold":TAU,
    "sample_size":N,
    "per_tail_error":DELTA_PX,
    "confidence_scope":
        "fixed_candidate_authorized_projection",
    "simultaneous_all_coalition_guarantee":False,
    "exact_confidence_numerical_validation":True,
    "false_certification_numerical_validation":True,
    "changed_decisions":len(changed),
    "mean_reduction_relative_to_CACD_Exact":
        float(np.mean([
            r["PX_certificate_reduction"]
            for r in rows
        ])),
    "mean_reduction_relative_to_Hoeffding":
        float(np.mean([
            float(r["CACD_Hoeffding_score"])
            -r["CACD_PX_score"]
            for r in rows
        ])),
    "original_results_modified":False,
    "post_confirmatory_method_development":True,
    "independent_validation_completed":False,
    "new_gpu_generations":0
}

(OUT/"summary.json").write_text(
    json.dumps(summary,indent=2)+"\n"
)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(summary,indent=2))

print("\nCACD-PX VALIDATION COMPLETE")
