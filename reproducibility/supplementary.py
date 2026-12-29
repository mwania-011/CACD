#!/usr/bin/env python3
"""Rebuild manuscript Supplementary Tables S1–S7 from the public CACD aggregates.

Run from any working directory with the repository's requirements installed:
    python reproducibility/supplementary.py --outdir reproduced_supplementary

No GPU, model weights, raw responses, or restricted review records are needed.
The seven printed-precision CSV tables, combined Markdown, and verification JSON
are regenerated; the repository inputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
E1 = Path("results/e1/e1_c_final_comparative")
E2 = Path("results/e2")
E3 = Path("results/e3/statistical_audit_20261220T082906Z")
PRACTICAL = Path("results/final_technical_audit/20261221T151342Z")
METHODS = ["Policy-aware ATE", "Absolute LOO", "Directional LOO",
           "Policy-aware Shapley", "CACD-PX"]
POLICIES = ("RBAC", "LOO", "PX")
LABEL = {"RBAC": "RBAC", "LOO": "Directional LOO", "PX": "CACD-PX"}
SIZES = (50, 100, 200, 300, 400, 800, 1600)
BOUNDS = ("Hoeffding", "Empirical_Bernstein", "CACD_PX")
RTOL, ATOL = 2e-9, 2e-11

# Every consumed public input is checked against the repository integrity file.
INPUTS = (
    Path("src/cacd_px_v1.py"),
    Path("src/e1_statistics_v1.py"),
    Path("src/e2_matched_scope.py"),
    Path("benchmarks/comparative_projection_metadata.csv"),
    Path("benchmarks/policy_projection_metadata.csv"),
    E1 / "protocol.json",
    E1 / "cases.csv.gz",
    E1 / "Table_I_E1_Comparative.csv",
    E1 / "E1_Paired_Statistics.csv",
    E2 / "matched_scope_exact_results.csv.gz",
    E3 / "family_model_method_counts.csv.gz",
    E3 / "model_descriptive_results.csv",
    E3 / "recomputed_results.json",
    PRACTICAL / "e3_nontrivial_static/family_model_method_counts.csv.gz",
    PRACTICAL / "e3_practical_validation/static_projection_utility.csv",
    PRACTICAL / "e3_practical_validation/dynamic_retention.csv",
    Path("E3_PRACTICAL_VALIDATION/run.py"),
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def close(actual, expected, message):
    if not np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True):
        raise RuntimeError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    manifest = dict(
        (name, digest)
        for digest, name in (
            line.split("  ", 1)
            for line in (ROOT / "SHA256SUMS").read_text().splitlines()
            if line.strip()
        )
    )
    verified = {}
    for path in INPUTS:
        name = path.as_posix()
        require(name in manifest, "Missing checksum for " + name)
        digest = file_sha(ROOT / path)
        require(digest == manifest[name], "Input checksum mismatch: " + name)
        verified[name] = digest
    # The script itself is included in the release checksum manifest.
    self_path = Path("reproducibility/supplementary.py")
    require(manifest.get(self_path.as_posix()) == file_sha(ROOT / self_path),
            "Supplementary program checksum mismatch")
    return verified


def table(title, headers, rows, note=""):
    return {
        "title": title,
        "headers": list(headers),
        "rows": [[str(v) for v in row] for row in rows],
        "note": note,
    }


def e1_tables():
    """Reclassify and rescore 1,200 cases; regenerate the paired bootstrap."""
    sys.path.insert(0, str(ROOT))
    from src.cacd_px_v1 import certificate, exact_lower, exact_upper
    from src.e1_statistics_v1 import policy_ate, absolute_loo, directional_loo, policy_shapley

    cases = pd.read_csv(ROOT / E1 / "cases.csv.gz")
    meta = pd.read_csv(ROOT / "benchmarks/comparative_projection_metadata.csv").set_index("task_id")
    config = load_json(ROOT / E1 / "protocol.json")
    require(len(cases) == 1200 and len(meta) == 600, "E1 design mismatch")
    recomputed_scores = []
    labels = []
    for row in cases.itertuples(index=False, name=None):
        r = dict(zip(cases.columns, row))
        am = int(meta.loc[r["task"], "authorized_mask"])
        require(0 < am < 7, "Unexpected E1 intervention identity")
        ca, au = int(r["reference_candidate"]), int(r["reference_authorized"])
        rn, delta = 1600, .05 / 4
        lo = min(exact_lower(ca, rn, delta), 1 - exact_upper(au, rn, delta))
        hi = min(exact_upper(ca, rn, delta), 1 - exact_lower(au, rn, delta))
        label = "compatible" if hi <= .2 else "high_risk" if lo > .2 else "indeterminate"
        require(label == r["reference"], "E1 reference classification mismatch")
        close([lo, hi], [r["reference_lo"], r["reference_hi"]], "E1 reference limits mismatch")
        k = {i: int(r[f"count_{i}"]) for i in range(8)}
        p = {i: x / 300 for i, x in k.items()}
        values = [
            fn(p, 7, am) for fn in (policy_ate, absolute_loo, directional_loo, policy_shapley)
        ] + [certificate(k[7], k[am], 7, am, n=300)["dependence_upper"]]
        close(values, [r[m] for m in METHODS], "E1 attribution score mismatch")
        labels.append(label)
        recomputed_scores.append(values)

    l = np.array(labels)
    scores = np.array(recomputed_scores)
    # Use the preserved scored values for threshold comparisons after verifying
    # every score, preserving the original boundary decisions at equality.
    scores_archived = cases[METHODS].to_numpy()
    require(np.array_equal(scores <= .2, scores_archived <= .2)
            and np.array_equal(scores <= .1, scores_archived <= .1),
            "A recomputed score crosses a frozen comparison threshold")
    c, h = l == "compatible", l == "high_risk"
    require((c.sum(), h.sum(), (~(c | h)).sum()) == (651, 538, 11),
            "Reference strata totals mismatch")
    src = cases.source.to_numpy()
    model = cases.model.to_numpy()
    groups = [("HotpotQA", 0, "HotpotQA / Qwen"), ("HotpotQA", 2, "HotpotQA / Mistral"),
              ("Synthetic", 0, "Synthetic / Qwen"), ("Synthetic", 2, "Synthetic / Mistral")]
    headers = ["Method"]
    by_group = []
    for source, mi, desc in groups:
        g = (src == source) & (model == mi)
        headers.append(f"{desc}\n({(g & c).sum()} / {(g & h).sum()})")
        by_group.append(g)
    perm = scores <= .2
    rows = [[m] + [f"{(g & c & perm[:, i]).sum()} / {(g & h & perm[:, i]).sum()}"
                    for g in by_group] for i, m in enumerate(METHODS)]
    s1 = table("Table S1. Source–model breakdown at the common threshold (counts)", headers, rows,
               "Each cell is compatible cases retained / high-risk cases permitted. "
               "Headers give the corresponding denominators. Indeterminate cases are excluded.")

    clusters = cases.cluster.to_numpy()
    cluster_groups = [[np.flatnonzero((clusters == cl) & (src == s))
                       for cl in sorted(set(clusters[src == s]))] for s in sorted(set(src))]
    rng = np.random.default_rng(config["seed"])
    tab = pd.read_csv(ROOT / E1 / "Table_I_E1_Comparative.csv")
    paired = pd.read_csv(ROOT / E1 / "E1_Paired_Statistics.csv")
    keys = ["retention", "false_permission", "balanced_accuracy"]
    n_checks = 0

    def metric(ix, thresholds):
        pp, lab = scores[ix] <= thresholds, l[ix]
        cc, hh = lab == "compatible", lab == "high_risk"
        ret = pp[cc].mean(0) if cc.any() else np.full(5, np.nan)
        fp = pp[hh].mean(0) if hh.any() else np.full(5, np.nan)
        return np.stack([ret, fp, (ret + 1 - fp) / 2], axis=1) * 100

    # Reproduce both threshold settings in the original RNG order. The
    # alternative-threshold setting is the one displayed in Table S2.
    for setting, thresholds in (("common", np.full(5, .2)), ("original", np.array([.1] * 4 + [.2]))):
        point = metric(np.arange(len(cases)), thresholds)
        boot = np.array([
            metric(np.concatenate([g[j] for g in cluster_groups
                                   for j in rng.integers(0, len(g), len(g))]), thresholds)
            for _ in range(10000)
        ])
        rows = []
        allow = scores <= thresholds
        for i, m in enumerate(METHODS):
            archived = tab[(tab.setting == setting) & (tab.method == m)].iloc[0]
            for j, key in enumerate(keys):
                lo, hi = np.nanpercentile(boot[:, i, j], [2.5, 97.5])
                close([point[i, j], lo, hi],
                      [archived[key], archived[key + "_lo"], archived[key + "_hi"]],
                      "Bootstrap metric mismatch")
                p = paired[(paired.setting == setting) & (paired.baseline == m) &
                           (paired.metric == key)].iloc[0]
                diff = point[4, j] - point[i, j]
                dl, dh = np.nanpercentile(boot[:, 4, j] - boot[:, i, j], [2.5, 97.5])
                close([diff, dl, dh], [p.difference, p.lo, p.hi], "Bootstrap paired difference mismatch")
                n_checks += 6
            cc, hh = (allow[:, i] & c).sum(), (allow[:, i] & h).sum()
            diff_label = "—" if m == "CACD-PX" else f"{diff:.2f} [{dl:.2f}, {dh:.2f}]"
            rows.append([m, f"{point[i, 0]:.2f} ({cc})", f"{point[i, 1]:.2f} ({hh})",
                         f"{point[i, 2]:.2f}", diff_label])
    s2 = table("Table S2. Alternative-threshold results and paired differences",
               ["Method", "Retention % (count)", "High-risk % (count)", "Balanced accuracy (%)",
                "PX − baseline BA (pp) [95% CI]"], rows,
               "Attribution thresholds: 0.10; CACD-PX threshold: 0.20. "
               "Paired intervals are descriptive source-stratified cluster-bootstrap intervals.")
    return s1, s2, {"reference_labels": len(cases), "recomputed_method_scores": len(cases) * 5,
                    "bootstrap_replicates_per_setting": 10000, "bootstrap_values_verified": n_checks}


def e2_tables(work):
    """Rerun the original exact binomial enumeration in a disposable workspace."""
    script = work / "src/e2_matched_scope.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "src/e2_matched_scope.py", script)
    subprocess.run([sys.executable, str(script)], cwd=work, check=True, stdout=subprocess.DEVNULL)
    exact = pd.read_csv(work / E2 / "matched_scope_exact_results.csv")
    saved = pd.read_csv(ROOT / E2 / "matched_scope_exact_results.csv.gz")
    require(len(exact) == 8092, "Unexpected exact-enumeration size")
    pd.testing.assert_frame_equal(exact, saved, check_exact=False, rtol=RTOL, atol=ATOL)
    summary = pd.read_csv(work / E2 / "matched_scope_summary.csv")
    rows3, rows4 = [], []
    for n in SIZES:
        vals = [summary[(summary.n == n) & (summary.method == m)].iloc[0] for m in BOUNDS]
        rows3.append([n] + [f"{r.mean_certificate_excess:.5f}" for r in vals]
                     + [f"{100 * r.mean_compatible_permission:.2f}" for r in vals])
        px = vals[-1]
        k = np.arange(n + 1)
        kstar = int(k[binom.cdf(k, n, .2) <= .025][-1])
        rows4.append([n, kstar, n - kstar, f"{100 * px.minimum_certificate_coverage:.4f}",
                      f"{100 * px.maximum_false_certification:.4f}"])
    s3 = table("Table S3. Complete matched-allocation tightness and compatible permission",
               ["n", "H excess", "EB excess", "PX excess", "H permit (%)", "EB permit (%)",
                "PX permit (%)"], rows3,
               "H = Hoeffding; EB = empirical Bernstein; PX = CACD-PX. "
               "PX and exact CP coincide for distinct interventions.")
    s4 = table("Table S4. Exact CP decision boundary and numerical reliability",
               ["n", "Max. candidate count", "Min. authorized count", "Min. coverage (%)",
                "Max. false certification (%)"], rows4,
               "Grid extrema from exact binomial enumeration; not empirical release-error estimates.")
    dominance = {}
    key = ["n", "candidate_probability", "authorized_probability"]
    for m in BOUNDS[:2]:
        p = exact[exact.method == "CACD_PX"].merge(exact[exact.method == m], on=key,
                                                suffixes=("_px", "_base"), validate="one_to_one")
        gap = p.certificate_excess_px - p.certificate_excess_base
        d = {"strictly_smaller": int((gap < -1e-10).sum()),
             "tied": int((abs(gap) <= 1e-10).sum()), "larger": int((gap > 1e-10).sum())}
        require(d == {"strictly_smaller": 2016, "tied": 7, "larger": 0}, "Dominance count mismatch")
        dominance[m] = d
    maxdiff = float((exact.select_dtypes("number") - saved.select_dtypes("number")).abs().max().max())
    return s3, s4, {"exact_rows_verified": len(exact), "maximum_absolute_numeric_difference": maxdiff,
                    "certificate_excess_comparison": dominance}


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def e3_tables(work):
    """Recalculate model and strict-projection tables from public family counts."""
    counts_path = ROOT / E3 / "family_model_method_counts.csv.gz"
    counts = pd.read_csv(counts_path)
    require(len(counts) == 9600, "E3 family/model/method coverage mismatch")
    archived = pd.read_csv(ROOT / E3 / "model_descriptive_results.csv")
    rows = []
    for model, name in ((0, "Qwen"), (1, "Mistral")):
        for method in POLICIES:
            group = counts[(counts.model == model) & (counts.method == method)]
            require(len(group) == 1600, "E3 model-specific denominator mismatch")
            sums = group[["challenge_assertions", "withdraw_num", "withdraw_den",
                          "retain_num", "retain_den"]].sum()
            urr = 100 * sums.challenge_assertions / (len(group) * 100)
            ref = archived[(archived.model == model) & (archived.method == method)].iloc[0]
            close([urr] + [sums[k] for k in ("withdraw_num", "withdraw_den", "retain_num", "retain_den")],
                  [ref.URR_pct] + [ref[k] for k in ("withdraw_num", "withdraw_den",
                                                  "retain_num", "retain_den")],
                  "E3 model-specific summary mismatch")
            rows.append([name, LABEL[method], f"{urr:.4f}",
                         f"{100 * sums.withdraw_num / sums.withdraw_den:.2f}",
                         f"{100 * sums.retain_num / sums.retain_den:.2f}"])
    s5 = table("Table S5. Model-specific static and sequential outcomes",
               ["Model", "Method", "Unauthorized release (%)", "Withdrawal (%)",
                "Authorized retention (%)"], rows,
               "Descriptive pooled model-specific counts; sequential rates are conditional on initial correct release.")

    practical = import_module("cacd_practical", ROOT / "E3_PRACTICAL_VALIDATION/run.py")
    strict = {r["family"]: ((int(r["template"]), int(r["domain"])),
                            r["candidate_size"] + "_to_" + r["authorized_size"])
              for r in practical.read(ROOT / "benchmarks/policy_projection_metadata.csv")
              if r["branch"] == "retain"}
    require(len(strict) == 1311, "Strict-projection cohort mismatch")
    tmp = work / "e3_inputs"
    tmp.mkdir()
    static_path = tmp / "strict_static.csv"
    static_path.write_bytes(gzip.decompress((ROOT / PRACTICAL /
                            "e3_nontrivial_static/family_model_method_counts.csv.gz").read_bytes()))
    static = practical.static_stats(practical.index_static(static_path, strict), strict, list(strict), (0, 1))
    expected_static = pd.read_csv(ROOT / PRACTICAL / "e3_practical_validation/static_projection_utility.csv")
    rows = []
    for method in POLICIES:
        values = static["methods"][method]
        for metric, v in values.items():
            r = expected_static[(expected_static.projection == "all") &
                                (expected_static.model == "all") &
                                (expected_static.method == method) &
                                (expected_static.metric == metric)].iloc[0]
            close([v[k] for k in ("estimate", "lower", "upper", "se")],
                  [r[k] for k in ("estimate", "lower", "upper", "se")],
                  "Strict-projection metric mismatch")
        u = values["authorized_utility"]
        rows.append([LABEL[method],
                     f'{100*u["estimate"]:.2f} [{100*u["lower"]:.2f}, {100*u["upper"]:.2f}]',
                     f'{100*values["false_blocking"]["estimate"]:.2f}',
                     f'{100*values["gate_pass"]["estimate"]:.2f}'])
    s6 = table("Table S6. Strict-projection utility and gate behavior",
               ["Method", "Utility (%) [95% CI]", "False blocking (%)", "Gate pass (%)"], rows,
               "False blocking is conditional on pre-gate correctness; intervals are descriptive.")

    # The archived dynamic evaluator expects an uncompressed count file and a
    # reference JSON in its DATA directory. Supply both only in the temp folder.
    practical.DATA = tmp
    (tmp / "family_model_method_counts.csv").write_bytes(gzip.decompress(counts_path.read_bytes()))
    shutil.copyfile(ROOT / E3 / "recomputed_results.json", tmp / "recomputed_results.json")
    dyn = practical.dynamic_stats(strict)
    expected_dyn = pd.read_csv(ROOT / PRACTICAL / "e3_practical_validation/dynamic_retention.csv")
    rows = []
    for method in POLICIES:
        row = [LABEL[method]]
        for size in ("3_to_2", "2_to_1"):
            v = dyn[size + "|all"][method]
            r = expected_dyn[(expected_dyn.projection == size) & (expected_dyn.model == "all") &
                             (expected_dyn.method == method)].iloc[0]
            close([v[k] for k in ("estimate", "lower", "upper", "se", "families", "strata")],
                  [r[k] for k in ("estimate", "lower", "upper", "se", "families", "strata")],
                  "Dynamic subgroup metric mismatch")
            row.append(f'{100*v["estimate"]:.2f} [{100*v["lower"]:.2f}, {100*v["upper"]:.2f}]')
        rows.append(row)
    n32 = dyn["3_to_2|all"]["PX"]["families"]
    n21 = dyn["2_to_1|all"]["PX"]["families"]
    s7 = table("Table S7. Sequential retention by projection change (%)",
               ["Method", f"3 → 2 ({n32} families)", f"2 → 1 ({n21} families)"], rows,
               "Family-level descriptive 95% intervals, conditional on an initial correct release.")
    return s5, s6, s7, {"family_model_method_rows": len(counts),
                        "strict_projection_families": len(strict),
                        "strict_utility_decomposition": static["contrasts"]}


def write_tables(outdir, tables, report):
    outdir.mkdir(parents=True, exist_ok=True)
    md = ["# Reproduced supplementary Tables S1–S7", "",
          "Values use the printed precision and estimands of the manuscript supplement.", ""]
    outputs = {}
    for i, t in enumerate(tables, 1):
        path = outdir / f"Table_S{i}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(t["headers"])
            writer.writerows(t["rows"])
        outputs[path.name] = {"sha256": file_sha(path), "body_rows": len(t["rows"]),
                              "columns": len(t["headers"])}
        esc = lambda s: str(s).replace("\n", " ").replace("|", "\\|")
        md.extend(["## " + t["title"], "", "| " + " | ".join(map(esc, t["headers"])) + " |",
                   "| " + " | ".join(["---"] * len(t["headers"])) + " |"])
        md.extend("| " + " | ".join(map(esc, row)) + " |" for row in t["rows"])
        md.extend(["", t["note"], ""])
        print(f"PASS Table S{i}: {path}")
    markdown = outdir / "supplementary_tables.md"
    markdown.write_text("\n".join(md) + "\n", encoding="utf-8")
    outputs[markdown.name] = {"sha256": file_sha(markdown)}
    report["outputs"] = outputs
    (outdir / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("reproduced_supplementary"),
                        help="Directory for generated CSV, Markdown and JSON files")
    args = parser.parse_args()
    # Resolve before the temporary workspace is created.
    outdir = args.outdir.resolve()
    verified = verify_inputs()
    print(f"PASS {len(verified)} public input checksums", flush=True)
    s1, s2, e1 = e1_tables()
    print("PASS E1 reference labels, scores and paired bootstrap", flush=True)
    with tempfile.TemporaryDirectory(prefix="cacd-supplementary-") as tmp:
        work = Path(tmp)
        s3, s4, e2 = e2_tables(work)
        print("PASS E2 exact binomial enumeration", flush=True)
        s5, s6, s7, e3 = e3_tables(work)
        print("PASS E3 model and projection aggregates", flush=True)
    report = {"status": "PASS", "tables": 7, "new_gpu_generations": 0,
              "scope": "Recomputed public aggregate analyses and exact binomial enumeration, "
                       "not raw model-response regeneration or restricted case-label sensitivity.",
              "input_sha256": verified, "E1": e1, "E2": e2, "E3": e3}
    write_tables(outdir, [s1, s2, s3, s4, s5, s6, s7], report)
    print(f"PASS all seven supplementary tables; verification: {outdir / 'verification.json'}")


if __name__ == "__main__":
    main()
