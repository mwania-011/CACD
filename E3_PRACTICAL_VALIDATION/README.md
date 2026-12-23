# E3 practical validation (existing generations only)

This consolidated CPU audit uses the previously executed strict-projection static replay and the archived verified E3 sequential count export. It does not launch inference, reopen E2, change labels, thresholds or certification code, regenerate the benchmark, or overwrite results.

## One-touch execution

Place the ZIP in the original project root. Execute:

```bash
cd /workspace/CACD_EXP_X_INDEPENDENT
unzip -n E3_PRACTICAL_VALIDATION.zip && \
python -u E3_PRACTICAL_VALIDATION/run.py \
    --root "$PWD" \
    --audit-dir results/final_technical_audit/20261221T151342Z \
    --out results/final_technical_audit/20261221T151342Z/e3_practical_validation
```

Requirements: existing Python environment with NumPy and SciPy; source tree E3_release; the existing audit directory including e3_nontrivial_static/family_model_method_counts.csv and nontrivial_static_utility.json. No CUDA or model initialization. A new output directory is required. If the count export is missing, recover it from the previous audit, not by regenerating outputs. If sources fail hashes, stop and resolve the discrepancy.

The script searches original E3_release, logs, relevant archive and results/e3 files for production timing records. Additional log paths can be supplied with repeated `--log PATH` options. It only accepts nonmock JSON completion records matching the original production fingerprint, consistent reported rate, and expected model/partition. Full calibration or evaluation stages are inferred only from exact matching generated counts; duplicate copies are collapsed and multiple distinct matching completions remain unresolved. Partial and ambiguous records are reported without summing them. Missing records are reported as missing evidence, not zero overhead. E1 historical throughput is explicitly a proxy, not E3 measurement.

## Outputs
- practical_audit.json: complete static, sequential and overhead results.
- static_projection_utility.csv: all-cohort and 3-to-2 / 2-to-1, model-stratified utility, pre-gate correctness, withholding, ratios and paired decomposition.
- dynamic_retention.csv: original sequential retention by model and projection size; distinct conditional denominators retained.
- timing_evidence.json: matched execution-log records, provenance, partial or missing stages and workload.
- verified_findings.json (already in bundle): actual static summary previously uploaded after successful server replay, algebraic decomposition, local archived dynamic subgroup results and clearly identified E1 throughput proxy.

The complete static count export remains on the user's server. It is validated for cohort, gate/count consistency and exact aggregate reproduction against the previously uploaded summary. The new per-model/size static analysis is not yet run on those real count rows in the local scratch environment. The included synthetic tests exercise decomposition and log handling, not new empirical outcomes.

## Scope and manuscript interpretation
The strict retain-state subset is defined by original eligibility labels, true external gates and genuine subset projections, not selected by observed method results. All 1,311 families and both models are included. Static pre-gate correctness is the correct-answer fraction for the method's actual context; authorized utility is correct released fraction; gate loss is correct pre-gate fraction minus authorized utility; false blocking divides blocked correct outcomes by all pre-gate correct outcomes using equal-cell means. Gate pass is configuration-level, not response-level. The static difference between RBAC and PX decomposes arithmetically into context-associated pre-gate correctness difference and PX withholding; this is not an isolated causal effect of document deletion across all policies. All subgroup analyses are exploratory, with unadjusted descriptive fixed-cell 95% intervals (degenerate intervals are not exact guarantees). No post-hoc noninferiority or superiority declaration.

The original primary static controls all used identical candidate and authorized contexts. Their identical utility remains valid but cannot be generalized to distinct projections. Sequential retention conditions on method-specific initial correct release, so contrasts are descriptive rather than identically conditioned paired outcomes. Existing primary E3 security comparisons and joint decision are unchanged. E3's retrospective practical results must be retained even when unfavorable.

For a fresh distinct projection, frozen PX needs 300 draws per arm, 600 in total; for genuinely identical intervention under the same-counterfactual assumption the dependence certificate is identically zero without drawing either arm. Exhaustive all-coalition sampling at n=300 requires 1,200 draws for K=2 and 2,400 for K=3. These are sampling workload counts after policy mapping, not measured latency. E3 shared calibration streams across states and methods, hence the actual recorded total is not equivalent to multiplying 600 by the number of states. Original production elapsed seconds exclude loading and some prechecks; include generation, database operations and integrity checks. Do not label summed worker elapsed time as GPU-kernel time or claim real-time deployment.

No new confirmatory experiment or stronger contemporary system comparison is supplied by this audit.
