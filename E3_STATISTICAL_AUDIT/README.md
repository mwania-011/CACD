# E3 Statistical Audit — CPU-only replay

This package checks the previously reported E3 experiment against its archived
manifest, source hashes, semantic review hashes and frozen statistical plan.
It does not change CACD-PX, run inference, alter the SQLite databases, change
labels, or write to the existing E3 release directory. It imports the archived
frozen production helper functions only after checking their SHA-256 hashes.

## Execution
From the CACD project root, extract this ZIP with `unzip -n`. Run:
```bash
cd /workspace/CACD_EXP_X_INDEPENDENT
set -o pipefail
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p logs/e3 results/e3
python -u E3_STATISTICAL_AUDIT/audit.py \
  --e3-dir "$PWD/E3_release" \
  --out "$PWD/results/e3/statistical_audit_$stamp" \
  2>&1 | tee "logs/e3/statistical_audit_$stamp.log"
```
If the archived production files are located elsewhere, set `--e3-dir` to
their actual common directory. The script expects confirm_0_0.sqlite,
confirm_0_1.sqlite, confirm_1_0.sqlite and confirm_1_1.sqlite,
calibration_final.csv, evaluation_final.csv and the unchanged archived
production files, protocol, manifest, final labels, and eligibility
review materials. Requires numpy and scipy already installed for E3.
A hash or count mismatch is a stop condition: preserve the originals and
report the error instead of editing a protected artifact. Do not run
concurrently with a database writer.

The script streams one family from one model database at a time. It checks
SQLite integrity, partition identity, fingerprints, review hashes, exact
replicate coverage, seeds, prompt hashes, classifier output, policy decisions,
and sequential history links. It independently reimplements the fixed-cell
Welch-Satterthwaite intervals and dynamic ratio delta-method intervals,
reproduces the archived primary contrasts and static/dynamic summaries,
checks ambiguity sensitivity and reports descriptive model-specific counts.
All stored response labels are used as recorded; this is NOT a new semantic
adjudication or authentication of reviewers. No GPU is needed.

Upload the resulting timestamped `statistical_audit_*.tar.gz` (small family
aggregate files and audit report, no raw responses) and the matching audit log.
A successful replay is a reproducibility result, NOT a passing joint scientific
hypothesis. The archived joint primary decision is false.

A CPU-only mock test verified numerical agreement with the frozen analyzer
on a four-family fixture and rejection of a deliberately altered synthetic
prompt hash. No actual user production databases were available during
package construction; the full-data replay has not yet been run.

To rerun the synthetic unit test explicitly (not necessary before the
production audit):
```bash
python E3_STATISTICAL_AUDIT/test_mock.py "$PWD/E3_release"
```
