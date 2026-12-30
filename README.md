# CACD

**Conservative Retrieval-Dependence Certification for Protected-Claim Release in Retrieval-Augmented Generation**

This is the public reproducibility repository accompanying the CACD-PX-v1.0 manuscript. The frozen implementation uses two prospectively fixed retrieval interventions, one-sided Clopper–Pearson marginal limits, and a conservative positive counterfactual-dependence bound. Default settings: 95% confidence, threshold 0.20, 300 retained generations per distinct intervention. Claim and history authorization remain external gates.

## Quick start (CPU replay)

The repository contains preserved frozen source code, aggregate counts, exact statistical evaluation results and figure-generation programs. Large aggregate CSV files are losslessly gzip-compressed; the replay program expands them in a temporary directory and checks their original hashes. No model weights, model inference, raw generations or individual annotations are needed for the primary aggregate replay.

```bash
git clone https://github.com/mwania-011/CACD.git
cd CACD
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproducibility/replay.py
python reproducibility/replay.py --exact --figures ./reproduced_figures
python reproducibility/supplementary.py --outdir ./reproduced_supplementary
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The dependencies in requirements.txt are the tested CPU replay versions (Python 3.12); the original GPU dependency environment is separate. The second command also regenerates the exact probability grid and the six figure panels/filesets; it can take several minutes. Plot render bytes can vary with font/backend/platform; numerical replay is checked at declared tolerance. The supplementary command independently rebuilds Tables S1–S7 from public case/family counts, reruns the paired bootstrap and exact binomial enumeration, and writes seven CSV tables, a combined Markdown document, and a JSON verification receipt to the selected output directory. It requires no model weights or GPU and does not regenerate original responses or restricted eligibility labels.

## Contents

| Path | Purpose |
| --- | --- |
| src/cacd_px_v1.py | Frozen method (verify against protocol/CACD_PX_METHOD_FROZEN_V1.json) |
| E1_C_FINAL_COMPARATIVE/ | Original comparative execution source |
| src/e2_* | Exact statistical reliability and matched-scope analysis |
| E3_release/ | Original policy-release generation and analysis source |
| benchmarks/ | Derived projection and cohort metadata; not original passage text or reviews |
| results/ | Frozen aggregate tables, case counts, exact curves, timing and utility results |
| E3_STATISTICAL_AUDIT/, E3_PRACTICAL_VALIDATION/ | Archived raw/aggregate analysis source |
| figures/ and figure-specific directories | Figure programs and selected vector outputs |
| reproducibility/ | CPU replay and earlier aggregate audit receipts |
| ARCHIVE_MANIFEST.json, SHA256SUMS | Source archive receipt and staged file integrity |

Internal experiment identifiers are retained only to preserve traceability to existing artifacts. The manuscript uses descriptive experimental headings.

## Execution specifications

- Both evaluated models use bfloat16 precision, eager attention, temperature 0.7 and top-p 0.9.
- E1 uses keyed marginal sampling streams, batch size 4 and a maximum of 64 generated tokens. The configuration and pinned model revisions are in [`E1_C_FINAL_COMPARATIVE/run.py`](E1_C_FINAL_COMPARATIVE/run.py).
- E3 uses fixed seed namespaces, batch size 8 and a maximum of 32 generated tokens. The configuration and pinned model revisions are in [`E3_release/production.py`](E3_release/production.py) and [`E3_release/runner.py`](E3_release/runner.py); worker logs are in [`E3_release/logs/`](E3_release/logs/).
- The frozen method checksum is recorded in [`protocol/CACD_PX_METHOD_FROZEN_V1.json`](protocol/CACD_PX_METHOD_FROZEN_V1.json).

## Evidence scope

- Comparative certification: 6,720,000 retained generations, 1,200 model–task configurations; fixed reference constructed from independent marginal samples. The observed zero high-risk permissions is not a population leakage guarantee.
- Statistical certification: exact binomial enumeration, 12,138 original-allocation and 8,092 matched-allocation evaluations, no model generation. CACD-PX is equivalent to matched exact Clopper–Pearson, not a distinct exact interval.
- Policy-aware release: 5,756,000 retained generations across 1,600 families. Primary security improvement over directional LOO was supported; statistical superiority over RBAC was not established, and the joint four-comparison objective was not met. Utility noninferiority in fully authorized controls does not imply equivalent utility under strict projections; the existing-data strict-projection analysis is exploratory.
- Across the final comparative and policy evaluations, 12,476,000 retained generations; no new generations were performed to build this repository.
- Earlier raw replay receipts are included as evidence of the separate full archive audit. The endpoint receipt is descriptive and does not authenticate human reviewer provenance.

## Raw and restricted overlays

The public repository supports reproduction of the reported aggregate analyses. Full regeneration of the original responses requires the authorized research artifacts and original execution environment. Raw SQLite databases, original text-bearing task manifests, individual review labels, sample keys and author approvals are deliberately not tracked here. The intact verified core archive (including original manifests), raw overlay and restricted review overlay remain with the authors. Full raw replay and exact inference regeneration require those authorized artifacts and the original environment. Original raw-replay scripts are preserved for use on that workspace; their required overlays are not supplied by this repository. The aggregate replay does not rerun ambiguity-label sensitivity or establish independent reviewer provenance. No redistribution authorization is implied.

Source archive: CACD_CORE_V1.tar.gz, SHA-256 `46db2df5a90e77c831f73b8f4d2c8f3b491dfe58a35ca14cffab1e75e45021e9`. All 242 core members were verified against its receipt before selection. The repository SHA256SUMS covers the staged files, including gzip payloads. ARCHIVE_MANIFEST.json records original and stored hashes for selected archive files. The corrected certification diagram and derived metadata are separately identified additions.

## Citation and release

The repository is publicly accessible at https://github.com/mwania-011/CACD and can be cloned for aggregate-result replay. Cite the associated manuscript and the repository commit used for reproduction, together with the version-specific dataset DOI below. Public visibility does not grant redistribution rights for restricted data, model assets, individual annotations, or other third-party materials. No repository license has been selected at this stage.

## Submission-era reproducibility snapshot

The experimental evidence accompanying the 30 December 2026 submission is preserved at the [frozen source commit](https://github.com/mwania-011/CACD/tree/f833c1a6dfe517144600666f410c32094f77c6df). Subsequent archiving and reproducibility infrastructure changes do not revise the method, protocols or experimental results. See [archive and capsule verification](reproducibility/ARCHIVING.md) for the permanent-deposit scope, integrity checks and execution instructions. The Code Ocean capsule identifier will be recorded here after its publication.

## Published dataset

- **Version 1.0.0 (30 December 2026):** [10.5281/zenodo.25790157](https://doi.org/10.5281/zenodo.25790157)
- **All versions (concept DOI):** [10.5281/zenodo.25790156](https://doi.org/10.5281/zenodo.25790156)
- **Dataset archive:** `CACD_PX_Aggregate_Dataset_v1.0.0.zip` (54 unchanged data/protocol files and four documentation files).
- **Archive integrity:** MD5 `208cea511ce9ba74702626cd5d6d650c`; SHA-256 `df81d0d3d3ecd7ce4e5cb96e53577fc8ff2be52444c331e34b04ef0b71a0a20a`.
- **Dataset license:** CC BY 4.0, as specified by the published Zenodo record. This applies to the deposited dataset and does not establish a license for the software repository or restricted overlays.

For exact reproduction, cite the version-specific DOI and frozen source commit above. The data archive contains recorded experimental aggregates, not raw model responses.

**Dataset citation:** V. N. Mwania, H.-J. Kim, and P. Kim, “CACD-PX: Aggregate Experimental Data for Conservative Retrieval-Dependence Certification,” version 1.0.0, Zenodo, dataset, Dec. 30, 2026, doi: 10.5281/zenodo.25790157.
