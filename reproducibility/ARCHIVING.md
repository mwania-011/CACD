# Permanent archiving and reproducibility

## Frozen source

- Manuscript: Conservative Retrieval-Dependence Certification for Protected-Claim Release in Retrieval-Augmented Generation.
- Submission date: 30 December 2026.
- Source snapshot: [f833c1a6dfe517144600666f410c32094f77c6df](https://github.com/mwania-011/CACD/tree/f833c1a6dfe517144600666f410c32094f77c6df).
- Method SHA-256: `9c8f9801dbcddb8bade262e31842c3a2cecb577ea42da2b618301bf6c9f15967`.

The archive and capsule preparation copies the frozen inputs byte-for-byte. The repository's full snapshot comprises 139 Git blobs. The dataset preparation selects 54 already-public derived data and protocol files and records SHA-256, Git blob SHA-1, sizes, and CSV schemas/row counts. No raw responses, original benchmark passages, individual review records or restricted eligibility overlays are included. No new license is assigned by this documentation.

## Verification (30 December 2026)

The frozen snapshot's 139 Git blob identities and its 138 SHA-256 entries were checked. Both original replay programs completed successfully using Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, and Matplotlib 3.10.8:

- E1: 1,200 reference classifications and 6,000 method scores; 270 point estimates, intervals and differences reproduced with maximum absolute discrepancy 0.0 in the bootstrap check.
- E2: all 20,230 original- and matched-allocation exact evaluation rows.
- E3: primary, static, dynamic and strict-projection aggregate results, including 9,600 model–family–method rows.
- Six figure panels/filesets and all seven supplementary tables were regenerated. A separately extracted local capsule launch reproduced each of Tables S1–S7 byte-for-byte relative to the first replay.

The original model sampling ran on GPUs; the statistical replay, exact enumeration and figure generation do not require a GPU. The capsule does not regenerate the original model responses or restricted labels.

## Local verification

```bash
git clone https://github.com/mwania-011/CACD.git
cd CACD
git checkout f833c1a6dfe517144600666f410c32094f77c6df
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python reproducibility/replay.py --exact --figures ./reproduced_figures
python reproducibility/supplementary.py --outdir ./reproduced_supplementary
```

## Deposit status

A permanent dataset deposit and Code Ocean capsule publication require deposited-record identifiers and the authors' confirmed rights and license selections. The local capsule run does not constitute a Code Ocean platform verification. Only registered identifiers will be linked from this repository; no DOI has been asserted here.
