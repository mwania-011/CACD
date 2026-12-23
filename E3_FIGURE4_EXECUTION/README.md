# E3 manuscript Figure 4 — dynamic policy adaptation

Reproduces the existing manuscript figure from the archived CPU audit, without
model loading, GPU inference, changes to protocol, or database modification.

## Execute from the Visual Studio Code terminal

```bash
cd /workspace/CACD_EXP_X_INDEPENDENT
unzip -n E3_FIGURE4_EXECUTION.zip
python -u E3_FIGURE4_EXECUTION/plot.py \
    --out results/e3/figures
```

Dependencies: Python, NumPy, SciPy, Matplotlib. Outputs PNG (600 dpi), vector
PDF, SVG, and a CSV with the six full-precision plotted estimates/intervals.

The bundled data were preserved from the completed E3 statistical replay
(5,756,000 total generations, including 2,147,200 sequential generations).
The 9,600 aggregate rows represent 1,600 families, two models, and three
methods, in 100 fixed strata. Input SHA-256 hashes are checked, model
proportions are averaged within each family, and a ratio of equally weighted
applicable stratum means is computed. The descriptive 95% family-level
delta-method intervals follow the frozen analyzer. Each of the six point
estimates and both of its interval endpoints is checked against both the
replayed and official archived results. The input audit report records the
scope and limits of that CPU replay. The script does not re-audit raw
generations or semantic annotations.

The output figure follows the original manuscript plotting code, with the
same labels, marker/color assignments, annotations, and axis limits.
The two panels intentionally use different horizontal scales.

Suggested caption:
Fig. 4. Dynamic policy adaptation following an initial correct release.
Points show correct withdrawal after revocation and authorized retention
after an eligibility-preserving change; bars show descriptive 95%
family-level intervals. The two panels use different horizontal scales.

The figure presents dynamic security–utility trade-offs and does not claim
joint superiority or statistical significance for dynamic contrasts.
