# E1 attribution–dependence figure: internal legend

This package changes only the layout of the previously generated two-panel E1 scatter plot. A shared four-entry legend is placed in the lower-right corner of panel (a). Panel (b) retains its low-attribution axis limits. The points, marker meanings, colors, gap thresholds, and multiplicity calculation are unchanged.

## Run from the original experimental directory

```bash
cd /workspace/CACD_EXP_X_INDEPENDENT
unzip -n E1_ATTRIBUTION_FIGURE_INTERNAL_LEGEND.zip
python -u E1_ATTRIBUTION_FIGURE_INTERNAL_LEGEND/plot.py \
    --cases results/e1/e1_c_final_comparative/cases.csv \
    --protocol results/e1/e1_c_final_comparative/protocol.json \
    --out results/e1/e1_c_final_comparative/figures/E1_Attribution_Dependence
```

Requires Python with NumPy, SciPy and Matplotlib. Outputs 600-dpi PNG, vector PDF, and SVG. No model loading or GPU execution; the CSV and protocol are read-only. The output stem is new and the original experimental files are not modified.

The script verifies exact source SHA-256 hashes, the 1,200 distinct model–task configurations, frozen reference sample size (1,600 per intervention), threshold (0.20), and the previously reported nine point-estimate and five family-wise simultaneous-bound gaps. If hash verification fails, use the archived final-comparative versions of the inputs. Do not substitute data from another run.

The vertical threshold is A+ = 0.10 and the horizontal threshold is Q = 0.20. Point-estimate gaps satisfy A+ < 0.10 and Q > 0.20. Simultaneous-bound gaps use four Clopper–Pearson one-sided tails at 0.05/(4 × 1,200) per tail. These are gaps involving the coupling-robust upper bound Q, not observations of coupling-specific positive dependence D+.

A tested version of the rendered figure is included in the preview directory.
