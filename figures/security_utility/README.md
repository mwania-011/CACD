# Final E1 security–utility figure
Inputs: final comparative E1 summary, 1,200 model–task cases from 6,720,000 retained generations. The reference is coupling-robust Q, not observed coupling-specific D+. The reference class is fixed at the frozen threshold 0.20 (651 compatible, 538 high-risk, 11 indeterminate). Indeterminate cases are excluded from both plotted denominators, but their permission counts are retained in the CSVs.

Curve construction: permit if the archived method decision score is at most the swept threshold; use the same fixed reference class for every threshold. Plot all unique attainable score thresholds together with the common cutoff 0.20 and no-permission origin. Lines connect discrete attainable points as visual guides (not additional deterministic operating points). The common-threshold markers reproduce archived Table I; confidence intervals for those operating points are carried into operating_points.csv unchanged. Curves are descriptive sensitivity analysis, not a new certification mechanism or a prospectively validated threshold optimization. No pointwise or simultaneous confidence bands are claimed for the full curves. Scope: adapted HotpotQA and synthetic benchmark under shared policy gates.

Reproduce with Python 3, numpy, pandas and matplotlib:
    python plot.py --cases cases.csv --protocol protocol.json --table Table_I_E1_Comparative.csv --out figure

The input case CSV SHA-256 is 359841fb61f796666870c00c277ae9a406c7dcce17827654cf7da5a10ae88041.

V2 layout: removes the full-panel zoom rectangle and places the legend inside panel (a); all curve coordinates and operating points are unchanged.
