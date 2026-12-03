# econ-5200-Problem-Set-4
# ECON 5200 — Problem Set 4

## Overview

This problem set evaluates the causal effect of a workforce programme on earnings using simulated data with known treatment effects.

## Methods

- Selection on observables and omitted-variable sensitivity analysis
- Instrumental variables (2SLS)
- Fuzzy regression discontinuity
- Residual and influence diagnostics
- Office-clustered inference
- AI-assisted specification curve analysis

## Main Results

| Method | Estimated Effect |
|---|---:|
| Naive comparison | -5.3832 |
| Adjusted OLS | 3.0619 |
| Instrumental variables | 4.3573 |
| Fuzzy RD (conventional) | 3.6722 |
| Fuzzy RD (bias-corrected) | 4.0792 |
| True causal effect | 1.5000 |

All effects are measured in thousands of dollars.

Fuzzy RD is the preferred identification strategy. Its office-clustered 95% confidence interval is [0.348, 7.811]. The specification curve contains 48 specifications and identifies bandwidth as the largest source of sensitivity.

## Files

- `Econ_5200_PS4.ipynb`: Complete analysis and board memo.
- `src/identification.py`: Reusable causal estimators and simulation tests.
- `ai-appendix.md`: Initial and revised P.R.I.M.E. prompts, AI responses and prompt refinement.
- `README.md`: Project overview and reproduction instructions.

## Reproducibility

Open the notebook in Google Colab, install the required dependencies and run all cells in order. The simulation uses random seed 42.

Required packages include NumPy, pandas, matplotlib, statsmodels, linearmodels, rdrobust and rddensity.
