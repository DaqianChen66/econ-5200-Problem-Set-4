"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust


def adjust_effect(df: pd.DataFrame, outcome: str,
                  treatment: str, covariates: list[str]) -> dict:
    """Estimate the treatment effect using covariate adjustment."""
    rhs = " + ".join([treatment] + list(covariates))
    fit = smf.ols(f"{outcome} ~ {rhs}", data=df).fit()

    return {
        "estimate": float(fit.params[treatment]),
        "se": float(fit.bse[treatment]),
        "n": int(fit.nobs)
    }


def iv_effect(df: pd.DataFrame, outcome: str,
              treatment: str, instrument: str,
              covariates: list[str]) -> dict:
    """Estimate the complier effect using 2SLS."""
    rhs = " + ".join(["1"] + list(covariates))

    fit = IV2SLS.from_formula(
        f"{outcome} ~ {rhs} + [{treatment} ~ {instrument}]",
        data=df
    ).fit(cov_type="robust")

    return {
        "estimate": float(fit.params[treatment]),
        "se": float(fit.std_errors[treatment]),
        "n": int(fit.nobs)
    }


def rd_effect(df: pd.DataFrame, outcome: str,
              treatment: str, running: str,
              cutoff: float, h: float | None = None,
              covariates: list[str] | None = None,
              cluster: str | None = None,
              b: float | None = None) -> dict:
    """Estimate the local complier effect for eligibility below the cutoff."""
    fit = rdrobust(
        y=df[outcome],
        x=cutoff - df[running],
        fuzzy=df[treatment],
        c=0, p=1, h=h, b=b,
        covs=df[covariates] if covariates else None,
        cluster=df[cluster].to_numpy() if cluster else None
    )

    return {
        "estimate": float(fit.coef.loc["Conventional", "Coeff"]),
        "se": float(fit.se.loc["Robust", "Std. Err."]),
        "n": int(sum(fit.N_h))
    }


def recovers(result: dict, truth: float, k: float = 4) -> bool:
    """Check whether an estimate is within k standard errors of its target."""
    return abs(result["estimate"] - truth) <= k * result["se"]


if __name__ == "__main__":

    adj_hits, iv_hits, rd_hits = [], [], []

    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 10000

        # Adjustment: all confounders are observed
        x = rng.normal(0, 1, n)
        d = (x + rng.normal(0, 1, n) > 0).astype(int)
        y = 2 + x + 1.5*d + rng.normal(0, 1, n)

        w = pd.DataFrame({"x": x, "d": d, "y": y})
        result = adjust_effect(w, "y", "d", ["x"])
        adj_hits.append(recovers(result, 1.5))

        # IV: randomly assigned instrument with no direct effect
        u = rng.normal(0, 1, n)
        z = (rng.random(n) < 0.5).astype(int)
        pull = -0.2 + u + rng.normal(0, 1, n)
        d = (pull + 1.2*z > 0).astype(int)

        effect = 1.5 + 0.3*u
        y = 2 + u + effect*d + rng.normal(0, 1, n)

        compliers = (pull <= 0) & (pull + 1.2 > 0)
        late = effect[compliers].mean()

        w = pd.DataFrame({"z": z, "d": d, "y": y})
        result = iv_effect(w, "y", "d", "z", [])
        iv_hits.append(recovers(result, late))

        # Fuzzy RD: continuous potential outcomes at the cutoff
        x = rng.uniform(-1, 1, n)
        u = rng.normal(0, 1, n)
        eligible = (x < 0).astype(int)
        pull = -0.2 + u + rng.normal(0, 1, n)
        d = (pull + 1.2*eligible > 0).astype(int)

        effect = 1.5 + 0.3*u + 0.2*x
        y = 2 + x + u + effect*d + rng.normal(0, 1, n)

        compliers = (pull <= 0) & (pull + 1.2 > 0)
        cutoff_truth = (1.5 + 0.3*u[compliers]).mean()

        w = pd.DataFrame({"x": x, "d": d, "y": y})
        result = rd_effect(w, "y", "d", "x", 0)
        rd_hits.append(recovers(result, cutoff_truth))

    assert all(adj_hits), "Adjustment failed"
    assert all(iv_hits), "IV failed"
    assert all(rd_hits), "RD failed"

    print(f"Adjustment recovers ATE: {sum(adj_hits)}/5")
    print(f"IV recovers LATE: {sum(iv_hits)}/5")
    print(f"RD recovers cutoff LATE: {sum(rd_hits)}/5")
    print("All estimator checks passed.")
