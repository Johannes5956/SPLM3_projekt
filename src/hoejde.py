"""LiDAR-højde for én litra, regnet på flere måder. Bruges af s09 og k01, så de regner ens.

Kun punkter over KRONE_HOEJDE m tæller (jord og lav vegetation udelades).
    p90, p95, p99   percentiler af alle litraens punkthøjder
    tophoejde       højeste punkt i hver CELLE x CELLE m-celle, gennemsnit over cellerne
"""
import numpy as np
import pandas as pd

KRONE_HOEJDE = 2.0          # m
CELLE = 10.0                # m, til tophøjde
MIN_PUNKTER = 10            # færre punkter over KRONE_HOEJDE -> ingen højde
MAAL = ["p90", "p95", "p99", "tophoejde"]


def lidar_hoejder(xyz):
    """xyz: [N, 3], z = højde over terræn. Returnerer {mål: højde i m} (NaN ved for få punkter)."""
    v = xyz[xyz[:, 2] >= KRONE_HOEJDE]
    if len(v) < MIN_PUNKTER:
        return {m: np.nan for m in MAAL}
    cx = np.floor(v[:, 0] / CELLE).astype(np.int64)
    cy = np.floor(v[:, 1] / CELLE).astype(np.int64)
    celle = pd.Series(v[:, 2]).groupby([cx, cy]).max()
    p90, p95, p99 = np.percentile(v[:, 2], [90, 95, 99])
    return {"p90": float(p90), "p95": float(p95), "p99": float(p99), "tophoejde": float(celle.mean())}
