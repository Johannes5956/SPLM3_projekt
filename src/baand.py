"""Båndkombinationer fra 01configs/baandkombinationer.csv.

Bruges både af s05 (vinduestest) og senere af dataset-klassen, så en ny linje i
CSV'en automatisk bliver en ny feature overalt.
"""
import numpy as np
import pandas as pd

from src import paths

BAAND = ["R", "G", "B", "NIR"]          # rækkefølgen i ortofotoet og i s05's filer


def load():
    """DataFrame med navn, formel, skala, beskrivelse.

    skala: værdien divideres med dette tal, når den bruges som input til en model
    (fx 255 for rå bånd, så de ligger mellem 0 og 1).
    """
    k = pd.read_csv(paths.BAAND_KOMB, encoding="utf-8")
    if "skala" not in k.columns:
        k["skala"] = 1.0
    if k["navn"].duplicated().any():
        raise ValueError(f"Samme navn to gange i {paths.BAAND_KOMB.name}")
    return k


def beregn(rgbn, kombinationer=None):
    """rgbn: [N, 4] (R, G, B, NIR) -> DataFrame [N, antal kombinationer].

    Formlerne må kun bruge R, G, B, NIR, tal, + - * / ( ) og np.<funktion>.
    Division med 0 giver 0.
    """
    k = load() if kombinationer is None else kombinationer
    x = np.asarray(rgbn, dtype=np.float32)
    env = {"__builtins__": {}, "np": np, **{b: x[:, i] for i, b in enumerate(BAAND)}}
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for r in k.itertuples():
            v = eval(r.formel, env)                       # noqa: S307 (egen config-fil)
            v = np.broadcast_to(np.asarray(v, dtype=np.float32), (len(x),))
            out[r.navn] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(out)
