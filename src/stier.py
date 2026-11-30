"""Stier til den enkelte litras filer i 02data/dataset/.

Alle scripts bruger disse funktioner, så navngivningen kun står ét sted:
    punktskyer/<kommune>/<plantage>/<litra>.npz
    punktskyer/<kommune>/<plantage>/<litra>_baand.npz
    orto/<kommune>/<plantage>/<litra>_B1_R.tif ... _B4_NIR.tif

En "række" er hvad som helst med attributterne kommune, plantage og litra
(fx en række fra labels.gpkg eller bevoksninger.gpkg).
"""
import re

from src import paths

BAAND_FILER = {1: "B1_R", 2: "B2_G", 3: "B3_B", 4: "B4_NIR"}
_FORBUDT = re.compile(r'[<>:"/\\|?*]')


def _del(s):
    """Gør et navn sikkert som mappe-/filnavn (Windows)."""
    return _FORBUDT.sub("_", str(s)).strip().rstrip(".")


def mappe(row, rod):
    return rod / _del(row.kommune) / _del(row.plantage)


def punktsky(row):
    return mappe(row, paths.PUNKTSKYER) / f"{_del(row.litra)}.npz"


def baand_pr_punkt(row):
    return mappe(row, paths.PUNKTSKYER) / f"{_del(row.litra)}_baand.npz"


def orto(row, baand):
    """baand = 1..4."""
    return mappe(row, paths.ORTO_LITRA) / f"{_del(row.litra)}_{BAAND_FILER[baand]}.tif"


def relativ(p):
    """Sti relativt til 02data/dataset, med / som skilletegn (til labels.gpkg)."""
    return p.relative_to(paths.DATASET).as_posix()
