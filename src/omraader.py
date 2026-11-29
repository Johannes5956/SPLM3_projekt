"""Læser 01configs/omraader.yaml: hvilke områder, bevoksninger og LiDAR-fliser der er med."""
import yaml

from src import paths


def load():
    """Returnér dict med:
        med, udeluk            sæt af områdenavne
        bevoksninger_udeluk    sæt af bevoksning_id
        lidar_fliser_udeluk    sæt af (N, E)
    """
    cfg = yaml.safe_load(paths.OMRAADER.read_text(encoding="utf-8")) or {}
    omr = cfg.get("omraader") or {}
    med, udeluk = set(omr.get("med") or []), set(omr.get("udeluk") or [])
    if med & udeluk:
        raise ValueError(f"Står under både med og udeluk i omraader.yaml: {sorted(med & udeluk)}")

    fliser = set()
    for t in cfg.get("lidar_fliser_udeluk") or []:
        # YAML læser 6244_477 uden anførselstegn som tallet 6244477
        s = t if isinstance(t, str) else f"{t:07d}"
        n, e = s.split("_") if "_" in s else (s[:4], s[4:])
        fliser.add((int(n), int(e)))

    return {
        "med": med,
        "udeluk": udeluk,
        "bevoksninger_udeluk": set(cfg.get("bevoksninger_udeluk") or []),
        "lidar_fliser_udeluk": fliser,
    }
