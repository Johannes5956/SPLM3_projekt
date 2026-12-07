"""Evaluerer en gemt PointNeXt-kørsel: forudsigelser og metrikker for val og test.

Kør fra projektmappen:
    python src/trainers/evaluer_pointnext.py 03outputs/results/pointnext_s/<kørsel>
    python src/trainers/evaluer_pointnext.py <kørsel> --model seneste
    python src/trainers/evaluer_pointnext.py <kørsel> --bn-pr-litra     # kørsler med BatchNorm i encoderen

--bn-pr-litra: modeller trænet med BatchNorm i encoderen (før norm: ln) så under træning
hver litra normaliseret med sine egne tal. Med flaget bruges samme normalisering ved
evaluering, i stedet for BatchNorms gennemsnit, så evalueringen svarer til træningen.

Bruger kørslens egen config.yaml. Skriver til <kørsel>/eval_<model>[_bn_pr_litra]/:
    forudsigelser.csv    id, kommune, split, sand, forudsagt
    metrikker.csv        R², RMSE, rRMSE, MAPE, bias pr. split og kommune
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.datasets.punktsky_dataset import PunktskyDataset  # noqa: E402
from src.models.pointnext import PointNextRegressor, load_cfg  # noqa: E402
from src.trainers.train_pointnext import EpokeSampler, evaluer, saml  # noqa: E402


def bn_pr_litra(encoder):
    """BatchNorm i encoderen bruger hver litras egne tal, også i eval (som under træningen)."""
    for mod in encoder.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.track_running_stats = False
            mod.running_mean = mod.running_var = mod.num_batches_tracked = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("koersel", help="mappen med kørslen, fx 03outputs/results/pointnext_s/20261202_2357")
    ap.add_argument("--model", choices=["bedste", "seneste"], default="bedste")
    ap.add_argument("--bn-pr-litra", action="store_true", help="til kørsler med BatchNorm i encoderen")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Kræver en GPU med CUDA (OpenPoints opretter tensorer direkte på GPU'en).")
    dev = torch.device("cuda")

    mappe = Path(args.koersel)
    ck_fil = mappe / f"{args.model}.pt"
    if not ck_fil.exists():
        raise SystemExit(f"Findes ikke: {ck_fil}")
    cfg = load_cfg(mappe / "config.yaml")
    d, t = cfg.data, cfg.traening

    kw = dict(features=d.features, targets=d.targets, taethed_pr_m2=d.taethed_pr_m2, min_punkter=d.min_punkter,
              maks_hoejde_afvig_m=d.get("maks_hoejde_afvig_m"), hoejde_maal=d.get("hoejde_maal", "tophoejde"),
              intensitet_skala=d.get("intensitet_skala", 65535.0))
    val_ds, test_ds = PunktskyDataset("val", **kw), PunktskyDataset("test", **kw)
    lad = dict(collate_fn=saml, num_workers=int(t.workers), pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=int(t.batch), sampler=EpokeSampler(range(len(val_ds)), False, 0), **lad)
    test_dl = DataLoader(test_ds, batch_size=int(t.batch), sampler=EpokeSampler(range(len(test_ds)), False, 0), **lad)

    model = PointNextRegressor(cfg.model).to(dev)
    if args.bn_pr_litra:
        bn_pr_litra(model.net.encoder)

    ud = mappe / (f"eval_{args.model}" + ("_bn_pr_litra" if args.bn_pr_litra else ""))
    ud.mkdir(exist_ok=True)
    print(f"Evaluerer {ck_fil} -> {ud}")
    evaluer(model, ck_fil, ud, val_dl, test_dl, val_ds, test_ds, dev, d.z_skala_m, bool(t.get("amp", False)))


if __name__ == "__main__":
    main()
