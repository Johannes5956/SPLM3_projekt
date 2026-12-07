"""Træner PointNeXt (model 1): vedmasse (m³/ha) pr. litra fra LiDAR-punktskyer.

Kør fra projektmappen:
    python src/trainers/train_pointnext.py                     # 01configs/modeller/pointnext_s.yaml
    python src/trainers/train_pointnext.py --config 01configs/modeller/andet.yaml
    python src/trainers/train_pointnext.py --hurtig            # 2 epoker på få litra + tidsestimat for fuld kørsel
    python src/trainers/train_pointnext.py --epoker 2          # 2 epoker på alle data: måler den reelle tid

Lange kørsler i bidder (samme script):
    python src/trainers/train_pointnext.py --timer 8                             # pause efter ca. 8 timer
    python src/trainers/train_pointnext.py --fortsaet <kørselsmappe> --timer 8   # fortsæt, hvor den slap
Efter hver epoke gemmes genoptag.pt (model, optimizer, schedule, log, tilfældighed). --fortsaet
bruger kørslens egen config.yaml, så ændringer i 01configs ikke blander sig midt i en kørsel.

Ctrl+C stopper træningen pænt: modellen gemmes, og val og test evalueres med bedste.pt.
Kørslen kan også fortsættes bagefter med --fortsaet (fra sidste hele epoke).
En gemt kørsel kan evalueres igen med src/trainers/evaluer_pointnext.py.

Opsætning (alt står i configen):
    data      samme punkttæthed i alle litra; augmentering fra augment_plan.csv (kun train)
    model     OpenPoints' PointNeXt (BaseCls) med 1 output
    target    standardiseret med middel og spredning fra train; loss = smoothl1 (Huber)
    træning   AdamW + cosine; val hver <val_hver>. epoke; bedste model = laveste val-RMSE

Skriver til 03outputs/results/<navn>/<dato_tid>/:
    config.yaml          kopi af den brugte config
    log.csv              én række pr. epoke
    bedste.pt            model fra epoken med lavest val-RMSE
    seneste.pt           model efter sidste epoke
    genoptag.pt          alt til at fortsætte kørslen (opdateres efter hver epoke)
    forudsigelser.csv    val og test med bedste model: id, kommune, split, sand, forudsagt
    metrikker.csv        R², RMSE, rRMSE, MAPE, bias pr. split og kommune
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Sampler  # noqa: E402

from src import paths  # noqa: E402
from src.datasets.punktsky_dataset import PunktskyDataset  # noqa: E402
from src.models.pointnext import PointNextRegressor, input_fra_punkter, load_cfg  # noqa: E402

LOSSES = {"smoothl1": F.smooth_l1_loss, "l2": F.mse_loss, "l1": F.l1_loss}
VAL_SEED = 12345          # fast seed til modellens tilfældige nedsampling under val/test


def saml(batch):
    """Litraene har forskelligt antal punkter, så en batch er bare en liste."""
    return batch


class EpokeSampler(Sampler):
    """Giver (indeks, epoke) til datasættet.

    Så kan DataLoader-arbejderne leve hele træningen (persistent_workers) og stadig
    bruge den rigtige augmentationsvariant. Rækkefølgen er fast pr. epoke (seed + epoke).
    """

    def __init__(self, indeks, shuffle, seed):
        self.indeks, self.shuffle, self.seed, self.epoke = list(indeks), shuffle, int(seed), 0

    def set_epoke(self, epoke):
        self.epoke = epoke

    def __len__(self):
        return len(self.indeks)

    def __iter__(self):
        ix = self.indeks
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoke)
            ix = [ix[j] for j in torch.randperm(len(ix), generator=g).tolist()]
        return iter([(i, self.epoke) for i in ix])


def seed_alt(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def til_model(batch, dev, z_skala):
    par = [input_fra_punkter(b["punkter"].to(dev, non_blocking=True), z_skala) for b in batch]
    return [p for p, _ in par], [x for _, x in par]


def metrikker(sand, pred):
    sand, pred = np.asarray(sand, float), np.asarray(pred, float)
    fejl = pred - sand
    gns = sand.mean()
    rmse = float(np.sqrt(np.mean(fejl ** 2)))
    ikke0 = sand > 0                                   # MAPE er udefineret, hvor sand = 0
    return {
        "n": len(sand),
        "r2": float(1 - np.sum(fejl ** 2) / np.sum((sand - gns) ** 2)) if len(sand) > 1 else np.nan,
        "rmse": rmse,
        "rrmse_pct": 100 * rmse / gns,
        "mape_pct": float(100 * np.mean(np.abs(fejl[ikke0]) / sand[ikke0])),
        "bias": float(fejl.mean()),
        "bias_pct": float(100 * fejl.mean() / gns),
    }


@torch.no_grad()
def forudsig(model, loader, dev, z_skala, mid, spr, amp=False):
    model.eval()
    torch.manual_seed(VAL_SEED)                        # samme nedsampling i modellen hver gang
    rows = []
    for batch in loader:
        pos, x = til_model(batch, dev, z_skala)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = model(pos, x)
        pred = (pred.float() * spr + mid).cpu().numpy()
        for b, p in zip(batch, pred):
            rows.append({"bevoksning_id": b["id"], "sand": float(b["target"][0]), "forudsagt": float(p)})
    return pd.DataFrame(rows)


def evaluer(model, ck_fil, ud, val_dl, test_dl, val_ds, test_ds, dev, z_skala, amp):
    """Forudsiger val og test med modellen i ck_fil og skriver forudsigelser.csv + metrikker.csv i ud."""
    ck = torch.load(ck_fil, map_location=dev)
    model.load_state_dict(ck["model"], strict=False)   # strict=False: også BN-modeller med normalisering pr. litra
    mid, spr = ck["mid"], ck["spr"]
    info = pd.concat([val_ds.rows, test_ds.rows])[["bevoksning_id", "kommune", "split"]]
    fu = pd.concat([forudsig(model, val_dl, dev, z_skala, mid, spr, amp),
                    forudsig(model, test_dl, dev, z_skala, mid, spr, amp)])
    fu = info.merge(fu, on="bevoksning_id", how="inner")
    fu.to_csv(ud / "forudsigelser.csv", index=False)
    rows = []
    for split, g in fu.groupby("split"):
        rows.append({"split": split, "kommune": "alle", **metrikker(g.sand, g.forudsagt)})
        for k, gk in g.groupby("kommune"):
            rows.append({"split": split, "kommune": k, **metrikker(gk.sand, gk.forudsagt)})
    met = pd.DataFrame(rows)
    met.to_csv(ud / "metrikker.csv", index=False)
    print(f"\nModel: {Path(ck_fil).name} (epoke {ck['epoke']})")
    print(met.round(3).to_string(index=False))
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(paths.MODELLER / "pointnext_s.yaml"))
    ap.add_argument("--hurtig", action="store_true",
                    help="2 epoker på 48 tilfældige litra: tjek opsætningen og estimér tiden for en fuld kørsel")
    ap.add_argument("--epoker", type=int,
                    help="kør dette antal epoker på alle data i stedet for configens (fx 2 for at måle tiden)")
    ap.add_argument("--timer", type=float,
                    help="hold pause efter den epoke, hvor der er gået så mange timer (kan fortsættes)")
    ap.add_argument("--fortsaet", help="kørselsmappe med genoptag.pt: fortsæt den kørsel")
    args = ap.parse_args()
    start_tid = time.time()
    ck_gen = None
    if args.fortsaet:
        mappe = Path(args.fortsaet)
        if not (mappe / "genoptag.pt").exists():
            raise SystemExit(f"Findes ikke: {mappe / 'genoptag.pt'}")
        args.config = str(mappe / "config.yaml")            # kørslens egen config
        ck_gen = torch.load(mappe / "genoptag.pt", map_location="cpu", weights_only=False)
        args.hurtig, args.epoker = ck_gen["hurtig"], ck_gen["epoker_arg"]

    if not torch.cuda.is_available():
        raise SystemExit("Kræver en GPU med CUDA (OpenPoints opretter tensorer direkte på GPU'en).")
    dev = torch.device("cuda")

    cfg = load_cfg(args.config)
    d, t = cfg.data, cfg.traening
    if len(d.targets) != 1 or cfg.model.cls_args.num_classes != 1:
        raise ValueError("Opsætningen er til ét target (num_classes: 1).")
    seed_alt(t.seed)
    epoker = 2 if args.hurtig else (args.epoker or int(t.epoker))
    val_hver = 1 if args.hurtig else int(t.get("val_hver", 1))
    amp = bool(t.get("amp", False))

    # ---- data
    kw = dict(features=d.features, targets=d.targets, taethed_pr_m2=d.taethed_pr_m2, min_punkter=d.min_punkter,
              maks_hoejde_afvig_m=d.get("maks_hoejde_afvig_m"), hoejde_maal=d.get("hoejde_maal", "tophoejde"),
              intensitet_skala=d.get("intensitet_skala", 65535.0))
    train_ds, val_ds, test_ds = (PunktskyDataset(s, **kw) for s in ("train", "val", "test"))
    mid = float(train_ds.rows[d.targets[0]].mean())
    spr = float(train_ds.rows[d.targets[0]].std())
    tr, va, te = (range(len(x)) for x in (train_ds, val_ds, test_ds))
    if args.hurtig:                                    # tilfældigt udsnit, så tidsestimatet er repræsentativt
        g = np.random.default_rng(0)
        tr, va, te = (sorted(g.choice(len(x), min(k, len(x)), replace=False))
                      for x, k in ((train_ds, 48), (val_ds, 16), (test_ds, 16)))

    workers = int(t.workers)
    lad = dict(collate_fn=saml, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    train_s = EpokeSampler(tr, shuffle=True, seed=t.seed)
    train_dl = DataLoader(train_ds, batch_size=int(t.batch), sampler=train_s, drop_last=True, **lad)
    val_dl = DataLoader(val_ds, batch_size=int(t.batch), sampler=EpokeSampler(va, False, 0), **lad)
    test_dl = DataLoader(test_ds, batch_size=int(t.batch), sampler=EpokeSampler(te, False, 0), **lad)

    # ---- model
    model = PointNextRegressor(cfg.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t.lr), weight_decay=float(t.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoker, eta_min=float(t.min_lr))
    loss_fn = LOSSES[t.loss]

    # ---- output
    if ck_gen is not None:
        ud = Path(args.fortsaet)
    else:
        navn = datetime.now().strftime("%Y%m%d_%H%M") + ("_hurtig" if args.hurtig else
                                                         f"_{epoker}ep" if args.epoker else "")
        ud = paths.RESULTS / cfg.navn / navn
        ud.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, ud / "config.yaml")
    print(f"{cfg.navn}: {sum(p.numel() for p in model.parameters()):,} parametre, "
          f"ops={model.backend}, amp={amp}, train/val/test = {len(tr)}/{len(va)}/{len(te)} litra, "
          f"target {d.targets[0]}: middel {mid:.1f}, spredning {spr:.1f}")
    print(f"Output: {ud}")

    def gem(fil, epoke):
        torch.save({"model": model.state_dict(), "epoke": epoke, "mid": mid, "spr": spr,
                    "config": str(args.config)}, ud / fil)

    def gem_genoptag(epoke):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoke": epoke, "epoker": epoker, "bedste": bedste, "log": log, "mid": mid, "spr": spr,
                    "hurtig": args.hurtig, "epoker_arg": args.epoker,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                            "numpy": np.random.get_state(), "random": random.getstate()}},
                   ud / "genoptag.tmp")
        (ud / "genoptag.tmp").replace(ud / "genoptag.pt")       # aldrig en halvt skrevet fil

    log, bedste, stoppet, pause, e, start_e = [], np.inf, False, False, -1, 0
    if ck_gen is not None:
        model.load_state_dict(ck_gen["model"])
        opt.load_state_dict(ck_gen["opt"])
        sched.load_state_dict(ck_gen["sched"])
        log, bedste, start_e, e = ck_gen["log"], ck_gen["bedste"], ck_gen["epoke"] + 1, ck_gen["epoke"]
        torch.set_rng_state(ck_gen["rng"]["torch"])
        torch.cuda.set_rng_state_all(ck_gen["rng"]["cuda"])
        np.random.set_state(ck_gen["rng"]["numpy"])
        random.setstate(ck_gen["rng"]["random"])
        print(f"Fortsætter efter epoke {ck_gen['epoke']} af {epoker} (bedste val-RMSE indtil nu: {bedste:.1f})")
    try:
        for e in range(start_e, epoker):
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            train_s.set_epoke(e)
            model.train()
            tab, n, t_data = 0.0, 0, 0.0
            tv = time.time()
            for batch in train_dl:
                t_data += time.time() - tv                 # tid brugt på at vente på data
                pos, x = til_model(batch, dev, d.z_skala_m)
                y = torch.stack([b["target"][0] for b in batch]).to(dev)
                m = torch.stack([b["maske"][0] for b in batch]).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    pred = model(pos, x)
                loss = (loss_fn(pred.float(), (y - mid) / spr, reduction="none") * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.grad_clip))
                opt.step()
                tab += loss.item() * len(batch)
                n += len(batch)
                tv = time.time()
            t_train = time.time() - t0

            lr = opt.param_groups[0]["lr"]
            sched.step()
            mv, ny_bedste, t_val = {"rmse": np.nan, "r2": np.nan, "bias": np.nan}, False, 0.0
            if (e + 1) % val_hver == 0 or e == epoker - 1:
                tv = time.time()
                v = forudsig(model, val_dl, dev, d.z_skala_m, mid, spr, amp)
                t_val = time.time() - tv
                mv = metrikker(v.sand, v.forudsagt)
                ny_bedste = mv["rmse"] < bedste
                if ny_bedste:
                    bedste = mv["rmse"]
                    gem("bedste.pt", e)
            gb = torch.cuda.max_memory_allocated() / 1e9
            log.append({"epoke": e, "variant": e % 8, "lr": lr, "train_loss": tab / max(n, 1),
                        "val_rmse": mv["rmse"], "val_r2": mv["r2"], "val_bias": mv["bias"],
                        "sek_train": t_train, "sek_data": t_data, "sek_val": t_val, "gpu_gb": gb})
            pd.DataFrame(log).to_csv(ud / "log.csv", index=False)
            val_txt = f"val RMSE {mv['rmse']:6.1f}  R² {mv['r2']:5.3f}  bias {mv['bias']:+6.1f}" if t_val else "val -"
            print(f"epoke {e:3d}  loss {tab / max(n, 1):.4f}  {val_txt}  train {t_train:4.0f} s "
                  f"(heraf data {t_data:3.0f} s)  val {t_val:3.0f} s  GPU {gb:4.1f} GB" + ("  *" if ny_bedste else ""))
            gem_genoptag(e)
            if args.timer and e < epoker - 1 and time.time() - start_tid >= args.timer * 3600:
                pause = True
                break
    except KeyboardInterrupt:
        stoppet = True
        print(f"\nStoppet med Ctrl+C under epoke {e}. Gemmer og evaluerer ...")
    gem("seneste.pt", e)
    if pause:
        print(f"\nPause efter epoke {e} af {epoker} ({(time.time() - start_tid) / 3600:.1f} timer). Fortsæt med:")
        print(f"    python src/trainers/train_pointnext.py --fortsaet {ud} --timer {args.timer:g}")
        return

    if args.hurtig and not stoppet:                    # estimat ud fra antal punkter (tiden følger punkterne)
        pkt = lambda ds, ix: sum(ds.antal(ds.rows.iloc[i]) for i in ix)  # noqa: E731
        pr_tr = t_train / max(pkt(train_ds, tr), 1)
        pr_va = t_val / max(pkt(val_ds, va), 1)
        ep, vh = int(t.epoker), int(t.get("val_hver", 1))
        alle_tr, alle_va = pkt(train_ds, range(len(train_ds))), pkt(val_ds, range(len(val_ds)))
        timer = ep * (pr_tr * alle_tr + pr_va * alle_va / vh) / 3600
        print(f"\nEstimat for fuld kørsel ({ep} epoker, val hver {vh}.): ca. {timer:.1f} timer "
              f"(ca. {pr_tr * alle_tr / 60:.1f} min træning pr. epoke, {pr_va * alle_va / 60:.1f} min pr. val)")

    if args.epoker and not stoppet:                    # målt tid på alle data, sidste epoke
        ep, vh = int(t.epoker), int(t.get("val_hver", 1))
        timer = (ep * t_train + ep / vh * t_val) / 3600
        print(f"\nMålt: {t_train / 60:.1f} min træning pr. epoke, {t_val / 60:.1f} min pr. val. "
              f"Fuld kørsel ({ep} epoker, val hver {vh}.): ca. {timer:.1f} timer")

    # ---- evaluering. Efter Ctrl+C er DataLoader-arbejderne stoppet, så der læses uden arbejdere.
    if stoppet:
        lad0 = dict(collate_fn=saml, num_workers=0)
        val_dl = DataLoader(val_ds, batch_size=int(t.batch), sampler=EpokeSampler(va, False, 0), **lad0)
        test_dl = DataLoader(test_ds, batch_size=int(t.batch), sampler=EpokeSampler(te, False, 0), **lad0)
    ck_fil = ud / "bedste.pt" if (ud / "bedste.pt").exists() else ud / "seneste.pt"
    evaluer(model, ck_fil, ud, val_dl, test_dl, val_ds, test_ds, dev, d.z_skala_m, amp)


if __name__ == "__main__":
    main()
