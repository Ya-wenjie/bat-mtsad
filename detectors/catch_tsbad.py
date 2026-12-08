"""E2 adapter: run the vendored CATCH (AAAI 2024, official code) on one TSB-AD file and save the
reconstruction scores for the benchmark-adequacy test.

The official implementation under
experiments/P126C0B_STRONG_BASELINE_CANONICAL_PROTOCOL_REPLAY/vendor/CATCH-master is used unmodified;
this file only replaces the data plumbing (the original runner is wired to the UAV flight split).

Protocol mirrors the project's canonical deep-baseline replay: train on the training prefix only,
normalise with training mean/std, windows of 64 with stride 16, 3 epochs, score = per-point mean
reconstruction error plus the model's frequency term, accumulated over overlapping windows.

Usage (GPU venv):
  .venv-gpu\\Scripts\\python.exe experiments\\e2_sota\\catch_tsbad.py --file <TSB-AD csv> --epochs 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# NOTE: import torch BEFORE numpy/pandas. In this GPU venv, importing numpy first makes the
# torch DLL load fail with WinError 1114 (c10.dll) - verified by A/B test.
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
STAGE = ROOT / "experiments" / "P126C0B_STRONG_BASELINE_CANONICAL_PROTOCOL_REPLAY"
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
OUT = ROOT / "results" / "p10_e2"
sys.path.insert(0, str(STAGE / "vendor" / "CATCH-master"))

WIN = 64
STRIDE = 16
BATCH = 32


def build_model(d: int, device: str, individual: int = 0):
    from ts_benchmark.baselines.catch.CATCH import TransformerConfig
    from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
    from ts_benchmark.baselines.catch.utils.fre_rec_loss import frequency_loss, frequency_criterion

    # individual=1 is the same backbone WITHOUT cross-variable mixing: the peripheral-channel ablation
    # that a referee would ask for as a same-backbone marginal reference.
    cfg = TransformerConfig(seq_len=WIN, c_in=d, enc_in=d, dec_in=d, c_out=d,
                            task_name="anomaly_detection", individual=individual)
    net = CATCHModel(cfg).to(device)
    # official wrapper: auxi loss for training, frequency criterion for scoring
    return net, cfg, frequency_loss(cfg), frequency_criterion(cfg)


def windows_of(x: np.ndarray, stride: int = STRIDE):
    starts = np.arange(0, max(0, len(x) - WIN + 1), stride, dtype=np.int32)
    if not len(starts):
        return np.empty((0, WIN, x.shape[1]), np.float32), starts
    return np.stack([x[s:s + WIN] for s in starts]).astype(np.float32), starts


def score_series(net, x, freq_fn, lam, device, batch=64):
    w, starts = windows_of(x)
    total = np.zeros(len(x), np.float64)
    count = np.zeros(len(x), np.int32)
    with torch.no_grad():
        for i in range(0, len(w), batch):
            xb = torch.from_numpy(w[i:i + batch]).to(device)
            pred = net(xb)[0]
            err = (((xb - pred) ** 2).mean(dim=-1) + lam * freq_fn(xb, pred).mean(dim=-1)).cpu().numpy()
            for j, st in enumerate(starts[i:i + len(err)]):
                total[st:st + WIN] += err[j]
                count[st:st + WIN] += 1
    out = np.full(len(x), np.nan)
    good = count > 0
    out[good] = total[good] / count[good]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-train", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--individual", type=int, default=0, help="1 = per-channel backbone (no cross-variable mixing)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    path = DATA / args.file if not Path(args.file).is_absolute() else Path(args.file)
    df = pd.read_csv(path)
    y = df.pop("Label").to_numpy().astype(int)
    X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
    train_end = int(path.stem.split("_tr_")[1].split("_")[0])
    mu, sd = X[:train_end].mean(0), X[:train_end].std(0) + 1e-9
    Xn = ((X - mu) / sd).astype(np.float32)

    tr = Xn[:train_end][: args.max_train]
    w, _ = windows_of(tr)
    ds = TensorDataset(torch.from_numpy(w))
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=False)

    net, cfg, auxi_fn, freq_fn = build_model(X.shape[1], device, args.individual)
    lam = cfg.score_lambda
    # official wrapper: separate optimiser for the mask generator, stepped every tenth of an epoch
    main_params = [p for n, p in net.named_parameters() if "mask_generator" not in n]
    opt = torch.optim.Adam(main_params, lr=cfg.lr)
    opt_m = torch.optim.Adam(net.mask_generator.parameters(), lr=cfg.Mlr)
    maskstep = min(max(1, len(dl) // 10), 100)
    t0 = time.time()
    history = []
    for ep in range(args.epochs):
        net.train()
        tot, n = 0.0, 0
        for i, (xb,) in enumerate(dl):
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            pred, comp, dc = net(xb)
            loss = (((pred - xb) ** 2).mean()
                    + cfg.dc_lambda * dc
                    + cfg.auxi_lambda * auxi_fn(comp, net.revin_layer(xb, "transform")))
            loss.backward()
            opt.step()
            if (i + 1) % maskstep == 0:
                opt_m.step()
                opt_m.zero_grad(set_to_none=True)
            tot += float(loss.item()) * len(xb)
            n += len(xb)
        history.append(tot / max(1, n))
        print(f"epoch {ep+1}/{args.epochs} loss={history[-1]:.5f} elapsed={time.time()-t0:.0f}s", flush=True)

    net.eval()
    s = score_series(net, Xn, freq_fn, lam, device)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = path.stem[:28] + ("_indiv" if args.individual else "") + (f"_s{args.seed}" if args.seed else "")
    np.save(OUT / f"{tag}_scores.npy", s)
    np.save(OUT / f"{tag}_labels.npy", y)
    meta = {"file": path.name, "model": "CATCH(AAAI 2024, official vendor)", "device": device,
            "train_end": train_end, "n": len(X), "dim": X.shape[1], "window": WIN, "stride": STRIDE,
            "epochs": args.epochs, "lr": args.lr, "loss_history": history,
            "elapsed_seconds": time.time() - t0, "seed": args.seed,
            "vendor": "experiments/P126C0B_.../vendor/CATCH-master (unmodified)",
            "OpenOnlineTSAD_commit": "4c8714d1871c88bca12fd377a065416ee9823730"}
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved scores for {tag}: n={len(X)} d={X.shape[1]} elapsed={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
