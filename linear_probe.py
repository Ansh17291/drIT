"""linear_probe.py - frozen DeiT features + logistic regression on CIFAR-10/100.

Separate from the zero-shot pipeline in ``zsl.py``. Nothing here touches the
zero-shot result JSONs: this is a supervised transfer baseline that trains only
a linear classifier on top of frozen ImageNet-1k features.

What it does
------------
1. Run every CIFAR-10/100 train and test image through a frozen DeiT backbone
   once and cache the 384-d CLS features to ``results/features/``.
2. Standardise the features and fit a multinomial logistic regression on the
   official train split.
3. Evaluate on the official test split (top-1 / top-5, Wilson 95% CI).
4. Write per-dataset JSON plus comparison charts against the zero-shot numbers.

Commands
--------
    python linear_probe.py --datasets cifar10 cifar100
    python linear_probe.py --datasets cifar10 --max-train 5000 --max-test 2000
    python linear_probe.py --plot-only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10, CIFAR100

import timm
from timm.data import create_transform, resolve_data_config

try:
    from tqdm.auto import tqdm
except Exception:  # tqdm is optional
    tqdm = None

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("ZSL_RESULTS", str(ROOT / "results")))
MODEL_NAME = os.environ.get("ZSL_MODEL", "deit_small_patch16_224")
SEED = 42
NUM_CLASSES = 1000

CIFAR = {
    "cifar10": {
        "cls": CIFAR10,
        "root": ROOT / "cifar-10-python",
        "display": "CIFAR-10",
    },
    "cifar100": {
        "cls": CIFAR100,
        "root": ROOT / "cifar-100-python",
        "display": "CIFAR-100",
    },
}


# --------------------------------------------------------------------------- #
# Runtime
# --------------------------------------------------------------------------- #
def configure_runtime(batch_arg, threads_arg, workers_arg):
    if torch.cuda.is_available():
        device = "cuda"
        name = torch.cuda.get_device_name(0)
    else:
        device = "cpu"
        name = "CPU"
        threads = threads_arg or int(os.environ.get("ZSL_THREADS", "0") or 0) or (os.cpu_count() or 4)
        torch.set_num_threads(max(1, threads))
    if batch_arg:
        batch = batch_arg
    else:
        batch = 128 if device == "cuda" else 64
    workers = workers_arg if workers_arg is not None else 0
    return device, name, batch, max(0, workers)


def build_backbone(device):
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    transform = create_transform(**cfg, is_training=False)
    return model, transform, cfg


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def make_loader(dataset, batch, workers):
    kwargs = dict(
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        drop_last=False,
    )
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


@torch.inference_mode()
def extract_features(model, loader, device, desc):
    feats, labels = [], []
    seen = 0
    iterator = loader
    bar = None
    if tqdm:
        bar = tqdm(
            loader, desc=desc, unit="batch", leave=True,
            dynamic_ncols=True, mininterval=0.3,
        )
        iterator = bar
    start = time.perf_counter()
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        out = model(images)
        out = out[0] if isinstance(out, (tuple, list)) else out
        if out.ndim != 2:
            raise RuntimeError(f"unexpected feature shape {tuple(out.shape)}")
        feats.append(out.detach().float().cpu())
        labels.append(targets)
        seen += targets.numel()
        if bar is not None:
            elapsed = time.perf_counter() - start
            bar.set_postfix_str(f"{seen:,} imgs | {seen / elapsed:5.1f} img/s")
    if bar is not None:
        bar.close()
    X = torch.cat(feats).numpy()
    y = torch.cat(labels).numpy()
    print(f"[{desc}] {len(y):,} images -> features {tuple(X.shape)} "
          f"in {time.perf_counter() - start:.1f}s")
    return X, y


def subset(dataset, n, seed):
    if not n or n >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=n, replace=False)
    return Subset(dataset, np.sort(idx).tolist())


def feature_cache_path(dataset, cache_dir):
    safe = MODEL_NAME.replace("/", "_").replace(".", "_")
    return cache_dir / f"{dataset}_{safe}.npz"


def get_features(model, name, transform, device, batch, workers, cache_dir,
                 max_train, max_test, force, seed):
    cache = feature_cache_path(name, cache_dir)
    if cache.is_file() and not force:
        print(f"[{name}] loading cached features: {cache}")
        blob = np.load(cache)
        return blob["X_train"], blob["y_train"], blob["X_test"], blob["y_test"]

    spec = CIFAR[name]
    train_full = spec["cls"](root=spec["root"], train=True, download=True,
                             transform=transform)
    test_full = spec["cls"](root=spec["root"], train=False, download=True,
                            transform=transform)
    train_ds = subset(train_full, max_train, seed)
    test_ds = subset(test_full, max_test, seed)

    X_train, y_train = extract_features(
        model, make_loader(train_ds, batch, workers), device, f"{name}/train")
    X_test, y_test = extract_features(
        model, make_loader(test_ds, batch, workers), device, f"{name}/test")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test)
    print(f"[{name}] cached features -> {cache}")
    return X_train, y_train, X_test, y_test


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
def wilson_ci(correct, total, z=1.96):
    if total <= 0:
        return [0.0, 0.0]
    p = correct / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def fit_and_eval(X_train, y_train, X_test, y_test, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    clf = LogisticRegression(
        C=C,
        max_iter=2000,
        tol=1e-4,
        n_jobs=-1,
    )
    print(f"[fit] LogisticRegression on {len(y_train):,} x {Xtr.shape[1]} "
          f"({len(np.unique(y_train))} classes), C={C} ...")
    start = time.perf_counter()
    clf.fit(Xtr, y_train)
    fit_s = time.perf_counter() - start
    print(f"[fit] done in {fit_s:.1f}s")

    start = time.perf_counter()
    proba = clf.predict_proba(Xte)
    pred = proba.argmax(1)
    top5 = np.argsort(-proba, axis=1)[:, :5]
    infer_s = time.perf_counter() - start

    correct = int((pred == y_test).sum())
    top5_correct = int((top5 == y_test[:, None]).any(1).sum())
    total = int(len(y_test))
    return {
        "top1_accuracy": correct / total if total else 0.0,
        "top5_accuracy": top5_correct / total if total else 0.0,
        "correct": correct,
        "top5_correct": top5_correct,
        "total": total,
        "ci95_top1": wilson_ci(correct, total),
        "ci95_top5": wilson_ci(top5_correct, total),
        "fit_seconds": fit_s,
        "predict_seconds": infer_s,
    }


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_run(payload, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(to_jsonable(payload), indent=2, sort_keys=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (RESULTS / f"{stamp}_linear_probe_{name}.json").write_text(blob, encoding="utf-8")
    latest = RESULTS / f"latest_linear_probe_{name}.json"
    latest.write_text(blob, encoding="utf-8")
    return latest


def load_latest(name):
    path = RESULTS / f"latest_{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def make_charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    lp = {n: load_latest(f"linear_probe_{n}") for n in CIFAR}
    lp = {n: p for n, p in lp.items() if p}
    if not lp:
        raise SystemExit(f"No linear-probe JSONs in {RESULTS}")

    # ---- Chart 1: CIFAR zero-shot vs linear probe ------------------------- #
    names = [n for n in CIFAR if n in lp]
    zs = [load_latest(n) for n in names]
    labels = [CIFAR[n]["display"] for n in names]
    x = np.arange(len(names))
    w = 0.36

    zs_vals = [100.0 * p["metrics"]["top1_accuracy"] if p else np.nan for p in zs]
    lp_vals = [100.0 * lp[n]["metrics"]["top1_accuracy"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 5.6))
    b1 = ax.bar(x - w / 2, zs_vals, w, label="zero-shot (ImageNet-1k head)",
                color="#1f77b4")
    b2 = ax.bar(x + w / 2, lp_vals, w, label="linear probe (frozen features)",
                color="#ff7f0e")
    for bars, vals, ps in ((b1, zs_vals, zs), (b2, lp_vals, lp)):
        for bar, v, p in zip(bars, vals, ps.values() if isinstance(ps, dict) else ps):
            if not np.isfinite(v):
                continue
            n = p["metrics"]["total"] if p else 0
            ax.annotate(f"{v:.2f}%\nn={n:,}", (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title(f"{MODEL_NAME}: CIFAR zero-shot vs linear probe\n"
                 "same frozen ImageNet-1k weights, different protocol")
    fig.tight_layout()
    fig.savefig(RESULTS / "lp_cifar_comparison.png", dpi=200)
    plt.close(fig)

    # ---- Chart 2: all four datasets --------------------------------------- #
    mini = load_latest("mini-imagenet")
    tiny = load_latest("tiny-imagenet-c")
    zs_by = {n: load_latest(n) for n in CIFAR}
    cats = ["mini-ImageNet", "CIFAR-10", "CIFAR-100", "Tiny-ImageNet-C"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    zs_all, zs_n = [], []
    for doc in (mini, zs_by["cifar10"], zs_by["cifar100"], tiny):
        if doc is None:
            zs_all.append(np.nan)
            zs_n.append(0)
        elif doc.get("dataset") == "tiny-imagenet-c":
            zs_all.append(100.0 * doc["mean_accuracy"])
            zs_n.append(int(doc["data"]["images_evaluated"]))
        else:
            zs_all.append(100.0 * doc["metrics"]["top1_accuracy"])
            zs_n.append(int(doc["metrics"]["total"]))

    lp_all = [np.nan, np.nan, np.nan, np.nan]
    lp_n = [0, 0, 0, 0]
    for i, n in enumerate(names):
        idx = cats.index(CIFAR[n]["display"])
        lp_all[idx] = 100.0 * lp[n]["metrics"]["top1_accuracy"]
        lp_n[idx] = int(lp[n]["metrics"]["total"])

    x = np.arange(len(cats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 6.5))
    zbars = ax.bar(x - w / 2, zs_all, w, color=colors,
                   label="zero-shot (ImageNet-1k mapping)")
    for i, (bar, v, n) in enumerate(zip(zbars, zs_all, zs_n)):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}%\nn={n:,}", (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8.5)

    any_lp = np.isfinite(lp_all)
    lbars = ax.bar(x[any_lp] + w / 2, np.array(lp_all)[any_lp], w,
                   color=[colors[i] for i in np.where(any_lp)[0]],
                   alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6,
                   label="linear probe (frozen features)")
    for i, bar in zip(np.where(any_lp)[0], lbars):
        v, n = lp_all[i], lp_n[i]
        ax.annotate(f"{v:.2f}%\nn={n:,}", (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}" for c in cats])
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, 120)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title("Accuracy on all 4 datasets by protocol\n"
                 "zero-shot for all; linear probe only where a train split exists")
    fig.tight_layout()
    fig.savefig(RESULTS / "lp_all_datasets.png", dpi=200)
    plt.close(fig)

    print(f"[charts] wrote {RESULTS / 'lp_cifar_comparison.png'} and "
          f"{RESULTS / 'lp_all_datasets.png'}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Linear probe on frozen DeiT features")
    ap.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"],
                    choices=list(CIFAR))
    ap.add_argument("--results", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--force-cache", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    global RESULTS
    if args.results:
        RESULTS = Path(args.results)
    cache_dir = Path(args.cache_dir) if args.cache_dir else RESULTS / "features"

    if args.plot_only:
        make_charts()
        return 0

    torch.manual_seed(args.seed)
    device, dev_name, batch, workers = configure_runtime(
        args.batch_size, args.threads, args.workers)

    print("=" * 72)
    print(f"device={device} gpu={dev_name} batch={batch} workers={workers}")
    print(f"model={MODEL_NAME} results={RESULTS}")
    print("=" * 72)

    model, transform, cfg = build_backbone(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"backbone ready: {params:,} params, feature dim={model.num_features}")

    summary = {}
    for name in args.datasets:
        X_train, y_train, X_test, y_test = get_features(
            model, name, transform, device, batch, workers, cache_dir,
            args.max_train, args.max_test, args.force_cache, args.seed)
        metrics = fit_and_eval(
            X_train, y_train, X_test, y_test, args.C)
        payload = {
            "dataset": name,
            "protocol": "linear-probe-frozen-backbone",
            "model": {
                "name": MODEL_NAME,
                "source": "timm",
                "pretrained": True,
                "timm_version": timm.__version__,
                "torch_version": torch.__version__,
                "params": params,
                "feature_dim": int(model.num_features),
            },
            "features": {
                "train_images": int(len(y_train)),
                "test_images": int(len(y_test)),
                "cache": str(feature_cache_path(name, cache_dir)),
                "subset": bool(args.max_train or args.max_test),
            },
            "classifier": {
                "type": "LogisticRegression",
                "scaler": "StandardScaler",
                "C": args.C,
                "max_iter": 2000,
            },
            "metrics": metrics,
            "run": {
                "seed": args.seed,
                "device": device,
                "gpu": dev_name,
                "batch_size": batch,
                "workers": workers,
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
        }
        path = save_run(payload, name)
        summary[name] = metrics["top1_accuracy"]
        print(f"[{name}] linear probe top1={metrics['top1_accuracy']:.4f} "
              f"top5={metrics['top5_accuracy']:.4f} -> {path}")

    make_charts()

    if summary:
        print("\nSummary (linear probe top-1):")
        for name, value in summary.items():
            zs = load_latest(name)
            gap = ""
            if zs:
                gap = f"  (zero-shot {100.0 * zs['metrics']['top1_accuracy']:.2f}%)"
            print(f"  {CIFAR[name]['display']:10s} {100.0 * value:6.2f}%{gap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
