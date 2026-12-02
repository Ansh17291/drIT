"""linear_probe.py - frozen DeiT features + logistic regression.

Separate from the zero-shot pipeline in ``zsl.py``. Nothing here touches the
zero-shot result JSONs: this is a supervised transfer baseline that trains only
a linear classifier on top of frozen ImageNet-1k features.

Protocols
---------
cifar10, cifar100
    Official train split -> official test split (the textbook linear probe).

mini-imagenet
    This copy has no train/test split (29 classes, ~600 images each), so a
    fixed, seeded, class-stratified 80/20 split is used. Train on 80%,
    evaluate on the held-out 20%.

tiny-c
    Tiny-ImageNet-C ships corrupted *test* images only: there is no clean
    train split. The probe is therefore a robustness probe: fit on all 15
    corruptions at severity 1, evaluate on all 15 at severity 5. Report it as
    "severity-1 -> severity-5", never as a standard linear probe.

Commands
--------
    python linear_probe.py                       # all four datasets
    python linear_probe.py --datasets cifar10 cifar100
    python linear_probe.py --datasets mini-imagenet --test-frac 0.2
    python linear_probe.py --datasets tiny-c --tiny-c-train-sev 1 --tiny-c-test-sev 5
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder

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

MINI_ROOT = ROOT / "mini-ImageNet"
TINY_C_ROOT = ROOT / "Tiny-ImageNet-C"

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

ALL_DATASETS = ["mini-imagenet", "cifar10", "cifar100", "tiny-c"]
DISPLAY = {
    "mini-imagenet": "mini-ImageNet",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
    "tiny-c": "Tiny-ImageNet-C",
}
ZS_JSON = {
    "mini-imagenet": "mini-imagenet",
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "tiny-c": "tiny-imagenet-c",
}


# --------------------------------------------------------------------------- #
# Runtime
# --------------------------------------------------------------------------- #
def configure_runtime(batch_arg, threads_arg, workers_arg):
    if torch.cuda.is_available():
        device = "cuda"
        name = torch.cuda.get_device_name(0)
        batch = batch_arg or 128
        workers = workers_arg if workers_arg is not None else 2
    else:
        device = "cpu"
        name = "CPU"
        threads = threads_arg or int(os.environ.get("ZSL_THREADS", "0") or 0) or (os.cpu_count() or 4)
        torch.set_num_threads(max(1, threads))
        batch = batch_arg or 64
        workers = workers_arg if workers_arg is not None else 0
    return device, name, batch, max(0, workers)


def build_backbone(device):
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    transform = create_transform(**cfg, is_training=False)
    return model, transform, cfg


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class ListDataset(Dataset):
    """Minimal (path, label) dataset for the Tiny-C tree."""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as im:
            image = self.transform(im.convert("RGB"))
        return image, label


def make_loader(dataset, batch, workers, pin_memory=False):
    kwargs = dict(
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def subset(dataset, n, seed):
    if not n or n >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=n, replace=False)
    return Subset(dataset, np.sort(idx).tolist())


def stratified_split(targets, test_frac, seed):
    """Per-class split so every class is represented in train and test."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(targets):
        idx = np.flatnonzero(targets == cls)
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_frac)))
        test_idx.append(idx[:n_test])
        train_idx.append(idx[n_test:])
    return np.concatenate(train_idx), np.concatenate(test_idx)


def cap_items(items, cap, seed):
    """Seeded, class-balanced cap on a (path, label) list."""
    if not cap or cap >= len(items):
        return items
    labels = np.array([label for _, label in items])
    rng = np.random.default_rng(seed)
    keep = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        k = max(1, int(round(cap * len(idx) / len(items))))
        rng.shuffle(idx)
        keep.extend(idx[:k].tolist())
    keep.sort()
    return [items[i] for i in keep]


def tiny_c_layout(root, severity):
    if not root.is_dir():
        raise SystemExit(f"Tiny-ImageNet-C not found at {root}")
    corruptions = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not corruptions:
        raise SystemExit(f"No corruption folders inside {root}")
    classes = sorted(
        p.name for p in (root / corruptions[0] / str(severity)).iterdir() if p.is_dir()
    )
    if not classes:
        raise SystemExit(f"No class folders in {root / corruptions[0] / str(severity)}")
    for corruption in corruptions:
        found = sorted(
            p.name for p in (root / corruption / str(severity)).iterdir() if p.is_dir()
        )
        if found != classes:
            raise SystemExit(
                f"{corruption}/severity{severity} has a different class set "
                f"({len(found)} vs {len(classes)})"
            )
    return corruptions, classes


def tiny_c_items(root, corruption, severity, classes):
    base = root / corruption / str(severity)
    index = {name: i for i, name in enumerate(classes)}
    items = []
    for cls in classes:
        for path in sorted((base / cls).iterdir()):
            if path.suffix.lower() in (".jpeg", ".jpg", ".png"):
                items.append((path, index[cls]))
    return items


def feature_cache_path(dataset, cache_dir):
    safe = MODEL_NAME.replace("/", "_").replace(".", "_")
    return cache_dir / f"{dataset}_{safe}.npz"


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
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


def get_cifar_features(model, transform, name, device, batch, workers, cache,
                       max_train, max_test, seed):
    spec = CIFAR[name]
    train_full = spec["cls"](root=spec["root"], train=True, download=True,
                             transform=transform)
    test_full = spec["cls"](root=spec["root"], train=False, download=True,
                            transform=transform)

    X_train, y_train = extract_features(
        model, make_loader(subset(train_full, max_train, seed), batch, workers,
                           device == "cuda"),
        device, f"{name}/train")
    X_test, y_test = extract_features(
        model, make_loader(subset(test_full, max_test, seed), batch, workers,
                           device == "cuda"),
        device, f"{name}/test")
    extra = {"split": "official-train-test"}
    return X_train, y_train, X_test, y_test, extra


def get_mini_features(model, transform, device, batch, workers, cache,
                      max_train, max_test, seed, test_frac):
    if not MINI_ROOT.is_dir():
        raise SystemExit(f"mini-ImageNet not found at {MINI_ROOT}")
    dataset = ImageFolder(root=str(MINI_ROOT), transform=transform)
    targets = np.array([target for _, target in dataset.samples])
    train_idx, test_idx = stratified_split(targets, test_frac, seed)
    if max_train:
        train_idx = train_idx[np.sort(np.random.default_rng(seed).choice(
            len(train_idx), size=min(max_train, len(train_idx)), replace=False))]
    if max_test:
        test_idx = test_idx[np.sort(np.random.default_rng(seed + 1).choice(
            len(test_idx), size=min(max_test, len(test_idx)), replace=False))]

    X_train, y_train = extract_features(
        model, make_loader(Subset(dataset, train_idx.tolist()), batch, workers,
                           device == "cuda"),
        device, "mini-imagenet/train")
    X_test, y_test = extract_features(
        model, make_loader(Subset(dataset, test_idx.tolist()), batch, workers,
                           device == "cuda"),
        device, "mini-imagenet/test")
    extra = {
        "split": f"stratified-{1 - test_frac:.0%}/{test_frac:.0%}",
        "test_fraction": test_frac,
        "classes": int(len(np.unique(targets))),
    }
    return X_train, y_train, X_test, y_test, extra


def get_tiny_c_features(model, transform, device, batch, workers, cache,
                        max_train, max_test, seed, train_sev, test_sev):
    corruptions, classes = tiny_c_layout(TINY_C_ROOT, train_sev)
    tiny_c_layout(TINY_C_ROOT, test_sev)  # validate the test severity too
    per_corr_train = None
    per_corr_test = None
    if max_train:
        per_corr_train = max(1, max_train // len(corruptions))
    if max_test:
        per_corr_test = max(1, max_test // len(corruptions))

    X_parts, y_parts = [], []
    for corruption in corruptions:
        items = tiny_c_items(TINY_C_ROOT, corruption, train_sev, classes)
        items = cap_items(items, per_corr_train, seed)
        X, y = extract_features(
            model, make_loader(ListDataset(items, transform), batch, workers,
                               device == "cuda"),
            device, f"tiny-c/{corruption}/s{train_sev}")
        X_parts.append(X)
        y_parts.append(y)
    X_train = np.concatenate(X_parts)
    y_train = np.concatenate(y_parts)

    X_parts, y_parts, corr_parts = [], [], []
    for corruption in corruptions:
        items = tiny_c_items(TINY_C_ROOT, corruption, test_sev, classes)
        items = cap_items(items, per_corr_test, seed)
        X, y = extract_features(
            model, make_loader(ListDataset(items, transform), batch, workers,
                               device == "cuda"),
            device, f"tiny-c/{corruption}/s{test_sev}")
        X_parts.append(X)
        y_parts.append(y)
        corr_parts.append(np.full(len(y), corruption, dtype=object))
    X_test = np.concatenate(X_parts)
    y_test = np.concatenate(y_parts)
    test_corruption = np.concatenate(corr_parts).astype(str)

    extra = {
        "split": f"severity-{train_sev}-to-{test_sev}",
        "train_severity": int(train_sev),
        "test_severity": int(test_sev),
        "corruptions": corruptions,
        "test_corruption": test_corruption,
    }
    return X_train, y_train, X_test, y_test, extra


def get_features(model, transform, name, device, batch, workers, cache_dir,
                 max_train, max_test, force, seed, test_frac=0.2,
                 tiny_train_sev=1, tiny_test_sev=5):
    tag = name
    if name == "mini-imagenet":
        tag = f"mini-imagenet_tf{test_frac:g}"
    elif name == "tiny-c":
        tag = f"tiny-c_sev{tiny_train_sev}-{tiny_test_sev}"
    cache = feature_cache_path(tag, cache_dir)

    if cache.is_file() and not force:
        print(f"[{name}] loading cached features: {cache}")
        blob = np.load(cache, allow_pickle=True)
        extra = {}
        for key in ("test_corruption",):
            if key in blob.files:
                extra[key] = blob[key].astype(str)
        if "corruptions" in blob.files:
            extra["corruptions"] = [str(x) for x in blob["corruptions"]]
        if "train_severity" in blob.files:
            extra["train_severity"] = int(blob["train_severity"])
            extra["test_severity"] = int(blob["test_severity"])
        return blob["X_train"], blob["y_train"], blob["X_test"], blob["y_test"], extra

    if name in CIFAR:
        result = get_cifar_features(model, transform, name, device, batch, workers,
                                    cache, max_train, max_test, seed)
    elif name == "mini-imagenet":
        result = get_mini_features(model, transform, device, batch, workers, cache,
                                   max_train, max_test, seed, test_frac)
    elif name == "tiny-c":
        result = get_tiny_c_features(model, transform, device, batch, workers, cache,
                                     max_train, max_test, seed,
                                     tiny_train_sev, tiny_test_sev)
    else:
        raise SystemExit(f"unknown dataset: {name}")

    X_train, y_train, X_test, y_test, extra = result
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    if "test_corruption" in extra:
        payload["test_corruption"] = extra["test_corruption"]
    if "corruptions" in extra:
        payload["corruptions"] = np.array(extra["corruptions"], dtype=object)
    if "train_severity" in extra:
        payload["train_severity"] = extra["train_severity"]
        payload["test_severity"] = extra["test_severity"]
    np.savez_compressed(cache, **payload)
    print(f"[{name}] cached features -> {cache}")
    return X_train, y_train, X_test, y_test, extra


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


def fit_and_eval(X_train, y_train, X_test, y_test, C, test_corruption=None):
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
    metrics = {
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
    if test_corruption is not None:
        per = {}
        for corruption in sorted(np.unique(test_corruption)):
            mask = test_corruption == corruption
            n = int(mask.sum())
            hit = int((pred[mask] == y_test[mask]).sum())
            per[str(corruption)] = {
                "top1_accuracy": hit / n if n else 0.0,
                "total": n,
            }
        metrics["per_corruption"] = per
    return metrics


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
    lp = {n: load_latest(f"linear_probe_{n}") for n in ALL_DATASETS}
    lp = {n: p for n, p in lp.items() if p}
    if not lp:
        raise SystemExit(f"No linear-probe JSONs in {RESULTS}")

    # ---- Chart 1: CIFAR zero-shot vs linear probe ------------------------- #
    cifar_names = [n for n in ("cifar10", "cifar100") if n in lp]
    if cifar_names:
        zs = [load_latest(ZS_JSON[n]) for n in cifar_names]
        labels = [DISPLAY[n] for n in cifar_names]
        x = np.arange(len(cifar_names))
        w = 0.36

        zs_vals = [100.0 * p["metrics"]["top1_accuracy"] if p else np.nan for p in zs]
        lp_vals = [100.0 * lp[n]["metrics"]["top1_accuracy"] for n in cifar_names]

        fig, ax = plt.subplots(figsize=(9, 5.6))
        b1 = ax.bar(x - w / 2, zs_vals, w, label="zero-shot (ImageNet-1k head)",
                    color="#1f77b4")
        b2 = ax.bar(x + w / 2, lp_vals, w, label="linear probe (frozen features)",
                    color="#ff7f0e")
        for bars, vals, docs in ((b1, zs_vals, zs),
                                 (b2, lp_vals, [lp[n] for n in cifar_names])):
            for bar, value, doc in zip(bars, vals, docs):
                if not np.isfinite(value):
                    continue
                n = doc["metrics"]["total"] if doc else 0
                ax.annotate(f"{value:.2f}%\nn={n:,}",
                            (bar.get_x() + bar.get_width() / 2, value),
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
    cats = ALL_DATASETS
    colors = {"mini-imagenet": "#4C72B0", "cifar10": "#DD8452",
              "cifar100": "#55A868", "tiny-c": "#C44E52"}
    zs_all, zs_n, zs_docs = [], [], []
    for name in cats:
        doc = load_latest(ZS_JSON[name])
        zs_docs.append(doc)
        if doc is None:
            zs_all.append(np.nan)
            zs_n.append(0)
        elif doc.get("dataset") == "tiny-imagenet-c":
            zs_all.append(100.0 * doc["mean_accuracy"])
            zs_n.append(int(doc["data"]["images_evaluated"]))
        else:
            zs_all.append(100.0 * doc["metrics"]["top1_accuracy"])
            zs_n.append(int(doc["metrics"]["total"]))

    lp_all = [100.0 * lp[n]["metrics"]["top1_accuracy"] if n in lp else np.nan
              for n in cats]
    lp_n = [int(lp[n]["metrics"]["total"]) if n in lp else 0 for n in cats]

    x = np.arange(len(cats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 6.5))
    zbars = ax.bar(x - w / 2, zs_all, w,
                   color=[colors[c] for c in cats],
                   label="zero-shot (ImageNet-1k mapping)")
    for bar, value, n in zip(zbars, zs_all, zs_n):
        if np.isfinite(value):
            ax.annotate(f"{value:.2f}%\nn={n:,}",
                        (bar.get_x() + bar.get_width() / 2, value),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8.5)

    have_lp = np.isfinite(lp_all)
    lbars = ax.bar(x[have_lp] + w / 2, np.array(lp_all)[have_lp], w,
                   color=[colors[cats[i]] for i in np.where(have_lp)[0]],
                   alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6,
                   label="linear probe (see protocol note)")
    for i, bar in zip(np.where(have_lp)[0], lbars):
        ax.annotate(f"{lp_all[i]:.2f}%\nn={lp_n[i]:,}",
                    (bar.get_x() + bar.get_width() / 2, lp_all[i]),
                    textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[c] for c in cats])
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, 120)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Accuracy on all 4 datasets by protocol\n"
                 "zero-shot: ImageNet-1k mapping; probe: frozen features + logistic regression")
    note = ("mini-ImageNet probe: stratified 80/20 split (no official split in this copy).\n"
            "Tiny-ImageNet-C probe: fit on severity 1, tested on severity 5 (no clean train split).")
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, style="italic", color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "lp_all_datasets.png", dpi=200)
    plt.close(fig)

    # ---- Chart 3: Tiny-C per-corruption, zero-shot vs probe --------------- #
    tiny_lp = lp.get("tiny-c")
    tiny_zs = load_latest("tiny-imagenet-c")
    if tiny_lp and tiny_zs and "per_corruption" in tiny_lp["metrics"]:
        sev = str(tiny_lp["features"].get("test_severity", 5))
        per = tiny_lp["metrics"]["per_corruption"]
        corruptions = sorted(per)
        lp_vals = [100.0 * per[c]["top1_accuracy"] for c in corruptions]
        zs_vals = []
        for c in corruptions:
            rec = tiny_zs.get("corruptions", {}).get(c, {}).get(sev)
            zs_vals.append(100.0 * rec["top1_accuracy"] if rec else np.nan)

        x = np.arange(len(corruptions))
        w = 0.4
        fig, ax = plt.subplots(figsize=(14, 6.2))
        ax.bar(x - w / 2, zs_vals, w, label=f"zero-shot (severity {sev})",
               color="#C44E52")
        ax.bar(x + w / 2, lp_vals, w, label="linear probe (sev1 -> test)",
               color="#8172B2")
        for xi, value in zip(x, lp_vals):
            ax.annotate(f"{value:.1f}", (xi + w / 2, value),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(corruptions, rotation=45, ha="right")
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        ax.set_title(f"Tiny-ImageNet-C at severity {sev}: zero-shot vs linear probe "
                     f"(probe trained on severity {tiny_lp['features'].get('train_severity', 1)})")
        fig.tight_layout()
        fig.savefig(RESULTS / "lp_tiny_c_corruptions.png", dpi=200)
        plt.close(fig)

    written = [p.name for p in RESULTS.glob("lp_*.png")]
    print(f"[charts] wrote {', '.join(sorted(written))} to {RESULTS}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Linear probe on frozen DeiT features")
    ap.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS),
                    choices=list(ALL_DATASETS))
    ap.add_argument("--results", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="held-out fraction for mini-ImageNet (default 0.2)")
    ap.add_argument("--tiny-c-train-sev", type=int, default=1)
    ap.add_argument("--tiny-c-test-sev", type=int, default=5)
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
        X_train, y_train, X_test, y_test, extra = get_features(
            model, transform, name, device, batch, workers, cache_dir,
            args.max_train, args.max_test, args.force_cache, args.seed,
            test_frac=args.test_frac,
            tiny_train_sev=args.tiny_c_train_sev,
            tiny_test_sev=args.tiny_c_test_sev)

        protocol = "linear-probe-frozen-backbone"
        if name == "tiny-c":
            protocol = "linear-probe-severity-transfer"
        metrics = fit_and_eval(
            X_train, y_train, X_test, y_test, args.C,
            test_corruption=extra.get("test_corruption"))

        payload = {
            "dataset": name,
            "protocol": protocol,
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
                "split": extra.get("split"),
                "test_fraction": extra.get("test_fraction"),
                "train_severity": extra.get("train_severity"),
                "test_severity": extra.get("test_severity"),
                "classes": extra.get("classes"),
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
            zs = load_latest(ZS_JSON[name])
            gap = ""
            if zs:
                if zs.get("dataset") == "tiny-imagenet-c":
                    gap = f"  (zero-shot {100.0 * zs['mean_accuracy']:.2f}%)"
                else:
                    gap = f"  (zero-shot {100.0 * zs['metrics']['top1_accuracy']:.2f}%)"
            print(f"  {DISPLAY[name]:16s} {100.0 * value:6.2f}%{gap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
