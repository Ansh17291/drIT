"""zsl.py - zero-shot ImageNet-1k label-mapping evaluation of DeiT.

Self-contained single file: no project modules, no external code.
Target: Google Colab G4 / NVIDIA T4 (16 GB), fp16 AMP; also runs on CPU.

Expected layout next to this file:
  mini-ImageNet/<wnid>/*.JPEG
  cifar-10-python/                         (auto-downloaded by torchvision)
  cifar-100-python/                        (auto-downloaded by torchvision)
  Tiny-ImageNet-C/<corruption>/<1-5>/<wnid>/*.JPEG   (one or two nested levels)

Protocol: every dataset class -> ImageNet-1k wnid -> the model's 1000-way index.
No training, no fine-tuning, no new head, no adversarial attacks, no defenses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder

import timm
from timm.data import ImageNetInfo, create_transform, resolve_data_config

try:
    from tqdm.auto import tqdm
except Exception:  # tqdm is optional
    tqdm = None

# --------------------------------------------------------------------------- #
# Paths and runtime configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
MINI_DIR = ROOT / "mini-ImageNet"
CIFAR10_ROOT = ROOT / "cifar-10-python"
CIFAR100_ROOT = ROOT / "cifar-100-python"
RESULTS = Path(os.environ.get("ZSL_RESULTS", str(ROOT / "results")))


def _resolve_tiny_c_root():
    """Accept both tar layouts:
       Tiny-ImageNet-C/<corruption>/<severity>/...      (single level)
       Tiny-ImageNet-C/Tiny-ImageNet-C/<corruption>/... (doubly nested)
    """
    candidates = [
        ROOT / "Tiny-ImageNet-C" / "Tiny-ImageNet-C",
        ROOT / "Tiny-ImageNet-C",
    ]
    for cand in candidates:
        if not cand.is_dir():
            continue
        for cdir in cand.iterdir():
            if not cdir.is_dir():
                continue
            for sdir in cdir.iterdir():
                if sdir.is_dir() and sdir.name.isdigit():
                    return cand
    return candidates[0]


TINY_C_ROOT = _resolve_tiny_c_root()

MODEL_NAME = os.environ.get("ZSL_MODEL", "deit_small_patch16_224")
NUM_CLASSES = 1000
SEED = 42

IS_COLAB = (
    "google.colab" in sys.modules
    or bool(os.environ.get("COLAB_GPU"))
    or Path("/content").exists()
)


def runtime():
    """Pick device, batch size, worker count and AMP dtype."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / (1024 ** 3)
        if IS_COLAB:
            # Colab T4 has 16 GB VRAM but only ~2 vCPUs.
            batch, workers = 128, 2
        elif vram >= 10:
            batch, workers = 128, 8
        elif vram >= 6:
            batch, workers = 64, 6
        else:
            batch, workers = 32, 4
        # T4 is Turing: fp16, not bf16.
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return {
            "device": "cuda",
            "gpu": props.name,
            "vram": round(vram, 2),
            "batch": batch,
            "workers": workers,
            "amp": amp,
            "use_amp": True,
        }
    cpus = os.cpu_count() or 1
    threads = int(os.environ.get("ZSL_THREADS", "0") or 0) or cpus
    threads = max(1, min(threads, cpus))
    torch.set_num_threads(threads)
    batch = int(os.environ.get("ZSL_BATCH", "0") or 0) or (64 if cpus >= 4 else 32)
    workers_env = os.environ.get("ZSL_WORKERS")
    if workers_env is None:
        # Windows spawn is slow and fragile; 0 is fast enough here because the
        # transform cost is small relative to DeiT-S inference on CPU.
        workers = 0
    else:
        workers = max(0, int(workers_env))
    return {
        "device": "cpu",
        "gpu": "CPU",
        "vram": 0.0,
        "batch": batch,
        "workers": workers,
        "threads": threads,
        "amp": None,
        "use_amp": False,
    }


RT = runtime()


# --------------------------------------------------------------------------- #
# ImageNet-1k wnid <-> output index
# --------------------------------------------------------------------------- #
def _imagenet_wnids():
    info = ImageNetInfo()
    candidates = []
    for attr in ("label_names", "synsets", "_synsets"):
        if hasattr(info, attr):
            try:
                candidates.append(list(getattr(info, attr)()))
            except Exception:
                pass
    for names in candidates:
        if len(names) == 1000 and all(
            isinstance(n, str) and n.startswith("n") for n in names[:5]
        ):
            return info, names
    for names in candidates:
        if len(names) == 1000:
            return info, names
    raise RuntimeError("Could not resolve 1000 ImageNet-1k wnids from timm ImageNetInfo")


INFO, WNIDS = _imagenet_wnids()
assert len(WNIDS) == 1000 and len(set(WNIDS)) == 1000, "wnid table is not 1000 unique ids"
WNID_TO_INDEX = {w: i for i, w in enumerate(WNIDS)}
DESCRIPTIONS = [INFO.index_to_description(i) for i in range(1000)]


# --------------------------------------------------------------------------- #
# Curated CIFAR-10 name -> ImageNet-1k wnid
# --------------------------------------------------------------------------- #
CIFAR10_WNIDS = {
    "airplane": "n02690373",    # airliner
    "automobile": "n04285008",  # sports car
    "bird": "n01558993",        # robin
    "cat": "n02123045",         # tabby
    "deer": "n02422699",        # impala (no generic deer leaf)
    "dog": "n02099601",         # golden retriever
    "frog": "n01641577",        # bullfrog
    "horse": "n02389026",       # sorrel
    "ship": "n03095699",        # container ship
    "truck": "n04467665",       # trailer truck
}


# --------------------------------------------------------------------------- #
# Curated CIFAR-100 name -> ImageNet-1k wnid
# Coarse / absent categories use the closest unique ImageNet-1k leaf.
# --------------------------------------------------------------------------- #
CIFAR100_WNIDS = {
    "apple": "n07742313",
    "aquarium_fish": "n01443537",
    "baby": "n03125729",
    "bear": "n02132136",
    "beaver": "n02363005",
    "bed": "n03388549",
    "bee": "n02206856",
    "beetle": "n02167151",
    "bicycle": "n03792782",
    "bottle": "n02823428",
    "bowl": "n03775546",
    "boy": "n09835506",
    "bridge": "n04366367",
    "bus": "n04146614",
    "butterfly": "n02279972",
    "camel": "n02437312",
    "can": "n03764736",
    "castle": "n02980441",
    "caterpillar": "n02280649",
    "cattle": "n02403003",
    "chair": "n03376595",
    "chimpanzee": "n02481823",
    "clock": "n02708093",
    "cloud": "n09288635",
    "cockroach": "n02233338",
    "couch": "n04344873",
    "crab": "n01978455",
    "crocodile": "n01697457",
    "cup": "n03063599",
    "dinosaur": "n01704323",
    "dolphin": "n02071294",
    "elephant": "n02504458",
    "flatfish": "n01496331",
    "forest": "n09332890",
    "fox": "n02119022",
    "girl": "n03770439",
    "hamster": "n02342885",
    "house": "n03776460",
    "kangaroo": "n01877812",
    "keyboard": "n03085013",
    "lamp": "n04380533",
    "lawn_mower": "n03649909",
    "leopard": "n02128385",
    "lion": "n02129165",
    "lizard": "n01693334",
    "lobster": "n01983481",
    "man": "n10148035",
    "maple_tree": "n12768682",
    "motorcycle": "n03785016",
    "mountain": "n09193705",
    "mouse": "n03794056",
    "mushroom": "n07734744",
    "oak_tree": "n12267677",
    "orange": "n07747607",
    "orchid": "n12057211",
    "otter": "n02444819",
    "palm_tree": "n07753275",
    "pear": "n07753113",
    "pickup_truck": "n03930630",
    "pine_tree": "n13054560",
    "plain": "n09468604",
    "plate": "n07579787",
    "poppy": "n07715103",
    "porcupine": "n02346627",
    "possum": "n01882714",
    "rabbit": "n02325366",
    "raccoon": "n02509815",
    "ray": "n01498041",
    "road": "n06794110",
    "rocket": "n04266014",
    "rose": "n12620546",
    "sea": "n09428293",
    "seal": "n02077923",
    "shark": "n01484850",
    "shrew": "n02441942",
    "skunk": "n02445715",
    "skyscraper": "n04562935",
    "snail": "n01944390",
    "snake": "n01735189",
    "spider": "n01773797",
    "squirrel": "n02356798",
    "streetcar": "n04335435",
    "sunflower": "n11939491",
    "sweet_pepper": "n07720875",
    "table": "n03201208",
    "tank": "n04389033",
    "telephone": "n03187595",
    "television": "n04404412",
    "tiger": "n02129604",
    "tractor": "n04465501",
    "train": "n04310018",
    "trout": "n02536864",
    "tulip": "n03991062",
    "turtle": "n01669191",
    "wardrobe": "n04550184",
    "whale": "n02066245",
    "willow_tree": "n12985857",
    "wolf": "n02114367",
    "woman": "n03450230",
    "worm": "n01930112",
}

DATASET_TABLES = {"cifar10": CIFAR10_WNIDS, "cifar100": CIFAR100_WNIDS}


def class_to_index_map(dataset, classes):
    """Map a loader's local class index -> ImageNet-1k output index."""
    if dataset in ("mini-imagenet", "tiny-imagenet-c"):
        mapping = [WNID_TO_INDEX[c] for c in classes]
    else:
        table = DATASET_TABLES[dataset]
        mapping = [WNID_TO_INDEX[table[c]] for c in classes]
    if len(mapping) != len(classes):
        raise ValueError(f"{dataset}: mapping length mismatch")
    if len(set(mapping)) != len(mapping):
        raise ValueError(f"{dataset}: colliding ImageNet-1k indices")
    return mapping


class Remap:
    """Picklable target transform: local class index -> ImageNet-1k index."""

    def __init__(self, mapping):
        self.mapping = [int(i) for i in mapping]

    def __call__(self, local_index):
        return self.mapping[int(local_index)]


def mapping_sha256():
    payload = {"wnids": WNIDS, "cifar10": CIFAR10_WNIDS, "cifar100": CIFAR100_WNIDS}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- #
# Dataset helpers
# --------------------------------------------------------------------------- #
def manifest_sha256(root):
    """SHA-256 over sorted relative paths + file sizes."""
    root = Path(root)
    rows = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                rows.append(f"{p.relative_to(root).as_posix()}\t{p.stat().st_size}")
            except OSError:
                continue
    rows.sort()
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def subset_indices(n, samples):
    if samples is None or samples >= n:
        return None
    rng = random.Random(SEED)
    return sorted(rng.sample(range(n), samples))


def make_loader(dataset):
    kwargs = dict(
        batch_size=RT["batch"],
        shuffle=False,
        num_workers=RT["workers"],
        pin_memory=(RT["device"] == "cuda"),
        drop_last=False,
    )
    if RT["workers"] > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def mini_loader(transform, samples=None):
    base = ImageFolder(MINI_DIR)
    classes = list(base.classes)
    mapping = class_to_index_map("mini-imagenet", classes)
    dataset = ImageFolder(MINI_DIR, transform=transform, target_transform=Remap(mapping))
    indices = subset_indices(len(dataset), samples)
    if indices is not None:
        dataset = Subset(dataset, indices)
    meta = {
        "dataset": "mini-imagenet",
        "root": str(MINI_DIR),
        "classes": len(classes),
        "class_names": classes,
        "images": len(dataset),
        "dataset_size": len(base),
        "manifest_sha256": manifest_sha256(MINI_DIR),
        "label_map_sha256": mapping_sha256(),
        "protocol_note": (
            "in-domain ImageNet subset (optimistic); raw local pool, "
            "not the standard 50/class val split"
        ),
    }
    return make_loader(dataset), meta


def cifar_loader(name, transform, samples=None):
    if name == "cifar10":
        cls, root = CIFAR10, CIFAR10_ROOT
    elif name == "cifar100":
        cls, root = CIFAR100, CIFAR100_ROOT
    else:
        raise ValueError(name)

    # download=True is a no-op when the official batches already exist.
    base = cls(root=root, train=False, download=True)
    classes = list(base.classes)
    mapping = class_to_index_map(name, classes)
    dataset = cls(
        root=root, train=False, download=True,
        transform=transform, target_transform=Remap(mapping),
    )
    indices = subset_indices(len(dataset), samples)
    if indices is not None:
        dataset = Subset(dataset, indices)
    meta = {
        "dataset": name,
        "root": str(root),
        "classes": len(classes),
        "class_names": classes,
        "images": len(dataset),
        "dataset_size": len(base),
        "manifest_sha256": manifest_sha256(root),
        "label_map_sha256": mapping_sha256(),
        "protocol_note": "out-of-domain transfer; 32x32 upscaled by timm transform",
    }
    return make_loader(dataset), meta


def tiny_c_sets():
    if not TINY_C_ROOT.is_dir():
        raise FileNotFoundError(f"Tiny-ImageNet-C not found at {TINY_C_ROOT}")
    out = {}
    for cdir in sorted(p for p in TINY_C_ROOT.iterdir() if p.is_dir()):
        sevs = sorted(
            (p.name for p in cdir.iterdir() if p.is_dir() and p.name.isdigit()),
            key=int,
        )
        if sevs:
            out[cdir.name] = sevs
    return out


def tiny_c_loader(corruption, severity, transform, samples=None):
    root = TINY_C_ROOT / corruption / str(severity)
    base = ImageFolder(root)
    classes = list(base.classes)
    mapping = class_to_index_map("tiny-imagenet-c", classes)
    dataset = ImageFolder(root, transform=transform, target_transform=Remap(mapping))
    indices = subset_indices(len(dataset), samples)
    if indices is not None:
        dataset = Subset(dataset, indices)
    meta = {
        "corruption": corruption,
        "severity": str(severity),
        "classes": len(classes),
        "images": len(dataset),
        "manifest_sha256": manifest_sha256(root),
    }
    return make_loader(dataset), meta


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_transform(model):
    """timm's own pretrained preprocessing for this model."""
    data_cfg = resolve_data_config(model.pretrained_cfg, model=model)
    return create_transform(**data_cfg, is_training=False), data_cfg


def build_model():
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES)
    transform, data_cfg = build_transform(model)
    model = model.to(RT["device"])
    if RT["device"] == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model, transform, data_cfg


def model_provenance(model, data_cfg):
    params = sum(p.numel() for p in model.parameters())
    return {
        "name": MODEL_NAME,
        "family": "deit",
        "source": "timm",
        "pretrained": True,
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "params": params,
        "patch_size": int(getattr(model.patch_embed, "patch_size", (16, 16))[0]),
        "input_size": list(data_cfg.get("input_size", (3, 224, 224))),
        "crop_pct": data_cfg.get("crop_pct"),
        "distilled": "distilled" in MODEL_NAME,
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def wilson_ci(correct, total, z=1.96):
    if total <= 0:
        return [0.0, 0.0]
    p = correct / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


@torch.inference_mode()
def evaluate(model, loader, desc="eval"):
    model.eval()
    correct = top5 = total = 0
    n_images = len(loader.dataset) if hasattr(loader, "dataset") else None
    start = time.perf_counter()

    bar = None
    if tqdm:
        bar = tqdm(
            loader,
            desc=desc,
            total=len(loader) if hasattr(loader, "__len__") else None,
            unit="batch",
            leave=True,
            dynamic_ncols=True,
            mininterval=0.3,
        )
    iterator = bar if bar is not None else loader

    for images, targets in iterator:
        images = images.to(RT["device"], non_blocking=True)
        targets = targets.to(RT["device"], non_blocking=True)
        if RT["use_amp"] and RT["device"] == "cuda":
            ctx = torch.autocast("cuda", dtype=RT["amp"])
        else:
            ctx = nullcontext()
        with ctx:
            out = model(images)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
            raise RuntimeError(f"unexpected logits shape {tuple(logits.shape)}")
        correct += int((logits.argmax(1) == targets).sum())
        top5 += int((logits.topk(5, 1).indices == targets[:, None]).any(1).sum())
        total += int(targets.numel())

        if bar is not None:
            elapsed = time.perf_counter() - start
            rate = total / elapsed if elapsed > 0 else 0.0
            seen = f"{total:,}"
            if n_images:
                seen += f"/{n_images:,}"
            bar.set_postfix_str(
                f"img {seen} | top1 {100.0 * correct / total:5.2f}% | {rate:5.1f} img/s"
            )

    elapsed = time.perf_counter() - start
    if bar is not None:
        bar.close()
    acc = correct / total if total else 0.0
    print(
        f"[{desc}] {total:,} images | top1 {100.0 * acc:.2f}% | "
        f"top5 {100.0 * top5 / total:.2f}% | "
        f"{total / elapsed:.1f} img/s | {elapsed:.1f}s"
    )
    return {
        "top1_accuracy": acc,
        "top5_accuracy": top5 / total if total else 0.0,
        "correct": correct,
        "top5_correct": top5,
        "total": total,
        "ci95_top1": wilson_ci(correct, total),
        "ci95_top5": wilson_ci(top5, total),
        "throughput_img_s": total / elapsed if elapsed > 0 else None,
        "elapsed_s": elapsed,
    }


# --------------------------------------------------------------------------- #
# JSON output
# --------------------------------------------------------------------------- #
def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) else v
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    return obj


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_run(payload, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(to_jsonable(payload), indent=2, sort_keys=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (RESULTS / f"{stamp}_deit_{name}.json").write_text(blob, encoding="utf-8")
    latest = RESULTS / f"latest_{name}.json"
    latest.write_text(blob, encoding="utf-8")
    return latest


def run_meta(samples):
    return {
        "samples": int(samples),
        "seed": SEED,
        "device": RT["device"],
        "gpu": RT["gpu"],
        "amp_dtype": str(RT["amp"]) if RT["use_amp"] else None,
        "batch_size": RT["batch"],
        "workers": RT["workers"],
        "timestamp": now_iso(),
        "model": MODEL_NAME,
    }


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #
def run_clean(dataset, model, transform, provenance, samples=None):
    if dataset == "all":
        names = ["mini-imagenet", "cifar10", "cifar100"]
    else:
        names = [dataset]

    for name in names:
        if name == "mini-imagenet":
            loader, meta = mini_loader(transform, samples)
        else:
            loader, meta = cifar_loader(name, transform, samples)
        print(f"[{name}] {meta['images']} images, {meta['classes']} classes")
        metrics = evaluate(model, loader, desc=name)
        payload = {
            "dataset": name,
            "protocol": "zero-shot-imagenet1k-mapping",
            "model": provenance,
            "data": meta,
            "run": run_meta(meta["images"]),
            "metrics": metrics,
        }
        path = save_run(payload, name)
        print(
            f"[{name}] top1={metrics['top1_accuracy']:.4f} "
            f"top5={metrics['top5_accuracy']:.4f} -> {path}"
        )


def run_tiny_c(model, transform, provenance, resume=False, samples=None,
               corruptions=None, severities=None):
    all_sets = tiny_c_sets()
    selected = corruptions or list(all_sets)
    selected = [c for c in selected if c in all_sets]
    if not selected:
        raise SystemExit(f"No matching corruptions. Available: {list(all_sets)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    partial_path = RESULTS / "tiny_c_partial.json"
    completed = {}
    if resume and partial_path.is_file():
        try:
            completed = json.loads(partial_path.read_text(encoding="utf-8")).get("sets", {})
        except Exception:
            completed = {}
        print(f"[tiny-c] resuming with {len(completed)} completed sets")

    total_images = 0
    for corruption in selected:
        sevs = severities or all_sets[corruption]
        sevs = [str(s) for s in sevs if str(s) in all_sets[corruption]]
        for severity in sevs:
            key = f"{corruption}/{severity}"
            if resume and key in completed:
                total_images += int(completed[key].get("total", 0))
                print(f"[tiny-c] skip {key}")
                continue
            loader, meta = tiny_c_loader(corruption, severity, transform, samples)
            print(f"[tiny-c] {key}: {meta['images']} images, {meta['classes']} classes")
            metrics = evaluate(model, loader, desc=key)
            total_images += int(meta["images"])
            completed[key] = {
                "top1_accuracy": metrics["top1_accuracy"],
                "top5_accuracy": metrics["top5_accuracy"],
                "correct": metrics["correct"],
                "top5_correct": metrics["top5_correct"],
                "total": metrics["total"],
                "ci95_top1": metrics["ci95_top1"],
                "manifest_sha256": meta["manifest_sha256"],
            }
            partial_path.write_text(
                json.dumps({"sets": completed}, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            print(f"[tiny-c] {key} top1={metrics['top1_accuracy']:.4f}")

    corruptions_out = {}
    for key, rec in completed.items():
        corruption, severity = key.split("/", 1)
        if corruption in selected:
            corruptions_out.setdefault(corruption, {})[severity] = rec

    severity_groups = {}
    for sevs in corruptions_out.values():
        for severity, rec in sevs.items():
            severity_groups.setdefault(severity, []).append(rec["top1_accuracy"])
    severity_mean = {
        s: float(np.mean(v))
        for s, v in sorted(severity_groups.items(), key=lambda kv: int(kv[0]))
    }

    all_top1 = [r["top1_accuracy"] for c in corruptions_out.values() for r in c.values()]
    all_top5 = [r["top5_accuracy"] for c in corruptions_out.values() for r in c.values()]

    payload = {
        "dataset": "tiny-imagenet-c",
        "protocol": "zero-shot-imagenet1k-mapping",
        "model": provenance,
        "data": {
            "root": str(TINY_C_ROOT),
            "label_map_sha256": mapping_sha256(),
            "corruptions_evaluated": len(corruptions_out),
            "sets_evaluated": sum(len(v) for v in corruptions_out.values()),
            "images_evaluated": int(total_images),
            "subset": bool(corruptions or severities or samples),
            "protocol_note": (
                "in-domain ImageNet subset (optimistic); shipped corrupted JPEGs, "
                "plain forward passes"
            ),
        },
        "run": run_meta(total_images),
        "corruptions": corruptions_out,
        "severity_mean": severity_mean,
        "mean_accuracy": float(np.mean(all_top1)) if all_top1 else None,
        "mean_top5_accuracy": float(np.mean(all_top5)) if all_top5 else None,
    }
    path = save_run(payload, "tiny-imagenet-c")
    print(
        f"[tiny-c] mean top1={payload['mean_accuracy']:.4f} over "
        f"{payload['data']['sets_evaluated']} sets -> {path}"
    )


# --------------------------------------------------------------------------- #
# Summary + charts
# --------------------------------------------------------------------------- #
CLEAN = ["mini-imagenet", "cifar10", "cifar100"]
DISPLAY = {"mini-imagenet": "mini-ImageNet", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
COLORS = {"mini-imagenet": "#4C72B0", "cifar10": "#DD8452", "cifar100": "#55A868"}


def load_latest(name):
    path = RESULTS / f"latest_{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summary_and_charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    clean = {n: load_latest(n) for n in CLEAN}
    clean = {n: p for n, p in clean.items() if p}
    tiny = load_latest("tiny-imagenet-c")
    if not clean and not tiny:
        raise SystemExit(f"No result JSONs in {RESULTS}")

    model = next(iter((clean or {"t": tiny}).values()))["model"]
    model_name = model["name"]

    if clean:
        names = [n for n in CLEAN if n in clean]
        metrics = [clean[n]["metrics"] for n in names]
        x = np.arange(len(names))
        top1 = [m["top1_accuracy"] for m in metrics]
        top5 = [m["top5_accuracy"] for m in metrics]
        err1 = np.array([
            [m["top1_accuracy"] - m["ci95_top1"][0] for m in metrics],
            [m["ci95_top1"][1] - m["top1_accuracy"] for m in metrics],
        ])
        err5 = np.array([
            [m["top5_accuracy"] - m["ci95_top5"][0] for m in metrics],
            [m["ci95_top5"][1] - m["top5_accuracy"] for m in metrics],
        ])
        w = 0.36
        colors = [COLORS[n] for n in names]
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.bar(x - w / 2, top1, w, yerr=err1, capsize=4, label="Top-1",
               color=colors, edgecolor="black", linewidth=0.6)
        ax.bar(x + w / 2, top5, w, yerr=err5, capsize=4, label="Top-5",
               color=colors, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6)
        for xi, n, m in zip(x, names, metrics):
            ax.text(xi - w / 2, m["top1_accuracy"] + 0.02,
                    f"{100 * m['top1_accuracy']:.1f}%\n(n={m['total']:,})",
                    ha="center", va="bottom", fontsize=8)
            ax.text(xi + w / 2, m["top5_accuracy"] + 0.02,
                    f"{100 * m['top5_accuracy']:.1f}%",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[n] for n in names])
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right")
        ax.set_title(f"{model_name} - zero-shot ImageNet-1k mapping\n"
                     "Clean test sets (Wilson 95% CI)")
        fig.text(
            0.01, 0.01,
            "mini-ImageNet is in-domain (optimistic); CIFAR-10/100 are out-of-domain "
            "after 32x32 -> 224x224 upscaling.",
            fontsize=7.5, color="#444444",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(RESULTS / "clean_accuracy.png", dpi=200)
        plt.close(fig)

    if tiny and tiny.get("corruptions"):
        corruptions = tiny["corruptions"]
        sevs = sorted({int(s) for v in corruptions.values() for s in v})
        fig, ax = plt.subplots(figsize=(10.4, 6.0))
        cmap = plt.get_cmap("tab20")
        groups = {}
        for i, (corruption, records) in enumerate(sorted(corruptions.items())):
            xs, ys = [], []
            for s in sevs:
                rec = records.get(str(s))
                if rec:
                    xs.append(s)
                    ys.append(rec["top1_accuracy"])
                    groups.setdefault(s, []).append(rec["top1_accuracy"])
            if xs:
                ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.2,
                        color=cmap(i % 20), alpha=0.85, label=corruption)
        mx = sorted(groups)
        ax.plot(mx, [float(np.mean(groups[s])) for s in mx], color="black",
                linewidth=3.0, marker="s", markersize=5, label="mean", zorder=5)
        ax.set_xticks(sevs)
        ax.set_xlabel("Corruption severity")
        ax.set_ylabel("Top-1 accuracy")
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        d = tiny["data"]
        ax.set_title(
            f"{model_name} - Tiny-ImageNet-C - zero-shot ImageNet-1k mapping\n"
            f"{d['corruptions_evaluated']} corruptions, {d['sets_evaluated']} sets, "
            f"{d['images_evaluated']:,} images"
        )
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=7.2, frameon=False)
        fig.tight_layout()
        fig.savefig(RESULTS / "tiny_c_severity.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        per_corruption = {
            c: float(np.mean([r["top1_accuracy"] for r in v.values()]))
            for c, v in corruptions.items()
        }
        items = sorted(per_corruption.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(8.2, 0.32 * len(items) + 1.8))
        ax.barh([k for k, _ in items], [v for _, v in items], color="#4C72B0")
        for yi, (_, v) in enumerate(items):
            ax.text(v + 0.005, yi, f"{100 * v:.1f}%", va="center", fontsize=7.5)
        ax.set_xlim(0, 1.0)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.set_xlabel("Mean top-1 accuracy (severity 1-5)")
        ax.set_title(f"{model_name} - Tiny-ImageNet-C per-corruption mean")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(RESULTS / "tiny_c_corruption_mean.png", dpi=200)
        plt.close(fig)

    def pct(v):
        return "-" if v is None else f"{100 * float(v):.2f}%"

    lines = [
        "# DeiT zero-shot ImageNet-1k evaluation - summary",
        "",
        "- Protocol: `zero-shot-imagenet1k-mapping`",
        f"- Model: `{model_name}` ({model['params']:,} params, timm {model['timm_version']})",
        f"- Generated: {now_iso()}",
        "",
        "## Clean test sets",
        "",
        "| Dataset | Classes | Images | Top-1 | 95% CI | Top-5 | Note |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for n in CLEAN:
        if n not in clean:
            continue
        m, d = clean[n]["metrics"], clean[n]["data"]
        lines.append(
            f"| {DISPLAY[n]} | {d['classes']} | {m['total']:,} | {pct(m['top1_accuracy'])} | "
            f"[{pct(m['ci95_top1'][0])}, {pct(m['ci95_top1'][1])}] | "
            f"{pct(m['top5_accuracy'])} | {d['protocol_note']} |"
        )
    lines += ["", "## Tiny-ImageNet-C", ""]
    if tiny:
        d = tiny["data"]
        lines += [
            f"- Sets: **{d['sets_evaluated']}** ({d['corruptions_evaluated']} corruptions)",
            f"- Images: **{d['images_evaluated']:,}**",
            f"- Mean top-1: **{pct(tiny.get('mean_accuracy'))}**",
            f"- Mean top-5: **{pct(tiny.get('mean_top5_accuracy'))}**",
            "",
            "| Severity | Mean top-1 |",
            "|---|---:|",
        ]
        for s, v in sorted(tiny.get("severity_mean", {}).items(), key=lambda kv: int(kv[0])):
            lines.append(f"| {s} | {pct(v)} |")
    else:
        lines.append("_No Tiny-ImageNet-C result yet._")
    lines += [
        "",
        "## Caveats",
        "",
        "- mini-ImageNet is the in-domain raw pool (optimistic), not the 50/class val split.",
        "- Tiny-ImageNet-C is in-domain; shipped corrupted JPEGs, plain forward passes, no mCE.",
        "- CIFAR-10/100 are out-of-domain after 32x32 -> 224x224 upscaling.",
        "- No fine-tuning, no attacks, no defenses.",
        "",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "protocol": "zero-shot-imagenet1k-mapping",
        "generated_at": now_iso(),
        "model": model,
        "clean": {n: {"metrics": clean[n]["metrics"], "data": clean[n]["data"]} for n in clean},
        "tiny_c": {
            "mean_accuracy": tiny.get("mean_accuracy"),
            "mean_top5_accuracy": tiny.get("mean_top5_accuracy"),
            "severity_mean": tiny.get("severity_mean"),
            "data": tiny.get("data"),
            "corruptions": tiny.get("corruptions"),
        } if tiny else None,
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"[summary] wrote summary.md / summary.json and charts to {RESULTS}")


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #
def cmd_verify():
    ok = True
    print(f"ImageNet-1k wnids: {len(WNIDS)}")
    for name, table in DATASET_TABLES.items():
        idxs = [WNID_TO_INDEX[w] for w in table.values()]
        unique = len(set(idxs)) == len(idxs)
        expected = 10 if name == "cifar10" else 100
        print(f"  {name}: {len(table)} classes, unique={unique}")
        ok = ok and unique and len(idxs) == expected

    if MINI_DIR.is_dir():
        wnids = sorted(p.name for p in MINI_DIR.iterdir() if p.is_dir())
        missing = [w for w in wnids if w not in WNID_TO_INDEX]
        print(f"  mini-ImageNet: {len(wnids)} classes on disk, unmapped={len(missing)}")
        ok = ok and not missing
    else:
        print(f"  mini-ImageNet: MISSING at {MINI_DIR}")
        ok = False

    for name, root, cls in (
        ("cifar10", CIFAR10_ROOT, CIFAR10),
        ("cifar100", CIFAR100_ROOT, CIFAR100),
    ):
        try:
            ds = cls(root=root, train=False, download=True)
            print(f"  {name}: {len(ds)} test images, {len(ds.classes)} classes")
        except Exception as exc:
            print(f"  {name}: ERROR {exc}")
            ok = False

    if TINY_C_ROOT.is_dir():
        sets = tiny_c_sets()
        n = sum(len(v) for v in sets.values())
        print(f"  Tiny-ImageNet-C: {len(sets)} corruptions, {n} sets")
    else:
        print(f"  Tiny-ImageNet-C: MISSING at {TINY_C_ROOT}")
        ok = False

    print(f"mapping_sha256: {mapping_sha256()}")
    print("VERIFY OK" if ok else "VERIFY FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p):
    p.add_argument("--results", default=None, help="results directory")
    p.add_argument("--model-name", default=None, help="override ZSL_MODEL")


def main(argv=None):
    ap = argparse.ArgumentParser(description="DeiT zero-shot ImageNet-1k evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="check label maps and dataset presence")
    _add_common(p_verify)

    p_clean = sub.add_parser("clean", help="evaluate mini-ImageNet / CIFAR-10 / CIFAR-100")
    p_clean.add_argument("--dataset", default="all",
                         choices=["mini-imagenet", "cifar10", "cifar100", "all"])
    p_clean.add_argument("--samples", type=int, default=None)
    _add_common(p_clean)

    p_tiny = sub.add_parser("tiny-c", help="evaluate Tiny-ImageNet-C")
    p_tiny.add_argument("--samples", type=int, default=None, help="cap images per set")
    p_tiny.add_argument("--corruptions", nargs="+", default=None)
    p_tiny.add_argument("--severities", nargs="+", default=None)
    p_tiny.add_argument("--resume", action="store_true")
    _add_common(p_tiny)

    p_summary = sub.add_parser("summary", help="build summary.md / summary.json / charts")
    _add_common(p_summary)

    args = ap.parse_args(argv)

    global RESULTS, MODEL_NAME
    if getattr(args, "results", None):
        RESULTS = Path(args.results)
    if getattr(args, "model_name", None):
        MODEL_NAME = args.model_name

    if args.cmd == "verify":
        return cmd_verify()
    if args.cmd == "summary":
        summary_and_charts()
        return 0

    torch.manual_seed(SEED)
    if RT["device"] == "cuda":
        torch.backends.cudnn.benchmark = True

    print("=" * 72)
    print(
        f"device={RT['device']} gpu={RT['gpu']} batch={RT['batch']} "
        f"workers={RT['workers']} threads={RT.get('threads', '-')} "
        f"amp={RT['amp'] if RT['use_amp'] else 'off'} colab={IS_COLAB}"
    )
    print(f"model={MODEL_NAME} results={RESULTS}")
    print("=" * 72)

    model, transform, data_cfg = build_model()
    provenance = model_provenance(model, data_cfg)
    print(f"model ready: params={provenance['params']:,}")

    if args.cmd == "clean":
        run_clean(args.dataset, model, transform, provenance, samples=args.samples)
    elif args.cmd == "tiny-c":
        run_tiny_c(
            model, transform, provenance,
            resume=args.resume, samples=args.samples,
            corruptions=args.corruptions, severities=args.severities,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
