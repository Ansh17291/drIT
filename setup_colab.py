"""Prepare datasets on Colab from .tar / .tar.gz / .tgz / .zip / .gz archives.

Usage
-----
    python setup_colab.py
    python setup_colab.py --source /content/drive/MyDrive/DeIT
    python setup_colab.py --source /content --force

It searches the given source directories (and the repo root) for archives,
extracts them into the layout expected by ``zsl.py``, and prints the results
directory to use.

Accepted archive names (case-sensitive stems, any of the listed extensions):
    mini-ImageNet.tar / .tar.gz / .tgz / .zip
    Tiny-ImageNet-C.tar / .tar.gz / .tgz / .zip
    cifar-10-python.tar.gz   or   cifar-10-batches-py.tar.gz
    cifar-100-python.tar.gz

Already-extracted folders are skipped unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import gzip
import shutil
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_SOURCES = [
    Path("/content/drive/MyDrive/DeIT"),
    Path("/content/drive/MyDrive"),
    Path("/content"),
    ROOT,
]

ARCHIVE_EXTS = [".tar", ".tar.gz", ".tgz", ".zip", ".gz"]


# --------------------------------------------------------------------------- #
# Archive helpers
# --------------------------------------------------------------------------- #
def find_archive(sources, stems):
    for src in sources:
        if not src.is_dir():
            continue
        for stem in stems:
            for ext in ARCHIVE_EXTS:
                candidate = src / f"{stem}{ext}"
                if candidate.is_file():
                    return candidate
    return None


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:*") as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # Python < 3.12
                tf.extractall(dest)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif name.endswith(".gz"):
        out = dest / archive.name[:-3]
        with gzip.open(archive, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        raise ValueError(f"Unsupported archive: {archive}")


def _move_into_place(src: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(target))


# --------------------------------------------------------------------------- #
# Layout validators
# --------------------------------------------------------------------------- #
def _wnid_dirs(path: Path):
    return [
        c for c in path.iterdir()
        if c.is_dir() and c.name.startswith("n") and len(c.name) == 9
    ]


def is_mini_imagenet(path: Path) -> bool:
    return len(_wnid_dirs(path)) >= 5


def is_tiny_c(path: Path) -> bool:
    for corruption in path.iterdir():
        if not corruption.is_dir():
            continue
        for severity in corruption.iterdir():
            if severity.is_dir() and severity.name.isdigit():
                return True
    return False


# --------------------------------------------------------------------------- #
# Placement
# --------------------------------------------------------------------------- #
def place_imagefolder(archive: Path, target: Path, validator) -> None:
    """Extract, find the directory that satisfies ``validator``, move it to target."""
    tmp = ROOT / (".extract_" + target.name)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    extract_archive(archive, tmp)

    candidates = [tmp] + [p for p in tmp.rglob("*") if p.is_dir()]
    for candidate in candidates:
        try:
            ok = validator(candidate)
        except OSError:
            ok = False
        if ok:
            _move_into_place(candidate, target)
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            return

    shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError(f"Could not find the expected layout inside {archive}")


def place_cifar(archive: Path, dest_parent: Path, batch_name: str) -> None:
    """Extract a CIFAR archive and place ``batch_name`` under ``dest_parent``."""
    tmp = ROOT / (".extract_" + dest_parent.name)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    extract_archive(archive, tmp)

    matches = [p for p in tmp.rglob(batch_name) if p.is_dir()]
    if matches:
        src = matches[0]
    elif (tmp / "test_batch").is_file():
        src = tmp
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"Could not find {batch_name} inside {archive}")

    _move_into_place(src, dest_parent / batch_name)
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Extract datasets for zsl.py")
    ap.add_argument("--source", action="append", default=None,
                    help="directory containing archives (repeatable)")
    ap.add_argument("--results", default=None, help="results directory to create")
    ap.add_argument("--force", action="store_true", help="re-extract even if present")
    args = ap.parse_args()

    sources = [Path(s) for s in (args.source or [])] + DEFAULT_SOURCES
    sources = [Path(s) for s in dict.fromkeys(str(s) for s in sources)]

    print("Searching for dataset archives in:")
    for src in sources:
        print(f"  {src}  {'[exists]' if src.is_dir() else ''}")

    # mini-ImageNet / Tiny-ImageNet-C
    for label, target, stems, validator in (
        (
            "mini-ImageNet",
            ROOT / "mini-ImageNet",
            ["mini-ImageNet", "mini-imagenet", "mini_imagenet"],
            is_mini_imagenet,
        ),
        (
            "Tiny-ImageNet-C",
            ROOT / "Tiny-ImageNet-C",
            ["Tiny-ImageNet-C", "tiny-imagenet-c", "Tiny-ImageNet_C", "tiny_imagenet_c"],
            is_tiny_c,
        ),
    ):
        if target.is_dir() and any(target.iterdir()) and not args.force:
            print(f"[skip]    {label}: already extracted at {target}")
            continue
        archive = find_archive(sources, stems)
        if archive is None:
            print(f"[missing] {label}: no archive found (looked for {stems})")
            continue
        print(f"[extract] {label}: {archive} -> {target}")
        place_imagefolder(archive, target, validator)

    # CIFAR-10 / CIFAR-100
    for label, dest_parent, batch_name, stems, marker in (
        (
            "CIFAR-10",
            ROOT / "cifar-10-python",
            "cifar-10-batches-py",
            ["cifar-10-python", "cifar-10-batches-py", "cifar10"],
            "test_batch",
        ),
        (
            "CIFAR-100",
            ROOT / "cifar-100-python",
            "cifar-100-python",
            ["cifar-100-python", "cifar100"],
            "test",
        ),
    ):
        target = dest_parent / batch_name
        if (target / marker).is_file() and not args.force:
            print(f"[skip]    {label}: already extracted at {target}")
            continue
        archive = find_archive(sources, stems)
        if archive is None:
            print(f"[missing] {label}: no archive found; torchvision will download it at run time")
            continue
        print(f"[extract] {label}: {archive} -> {target}")
        place_cifar(archive, dest_parent, batch_name)

    results = Path(args.results) if args.results else (
        Path("/content/drive/MyDrive/DeIT/results")
        if Path("/content/drive").is_dir()
        else ROOT / "results"
    )
    results.mkdir(parents=True, exist_ok=True)

    print("\nDataset status:")
    checks = [
        ("mini-ImageNet", (ROOT / "mini-ImageNet").is_dir()),
        ("Tiny-ImageNet-C", (ROOT / "Tiny-ImageNet-C").is_dir()),
        ("CIFAR-10", (ROOT / "cifar-10-python" / "cifar-10-batches-py" / "test_batch").is_file()),
        ("CIFAR-100", (ROOT / "cifar-100-python" / "cifar-100-python" / "test").is_file()),
    ]
    for name, ok in checks:
        print(f"  {name:16s} {'OK' if ok else 'MISSING'}")

    print(f"\nResults dir: {results}")
    print("\nNext:")
    print(f"  python zsl.py verify --results {results}")
    print(f"  python zsl.py clean --dataset all --results {results}")
    print(f"  python zsl.py tiny-c --resume --results {results}")
    print(f"  python zsl.py summary --results {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
