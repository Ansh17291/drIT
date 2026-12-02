"""Pipeline smoke test: no datasets and no pretrained weights required.

Run from the repo root:
    python smoke_test.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import timm
import torch
from torch.utils.data import DataLoader, TensorDataset

import zsl


class TupleModel(torch.nn.Module):
    """Mimics a distilled DeiT returning (main_logits, distill_logits)."""

    def __init__(self, n_classes: int = 1000):
        super().__init__()
        self.n_classes = n_classes

    def forward(self, x):
        logits = torch.randn(x.shape[0], self.n_classes)
        return logits, logits.clone()


def main() -> int:
    print("SMOKE TEST")

    # 1. Label maps.
    assert len(zsl.WNIDS) == 1000 and len(set(zsl.WNIDS)) == 1000
    c10 = zsl.class_to_index_map("cifar10", list(zsl.CIFAR10_WNIDS))
    c100 = zsl.class_to_index_map("cifar100", list(zsl.CIFAR100_WNIDS))
    assert len(c10) == 10 and len(set(c10)) == 10
    assert len(c100) == 100 and len(set(c100)) == 100
    print(f"  label maps OK (sha256={zsl.mapping_sha256()[:16]}...)")

    # 2. timm transform (random weights, no download).
    model = timm.create_model("deit_tiny_patch16_224", pretrained=False)
    transform, cfg = zsl.build_transform(model)
    assert tuple(cfg["input_size"]) == (3, 224, 224)
    print(f"  transform OK {cfg['input_size']} crop_pct={cfg.get('crop_pct')}")

    # 3. Evaluator, including tuple-output normalization.
    images = torch.rand(8, 3, 224, 224)
    labels = torch.randint(0, 1000, (8,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    metrics = zsl.evaluate(TupleModel(), loader, desc="smoke")
    assert metrics["total"] == 8
    assert 0.0 <= metrics["top1_accuracy"] <= 1.0
    assert metrics["ci95_top1"][0] <= metrics["ci95_top1"][1]
    print(f"  evaluator OK top1={metrics['top1_accuracy']:.3f}")

    # 4. Run-scoped JSON.
    with tempfile.TemporaryDirectory() as td:
        old_results = zsl.RESULTS
        zsl.RESULTS = Path(td)
        try:
            payload = {
                "dataset": "smoke",
                "protocol": "zero-shot-imagenet1k-mapping",
                "model": {"name": "deit_tiny_patch16_224", "pretrained": False, "params": 1},
                "data": {"classes": 1000, "images": 8},
                "run": {"samples": 8, "quick": True},
                "metrics": metrics,
            }
            path = zsl.save_run(payload, "smoke")
            assert path.is_file()
            loaded = json.loads(path.read_text(encoding="utf-8"))
            assert loaded["dataset"] == "smoke"
            assert loaded["metrics"]["total"] == 8
        finally:
            zsl.RESULTS = old_results
    print("  run JSON OK")

    print("SMOKE TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
