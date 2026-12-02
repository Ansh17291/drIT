# DeiT zero-shot ImageNet-1k evaluation

Zero-shot accuracy of a **DeiT-S/16** (`deit_small_patch16_224`, ImageNet-1k
pretrained) on four datasets:

| Dataset | Role | Source |
|---|---|---|
| mini-ImageNet | in-domain ImageNet subset (optimistic) | `mini-ImageNet/` |
| CIFAR-10 (test) | out-of-domain transfer | auto-download / `cifar-10-python/` |
| CIFAR-100 (test) | out-of-domain transfer | auto-download / `cifar-100-python/` |
| Tiny-ImageNet-C | in-domain corrupted ImageNet subset | `Tiny-ImageNet-C/` |

**Protocol:** every dataset class is translated to its ImageNet-1k synset/wnid
and then to the model's 1000-way output index. Top-1 and top-5 accuracy are
reported. No training, no fine-tuning, no new heads, no adversarial attacks, no
defenses.

---

## Quick start (local, CPU)

The datasets are expected next to `zsl.py` (already extracted):

```
mini-ImageNet/<wnid>/*.JPEG
cifar-10-python/cifar-10-batches-py/...
cifar-100-python/cifar-100-python/...
Tiny-ImageNet-C/<corruption>/<1-5>/<wnid>/*.JPEG
```

### 1. Install

```powershell
pip install -r requirements.txt
```

### 2. Verify

```powershell
python zsl.py verify
```

### 3. Clean evaluation (mini-ImageNet + CIFAR-10 + CIFAR-100)

```powershell
python zsl.py clean --dataset all --results results
```

A live progress bar shows batches, ETA, images done, running top-1 and img/s.

### 4. Summary and charts

```powershell
python zsl.py summary --results results
```

### 5. Tiny-ImageNet-C (later, resumable)

```powershell
python zsl.py tiny-c --resume --results results
```

Results go to `results/`. Override with `--results DIR` on any command.

CPU tuning: `ZSL_BATCH`, `ZSL_WORKERS`, `ZSL_THREADS` (see `plan.md`).

> Optional GPU/Colab variant: see Appendix E of `plan.md`.

---

## Files

```
.
├── zsl.py              # single-file engine + CLI (verify / clean / tiny-c / summary)
├── linear_probe.py     # optional: frozen features + logistic regression (CIFAR)
├── setup_colab.py      # extracts .tar/.tar.gz/.tgz/.zip/.gz datasets
├── run_colab.sh        # one-command pipeline
├── smoke_test.py       # pipeline check with no datasets or weights
├── colab.ipynb         # optional notebook (same steps as above)
├── plan.md             # full runbook / protocol
├── requirements.txt
└── .gitignore          # datasets, archives and results are ignored
```

Datasets and results are **not** committed. `zsl.py` is self-contained: no
package imports, no hidden config.

---

## Commands

```bash
# check label maps and dataset presence
python zsl.py verify

# clean test sets (mini-ImageNet, CIFAR-10, CIFAR-100)
python zsl.py clean --dataset all
python zsl.py clean --dataset cifar10

# Tiny-ImageNet-C, resumable
python zsl.py tiny-c --resume

# sampled Tiny-C (1,000 images per set = 75,000 total)
python zsl.py tiny-c --samples 1000 --resume

# a subset of corruptions / severities
python zsl.py tiny-c --corruptions gaussian_noise shot_noise --severities 1 5

# summary + charts from existing JSONs
python zsl.py summary

# model variant
python zsl.py clean --dataset all --model-name deit_tiny_patch16_224
```

`--results DIR` works on every subcommand.

---

## Linear probe (optional, separate protocol)

A supervised transfer baseline in its own file: the backbone stays frozen, a
`StandardScaler + LogisticRegression` is trained on top of the 384-d CLS
features. It never modifies the zero-shot JSONs.

| Dataset | Probe protocol |
|---|---|
| CIFAR-10 / CIFAR-100 | official 50k train -> official 10k test |
| mini-ImageNet | stratified 80/20 split (this copy has no official split) |
| Tiny-ImageNet-C | fit on severity 1, test on severity 5 (no clean train split) |

```powershell
# everything
python linear_probe.py --results results

# individual protocols
python linear_probe.py --datasets cifar10 cifar100 --results results
python linear_probe.py --datasets mini-imagenet --results results
python linear_probe.py --datasets tiny-c --results results

# re-render charts only
python linear_probe.py --plot-only --results results
```

- Feature caches go to `results/features/` (~120k CIFAR, ~17k mini, 300k Tiny-C images).
- Writes `lp_cifar_comparison.png`, `lp_all_datasets.png`, `lp_tiny_c_corruptions.png`.
- Report the Tiny-C number as "severity-1 -> severity-5 probe", never as a standard linear probe.
- Do **not** run it on CPU while `tiny-c` is running; both compete for the same cores.

---

## Resuming Tiny-ImageNet-C

`zsl.py tiny-c` writes `results/tiny_c_partial.json` after **every**
`(corruption, severity)` set. Re-run the same command to continue:

```powershell
python zsl.py tiny-c --resume --results results
```

Do not delete `tiny_c_partial.json` unless you want to restart Tiny-C.

---

## Outputs

In the results directory:

- `latest_mini-imagenet.json`, `latest_cifar10.json`, `latest_cifar100.json`
- `latest_tiny-imagenet-c.json`
- `tiny_c_partial.json` (resume state)
- `summary.json`, `summary.md`
- `clean_accuracy.png` — grouped top-1/top-5 bars with Wilson 95% CI
- `tiny_c_severity.png` — 15 corruption curves + bold mean line
- `tiny_c_corruption_mean.png` — mean top-1 per corruption

Every JSON records the model, parameter count, timm/torch versions, dataset
manifest SHA-256, label-map SHA-256, seed, device, batch size and AMP dtype.

---

## Protocol and caveats

- **Zero-shot ImageNet-1k mapping** only. Never label these numbers "SOTA" or
  "fine-tuned".
- **mini-ImageNet** here is the local raw pool (currently 29 of 100 wnids,
  ~600 images/class), not the standard 50/class val split. It overlaps
  ImageNet-1k pretraining data, so the score is **optimistic**.
- **Tiny-ImageNet-C** is also an in-domain ImageNet subset. The shipped corrupted
  JPEGs are evaluated directly with plain forward passes; no corruption is
  regenerated and no mCE normalization is applied.
- **CIFAR-10/100** are the genuinely out-of-domain numbers. 32×32 images are
  upscaled to 224×224 by timm's pretrained transform.
- CIFAR-100 coarse categories (people, flowers, trees) have no exact ImageNet-1k
  leaf; the curated mapping uses the closest unique leaf and is documented in
  `zsl.py` and `plan.md`.

See `plan.md` for the full protocol, runtime estimates and troubleshooting.
