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

## Quick start on Google Colab (T4/G4)

### 1. Put the dataset archives on Drive

Upload to **`/content/drive/MyDrive/DeIT/`**:

- `mini-ImageNet.tar`
- `Tiny-ImageNet-C.tar`

CIFAR-10/100 are downloaded automatically if the `.gz` archives are absent.

### 2. Clone and install

```bash
git clone <YOUR_REPO_URL> /content/DeIT
cd /content/DeIT
pip install -r requirements.txt
```

`torch` and `torchvision` are already on Colab — do **not** reinstall them.

### 3. Run

One command:

```bash
bash run_colab.sh
```

Or step by step:

```bash
python setup_colab.py --source /content/drive/MyDrive/DeIT
python zsl.py verify
python zsl.py clean --dataset all
python zsl.py tiny-c --resume
python zsl.py summary
```

Results go to **`/content/drive/MyDrive/DeIT/results`** by default. Override with
`--results /some/dir` on any command.

---

## Files

```
.
├── zsl.py              # single-file engine + CLI (verify / clean / tiny-c / summary)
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

## Resuming after a Colab disconnect

`zsl.py tiny-c` writes `results/tiny_c_partial.json` after **every**
`(corruption, severity)` set. Reconnect, re-run setup, then:

```bash
python zsl.py tiny-c --resume --results /content/drive/MyDrive/DeIT/results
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
