# DeiT zero-shot ImageNet-1k evaluation — local runbook

> **Local, CPU-only.** Runs on Windows with the datasets already on disk — no GPU
> and no Colab. A Colab variant is kept in Appendix E if you ever want it again.

---

## 1. What this evaluates

Zero-shot accuracy of a **DeiT-S/16** (`deit_small_patch16_224`, ImageNet-1k
pretrained, original 1000-class head) on four datasets:

| Dataset | Role | Where it comes from |
|---|---|---|
| mini-ImageNet | in-domain ImageNet subset (optimistic) | `mini-ImageNet/` |
| CIFAR-10 (test) | out-of-domain transfer | `cifar-10-python/` |
| CIFAR-100 (test) | out-of-domain transfer | `cifar-100-python/` |
| Tiny-ImageNet-C | in-domain corrupted ImageNet subset | `Tiny-ImageNet-C/` |

**Protocol:** every dataset class is translated to its ImageNet-1k synset/wnid
and then to the model's 1000-way output index. Top-1 and top-5 accuracy are
reported. No training, no fine-tuning, no new heads, no adversarial attacks, no
defenses.

---

## 2. Scope of this run

| Phase | When | Command |
|---|---|---|
| Clean sets: mini-ImageNet, CIFAR-10, CIFAR-100 | **now** | `python zsl.py clean --dataset all` |
| Summary + charts | **now** | `python zsl.py summary` |
| Tiny-ImageNet-C (750k images) | **later** | `python zsl.py tiny-c --resume` |

Tiny-ImageNet-C is wired up and resumable; it is simply not run yet. Nothing
else in the pipeline depends on it.

---

## 3. Repository layout

```
.
├── zsl.py              # single-file engine + CLI
├── linear_probe.py     # optional: frozen features + logistic regression (CIFAR)
├── setup_colab.py      # optional: extract .tar/.tar.gz/.tgz/.zip/.gz datasets
├── run_colab.sh        # optional Colab pipeline
├── smoke_test.py       # pipeline check, no datasets or weights
├── colab.ipynb         # optional notebook
├── plan.md             # this file
├── requirements.txt
└── .gitignore          # datasets, archives and results are ignored
```

`zsl.py` is self-contained: no package imports, no hidden config.

---

## 4. Dataset layout

The datasets are already extracted next to `zsl.py`:

```
DeIT/
├── mini-ImageNet/<wnid>/*.JPEG
├── cifar-10-python/cifar-10-batches-py/...
├── cifar-100-python/cifar-100-python/...
└── Tiny-ImageNet-C/<corruption>/<1-5>/<wnid>/*.JPEG
```

`setup_colab.py` is only needed if you ever have to re-extract an archive
(`.tar`, `.tar.gz`, `.tgz`, `.zip`, `.gz`). It is not part of the normal local
run.

---

## 5. Local steps

### Step 0 — Open a terminal in the repo

```powershell
cd "D:\Ansh_Work\Projects\College Projects\major project\DeIT"
python --version
```

### Step 1 — Check the environment

```powershell
python -c "import torch, timm; print('torch', torch.__version__); print('timm', timm.__version__); print('cuda', torch.cuda.is_available())"
```

Expected on this machine: `torch 2.13.0+cpu`, `timm 1.0.28`, `cuda False`.
CPU is fine — this runbook is CPU-only by design.

### Step 2 — Verify label maps and datasets

```powershell
python zsl.py verify
```

Expected:

- `ImageNet-1k wnids: 1000`
- `cifar10: 10 classes, unique=True`
- `cifar100: 100 classes, unique=True`
- `mini-ImageNet: 29 classes on disk, unmapped=0`
- `cifar10: 10000 test images, 10 classes`
- `cifar100: 10000 test images, 100 classes`
- `VERIFY OK`

### Step 3 — Evaluate the three clean sets

```powershell
python zsl.py clean --dataset all --results results
```

The first run downloads the DeiT-S weights (~90 MB) into the timm cache. Then it
prints one progress bar per dataset and saves `results/latest_<dataset>.json`
after each one.

If you want a quick sanity check first:

```powershell
python zsl.py clean --dataset cifar10 --samples 256 --results results
```

### Step 4 — Summary and charts

```powershell
python zsl.py summary --results results
```

Writes `results/summary.md`, `results/summary.json`, and `results/clean_accuracy.png`
(grouped Top-1 / Top-5 bars with Wilson 95% CI). The Tiny-C charts appear only
once `tiny-c` has run.

### Step 5 — Tiny-ImageNet-C (later)

```powershell
python zsl.py tiny-c --resume --results results
```

- Writes `results/tiny_c_partial.json` after **every** `(corruption, severity)`
  set, so stopping and restarting loses at most one set.
- Quick sampled version: `--samples 100` gives 7,500 images (15 × 5 × 100).
- Subset: `--corruptions gaussian_noise shot_noise --severities 1 5`.

---

## 6. Reading the progress bar

Each dataset prints one bar:

```
cifar10:  75%|#######5  | 12/16 [01:14<00:12, 3.04s/batch, img 384/512 | top1 16.41% | 5.2 img/s]
```

| Field | Meaning |
|---|---|
| `12/16` | batches completed / total |
| `[01:14<00:12]` | elapsed / estimated remaining |
| `3.04s/batch` | seconds per batch |
| `img 384/512` | images completed / dataset size |
| `top1 16.41%` | running top-1 accuracy so far |
| `5.2 img/s` | running throughput |

When the bar finishes, a plain summary line is printed:

```
[cifar10] 512 images | top1 15.43% | top5 42.19% | 5.9 img/s | 87.1s
```

The bar is live, so a moving ETA means it is actually executing. A frozen bar
with a rising `s/batch` usually means another CPU-heavy program is competing.

---

## 7. Command reference

```powershell
# verify mappings + dataset presence
python zsl.py verify

# clean sets
python zsl.py clean --dataset all
python zsl.py clean --dataset cifar10
python zsl.py clean --dataset mini-imagenet

# quick sanity check on a subset
python zsl.py clean --dataset cifar10 --samples 256

# Tiny-C (resumable, later)
python zsl.py tiny-c --resume
python zsl.py tiny-c --samples 100 --resume
python zsl.py tiny-c --corruptions gaussian_noise shot_noise --severities 1 5

# summary + charts only
python zsl.py summary

# model variant
python zsl.py clean --dataset all --model-name deit_tiny_patch16_224

# results directory (works on every subcommand)
python zsl.py clean --dataset all --results results
```

Environment variables (CLI flags take precedence):

| Variable | Default | Purpose |
|---|---|---|
| `ZSL_MODEL` | `deit_small_patch16_224` | model variant |
| `ZSL_RESULTS` | `results` | output directory |
| `ZSL_BATCH` | `64` (CPU) | batch size |
| `ZSL_WORKERS` | `2` (CPU) | DataLoader workers; `0` disables them |
| `ZSL_THREADS` | all logical CPUs | torch intra-op threads |

Example:

```powershell
$env:ZSL_BATCH="128"; $env:ZSL_THREADS="8"; python zsl.py clean --dataset all
```

---

## 8. Protocol and locked decisions

| Item | Decision |
|---|---|
| **Execution** | Local Windows CPU (AMD Ryzen 5 7520U, 4C/8T, 15 GB RAM). No GPU. |
| **Model** | `timm` → `deit_small_patch16_224` (`fb_in1k`), ImageNet-1k pretrained, **original 1000-class head**. |
| **No training** | No fine-tuning, no new heads, no dataset-specific training. |
| **No attacks** | No adversarial attacks, no defenses, no blockchain, no in-memory corruption generation. |
| **Scoring** | **Zero-shot ImageNet-1k label mapping**: dataset class → wnid → 1000-way index. Top-1 / top-5. |
| **Tiny-ImageNet-C** | Evaluate the **shipped corrupted JPEGs** directly, one plain forward-pass run per `(corruption, severity)` folder. No mCE normalization. |
| **Results** | `results/` next to `zsl.py`. |
| **Out of scope** | Training, FGSM/PGD/C&W, preprocessing defenses, detection, blockchain, mCE, fine-tuned heads. |

Reported numbers must always be labeled **zero-shot ImageNet-1k mapping**, never
"SOTA" or "fine-tuned accuracy".

---

## 9. Model variants

| `ZSL_MODEL` / `--model-name` | Params | Notes |
|---|---|---|
| `deit_small_patch16_224` ← default | 22.05 M | Non-distilled DeiT-S; single logit tensor. |
| `deit_small_distilled_patch16_224` | 22.44 M | Distilled; `eval()` averages the two heads. |
| `deit_tiny_patch16_224` | 5.72 M | Faster on CPU, lower accuracy. |
| `deit_base_patch16_224` | 86.57 M | Much slower on CPU; only if you have time. |
| `deit3_small_patch16_224.fb_in1k` | 22.44 M | DeiT III alternative. |

---

## 10. Runtime estimates

Measured on this machine (Ryzen 5 7520U, 8 threads, batch 64–128, no GPU):
roughly **10–14 images/s** end to end, depending on how much else is running.

| Run | Images | Estimate |
|---|---:|---:|
| mini-ImageNet (full) | 17,382 | ~25–30 min |
| CIFAR-10 (full) | 10,000 | ~13–17 min |
| CIFAR-100 (full) | 10,000 | ~13–17 min |
| **Clean total** | **37,382** | **~50–65 min** |
| Tiny-ImageNet-C (full, later) | 750,000 | ~15–20 h |
| Tiny-ImageNet-C (`--samples 100`, later) | 7,500 | ~10–15 min |

The clean run is the part you are doing now. Tiny-C at full scale is the reason
it was left for later; the sampled version gives the same 15 × 5 coverage in
minutes.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| Progress bar frozen at the first batch | DataLoader workers are starting (Windows spawn is slow). Wait ~20 s; if it persists, set `ZSL_WORKERS=0`. |
| `RuntimeError: DataLoader worker (pid ...) is killed` | Windows memory pressure. Set `$env:ZSL_WORKERS="0"` and re-run. |
| Very slow (`< 5 img/s`) | Close other apps; set `$env:ZSL_THREADS="8"`; keep batch at 64–128. |
| `CUDA out of memory` | Not applicable — this run is CPU. |
| `mini-ImageNet: MISSING` | The folder must sit next to `zsl.py`; re-extract with `setup_colab.py`. |
| `Tiny-ImageNet-C: MISSING` | Only matters for `tiny-c`; extract `Tiny-ImageNet-C.tar` when you get to it. |
| `No curated ImageNet-1k wnid` | A CIFAR class name changed; update `CIFAR10_WNIDS` / `CIFAR100_WNIDS` in `zsl.py` and re-run `verify`. |
| `summary.md` missing | Run `python zsl.py summary` after at least one `latest_*.json` exists. |
| Near-chance accuracy | Treat as a bug: check the mapping, the 1000-class head, and tuple logits. |
| Model download stalls | Re-run; timm caches under `%USERPROFILE%\.cache\huggingface`. |

---

## 12. Success criteria

- [ ] `python zsl.py verify` prints `VERIFY OK`.
- [ ] One shared `deit_small_patch16_224` evaluated on mini-ImageNet, CIFAR-10 and CIFAR-100 with one protocol.
- [ ] A live progress bar with ETA and running top-1 for every dataset.
- [ ] Three `latest_*.json` files with full provenance.
- [ ] `summary.md` and `clean_accuracy.png` generated from those JSONs.
- [ ] `summary.md` states plainly: zero-shot ImageNet-1k mapping; mini-ImageNet is
      in-domain (optimistic); CIFAR is out-of-domain; no fine-tuning or attacks.
- [ ] Tiny-ImageNet-C still runnable later with `--resume` (not required now).

---

## 13. Linear probe (optional, separate experiment)

The zero-shot pipeline never trains anything. Linear probing is a **supervised
transfer baseline** kept in its own file, `linear_probe.py`, so the zero-shot
JSONs are never touched.

What it does:

1. Freezes the same `deit_small_patch16_224` backbone.
2. Extracts the 384-d CLS feature for every image, caching them under
   `results/features/`.
3. Fits a `StandardScaler` + multinomial `LogisticRegression`.
4. Evaluates top-1 / top-5 (Wilson 95% CI) on a held-out split and writes
   separate JSONs.

Per-dataset protocols, because only two datasets have an official train split:

| Dataset | Protocol | Why |
|---|---|---|
| CIFAR-10 / CIFAR-100 | official 50k train -> official 10k test | textbook linear probe |
| mini-ImageNet | stratified 80/20 split, seeded | this copy (29 classes) has no split |
| Tiny-ImageNet-C | fit on severity 1, test on severity 5 | shipped corrupted test images only |

```powershell
# everything (~4 h on this CPU)
python linear_probe.py --results results

# per protocol
python linear_probe.py --datasets cifar10 cifar100 --results results
python linear_probe.py --datasets mini-imagenet --results results
python linear_probe.py --datasets tiny-c --results results

# re-render charts from existing JSONs
python linear_probe.py --plot-only --results results
```

Quick test (small subsets, minutes):

```powershell
python linear_probe.py --datasets cifar10 --max-train 5000 --max-test 2000 --results results
python linear_probe.py --datasets tiny-c --max-train 15000 --max-test 5000 --results results
```

On GPU (Colab), keep the feature cache off Drive:

```python
!python linear_probe.py --datasets cifar10 cifar100 tiny-c \
    --results /content/drive/MyDrive/drIT/results \
    --cache-dir /content/features
```

Outputs:

- `latest_linear_probe_{mini-imagenet,cifar10,cifar100,tiny-c}.json`
- `lp_cifar_comparison.png` - zero-shot vs probe, CIFAR-10/100
- `lp_all_datasets.png` - all four datasets by protocol
- `lp_tiny_c_corruptions.png` - Tiny-C per corruption, zero-shot vs probe

Do **not** run it at the same time as `tiny-c`: both are CPU-bound and would
roughly halve each other's throughput. Run them sequentially.

Report the numbers as separate protocols ("zero-shot ImageNet-1k mapping" and
"linear probe on frozen features"), never merged into one score. Always state
the Tiny-C probe as "severity-1 -> severity-5", since no clean train split
exists for that dataset.

---

## Appendix A — CIFAR-10 mapping (`name → wnid → index`)

| CIFAR-10 class | wnid | Index | ImageNet-1k description |
|---|---|---:|---|
| `airplane` | `n02690373` | 404 | airliner |
| `automobile` | `n04285008` | 817 | sports car, sport car |
| `bird` | `n01558993` | 15 | robin, American robin, Turdus migratorius |
| `cat` | `n02123045` | 281 | tabby, tabby cat |
| `deer` | `n02422699` | 352 | impala, Aepyceros melampus |
| `dog` | `n02099601` | 207 | golden retriever |
| `frog` | `n01641577` | 30 | bullfrog, Rana catesbeiana |
| `horse` | `n02389026` | 339 | sorrel |
| `ship` | `n03095699` | 510 | container ship, containership, container vessel |
| `truck` | `n04467665` | 867 | trailer truck, tractor trailer, trucking rig, rig, articulated lorry, semi |

---

## Appendix B — CIFAR-100 mapping (`name → wnid → index`)

Every row is unique. Coarse/superclass-style CIFAR-100 categories use the closest unique
ImageNet-1k leaf; people, flowers and trees are inherently lossy because ImageNet-1k has
no generic leaves for them.

| CIFAR-100 class | wnid | Index | ImageNet-1k description |
|---|---|---:|---|
| `apple` | `n07742313` | 948 | Granny Smith |
| `aquarium_fish` | `n01443537` | 1 | goldfish, Carassius auratus |
| `baby` | `n03125729` | 516 | cradle |
| `bear` | `n02132136` | 294 | brown bear, bruin, Ursus arctos |
| `beaver` | `n02363005` | 337 | beaver |
| `bed` | `n03388549` | 564 | four-poster |
| `bee` | `n02206856` | 309 | bee |
| `beetle` | `n02167151` | 302 | ground beetle, carabid beetle |
| `bicycle` | `n03792782` | 671 | mountain bike, all-terrain bike, off-roader |
| `bottle` | `n02823428` | 440 | beer bottle |
| `bowl` | `n03775546` | 659 | mixing bowl |
| `boy` | `n09835506` | 981 | ballplayer, baseball player |
| `bridge` | `n04366367` | 839 | suspension bridge |
| `bus` | `n04146614` | 779 | school bus |
| `butterfly` | `n02279972` | 323 | monarch, monarch butterfly, milkweed butterfly, Danaus plexippus |
| `camel` | `n02437312` | 354 | Arabian camel, dromedary, Camelus dromedarius |
| `can` | `n03764736` | 653 | milk can |
| `castle` | `n02980441` | 483 | castle |
| `caterpillar` | `n02280649` | 324 | cabbage butterfly |
| `cattle` | `n02403003` | 345 | ox |
| `chair` | `n03376595` | 559 | folding chair |
| `chimpanzee` | `n02481823` | 367 | chimpanzee, chimp, Pan troglodytes |
| `clock` | `n02708093` | 409 | analog clock |
| `cloud` | `n09288635` | 974 | geyser |
| `cockroach` | `n02233338` | 314 | cockroach, roach |
| `couch` | `n04344873` | 831 | studio couch, day bed |
| `crab` | `n01978455` | 119 | rock crab, Cancer irroratus |
| `crocodile` | `n01697457` | 49 | African crocodile, Nile crocodile, Crocodylus niloticus |
| `cup` | `n03063599` | 504 | coffee mug |
| `dinosaur` | `n01704323` | 51 | triceratops |
| `dolphin` | `n02071294` | 148 | killer whale, killer, orca, grampus, sea wolf, Orcinus orca |
| `elephant` | `n02504458` | 386 | African elephant, Loxodonta africana |
| `flatfish` | `n01496331` | 5 | electric ray, crampfish, numbfish, torpedo |
| `forest` | `n09332890` | 975 | lakeside, lakeshore |
| `fox` | `n02119022` | 277 | red fox, Vulpes vulpes |
| `girl` | `n03770439` | 655 | miniskirt, mini |
| `hamster` | `n02342885` | 333 | hamster |
| `house` | `n03776460` | 660 | mobile home, manufactured home |
| `kangaroo` | `n01877812` | 104 | wallaby, brush kangaroo |
| `keyboard` | `n03085013` | 508 | computer keyboard, keypad |
| `lamp` | `n04380533` | 846 | table lamp |
| `lawn_mower` | `n03649909` | 621 | lawn mower, mower |
| `leopard` | `n02128385` | 288 | leopard, Panthera pardus |
| `lion` | `n02129165` | 291 | lion, king of beasts, Panthera leo |
| `lizard` | `n01693334` | 46 | green lizard, Lacerta viridis |
| `lobster` | `n01983481` | 122 | American lobster, Northern lobster, Maine lobster, Homarus americanus |
| `man` | `n10148035` | 982 | groom, bridegroom |
| `maple_tree` | `n12768682` | 990 | buckeye, horse chestnut, conker |
| `motorcycle` | `n03785016` | 665 | moped |
| `mountain` | `n09193705` | 970 | alp |
| `mouse` | `n03794056` | 674 | mousetrap |
| `mushroom` | `n07734744` | 947 | mushroom |
| `oak_tree` | `n12267677` | 988 | acorn |
| `orange` | `n07747607` | 950 | orange |
| `orchid` | `n12057211` | 986 | yellow lady's slipper, yellow lady-slipper, Cypripedium calceolus, Cypripedium parviflorum |
| `otter` | `n02444819` | 360 | otter |
| `palm_tree` | `n07753275` | 953 | pineapple, ananas |
| `pear` | `n07753113` | 952 | fig |
| `pickup_truck` | `n03930630` | 717 | pickup, pickup truck |
| `pine_tree` | `n13054560` | 997 | bolete |
| `plain` | `n09468604` | 979 | valley, vale |
| `plate` | `n07579787` | 923 | plate |
| `poppy` | `n07715103` | 938 | cauliflower |
| `porcupine` | `n02346627` | 334 | porcupine, hedgehog |
| `possum` | `n01882714` | 105 | koala, koala bear, kangaroo bear, native bear, Phascolarctos cinereus |
| `rabbit` | `n02325366` | 330 | wood rabbit, cottontail, cottontail rabbit |
| `raccoon` | `n02509815` | 387 | lesser panda, red panda, panda, bear cat, cat bear, Ailurus fulgens |
| `ray` | `n01498041` | 6 | stingray |
| `road` | `n06794110` | 919 | street sign |
| `rocket` | `n04266014` | 812 | space shuttle |
| `rose` | `n12620546` | 989 | hip, rose hip, rosehip |
| `sea` | `n09428293` | 978 | seashore, coast, seacoast, sea-coast |
| `seal` | `n02077923` | 150 | sea lion |
| `shark` | `n01484850` | 2 | great white shark, white shark, man-eater, man-eating shark, Carcharodon carcharias |
| `shrew` | `n02441942` | 356 | weasel |
| `skunk` | `n02445715` | 361 | skunk, polecat, wood pussy |
| `skyscraper` | `n04562935` | 900 | water tower |
| `snail` | `n01944390` | 113 | snail |
| `snake` | `n01735189` | 57 | garter snake, grass snake |
| `spider` | `n01773797` | 74 | garden spider, Aranea diademata |
| `squirrel` | `n02356798` | 335 | fox squirrel, eastern fox squirrel, Sciurus niger |
| `streetcar` | `n04335435` | 829 | streetcar, tram, tramcar, trolley, trolley car |
| `sunflower` | `n11939491` | 985 | daisy |
| `sweet_pepper` | `n07720875` | 945 | bell pepper |
| `table` | `n03201208` | 532 | dining table, board |
| `tank` | `n04389033` | 847 | tank, army tank, armored combat vehicle, armoured combat vehicle |
| `telephone` | `n03187595` | 528 | dial telephone, dial phone |
| `television` | `n04404412` | 851 | television, television system |
| `tiger` | `n02129604` | 292 | tiger, Panthera tigris |
| `tractor` | `n04465501` | 866 | tractor |
| `train` | `n04310018` | 820 | steam locomotive |
| `trout` | `n02536864` | 391 | coho, cohoe, coho salmon, blue jack, silver salmon, Oncorhynchus kisutch |
| `tulip` | `n03991062` | 738 | pot, flowerpot |
| `turtle` | `n01669191` | 37 | box turtle, box tortoise |
| `wardrobe` | `n04550184` | 894 | wardrobe, closet, press |
| `whale` | `n02066245` | 147 | grey whale, gray whale, devilfish, Eschrichtius gibbosus, Eschrichtius robustus |
| `willow_tree` | `n12985857` | 991 | coral fungus |
| `wolf` | `n02114367` | 269 | timber wolf, grey wolf, gray wolf, Canis lupus |
| `woman` | `n03450230` | 578 | gown |
| `worm` | `n01930112` | 111 | nematode, nematode worm, roundworm |

---

## Appendix C — Result JSON shape

```json
{
  "dataset": "cifar10",
  "protocol": "zero-shot-imagenet1k-mapping",
  "model": {
    "name": "deit_small_patch16_224",
    "family": "deit",
    "source": "timm",
    "pretrained": true,
    "timm_version": "1.0.28",
    "torch_version": "2.x",
    "params": 22050664,
    "patch_size": 16,
    "input_size": [3, 224, 224],
    "crop_pct": 0.9,
    "distilled": false
  },
  "data": {
    "root": "...",
    "classes": 10,
    "images": 10000,
    "dataset_size": 10000,
    "manifest_sha256": "...",
    "label_map_sha256": "...",
    "protocol_note": "out-of-domain transfer; 32x32 upscaled by timm transform"
  },
  "run": {
    "samples": 10000,
    "seed": 42,
    "device": "cuda",
    "gpu": "Tesla T4",
    "amp_dtype": "torch.float16",
    "batch_size": 128,
    "workers": 2,
    "timestamp": "..."
  },
  "metrics": {
    "top1_accuracy": 0.0,
    "top5_accuracy": 0.0,
    "correct": 0,
    "top5_correct": 0,
    "total": 10000,
    "ci95_top1": [0.0, 0.0],
    "ci95_top5": [0.0, 0.0],
    "throughput_img_s": 0.0,
    "elapsed_s": 0.0
  }
}
```

Tiny-ImageNet-C adds `corruptions[corruption][severity]`, `severity_mean`,
`mean_accuracy`, `mean_top5_accuracy`, and `data.sets_evaluated` / `data.images_evaluated`.

---

---

## Appendix D - One-screen command summary (local)

```powershell
cd "D:\Ansh_Work\Projects\College Projects\major project\DeIT"

python zsl.py verify
python zsl.py clean --dataset all --results results
python zsl.py summary --results results

# optional linear-probe baseline (separate protocol, do not run with tiny-c)
python linear_probe.py --datasets cifar10 cifar100 --results results
python linear_probe.py --plot-only --results results
```

Later, Tiny-ImageNet-C:

```powershell
python zsl.py tiny-c --samples 100 --resume --results results   # quick, ~10-15 min
python zsl.py tiny-c --resume --results results                 # full, ~15-20 h
```

Quick sanity check without waiting for a full dataset:

```powershell
python zsl.py clean --dataset cifar10 --samples 256 --results results
```

---

## Appendix E - Optional Colab variant

Only needed if you go back to a GPU. The same `zsl.py` runs unchanged.

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/Ansh17291/drIT.git /content/drIT
%cd /content/drIT
!pip -q install -r requirements.txt

!python setup_colab.py --source /content/drive/MyDrive/drIT --results /content/drive/MyDrive/drIT/results
!python zsl.py verify --results /content/drive/MyDrive/drIT/results
!python zsl.py clean --dataset all --results /content/drive/MyDrive/drIT/results
!python zsl.py tiny-c --resume --results /content/drive/MyDrive/drIT/results
!python zsl.py summary --results /content/drive/MyDrive/drIT/results
```

Notes:

- Never `pip install torch` on Colab; it can replace the CUDA wheel.
- On a T4/G4 the clean sets take ~3-5 min and full Tiny-C ~30-60 min.
- Results on Drive survive disconnects; `tiny_c_partial.json` makes Tiny-C resumable.
