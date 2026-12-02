# DeiT zero-shot ImageNet-1k evaluation — Colab runbook

> **Repo-based.** All code lives in this repository. Clone it on Colab and run
> the commands below — there are no code cells to paste.
>
> Target: **Google Colab, G4 GPU (NVIDIA T4, 16 GB), CUDA, fp16 AMP.**
> The same code runs on CPU with no changes (much slower).

---

## 1. What this evaluates

Zero-shot accuracy of a **DeiT-S/16** (`deit_small_patch16_224`, ImageNet-1k
pretrained, original 1000-class head) on four datasets:

| Dataset | Role | Where it comes from |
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

## 2. Repository layout

```
.
├── zsl.py              # single-file engine + CLI
├── setup_colab.py      # extract .tar/.tar.gz/.tgz/.zip/.gz datasets
├── run_colab.sh        # one-command pipeline
├── smoke_test.py       # pipeline check, no datasets or weights
├── colab.ipynb         # optional notebook with the same steps
├── plan.md             # this file
├── requirements.txt
└── .gitignore          # datasets, archives and results are ignored
```

`zsl.py` is self-contained: no package imports, no hidden config, no repo modules
to wire up.

---

## 3. Dataset archives

Upload these to **`/content/drive/MyDrive/DeIT/`**:

- `mini-ImageNet.tar`
- `Tiny-ImageNet-C.tar`
- optionally `cifar-10-python.tar.gz` and `cifar-100-python.tar.gz`
  (if absent, torchvision downloads CIFAR automatically)

`setup_colab.py` accepts `.tar`, `.tar.gz`, `.tgz`, `.zip`, and `.gz`. It searches
`/content/drive/MyDrive/DeIT`, `/content/drive/MyDrive`, `/content`, and the repo
root, and it handles both one-level and doubly nested archive layouts.

Expected final layout:

```
/content/DeIT/
├── zsl.py
├── mini-ImageNet/<wnid>/*.JPEG
├── cifar-10-python/cifar-10-batches-py/...
├── cifar-100-python/cifar-100-python/...
└── Tiny-ImageNet-C/<corruption>/<1-5>/<wnid>/*.JPEG
```

---

## 4. Colab steps

### Step 0 — Confirm the GPU

```python
!nvidia-smi
import torch
print("cuda:", torch.cuda.is_available())
print("gpu :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
```

Expected: `Tesla T4`, `cuda: True`. If `cuda: False`, restart the runtime. Never
run `pip install torch` on Colab — it can replace the GPU wheel with a CPU wheel.

### Step 1 — Mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2 — Clone the repo

```python
!git clone <YOUR_REPO_URL> /content/DeIT
%cd /content/DeIT
!ls
```

If the repo is already cloned, just `%cd /content/DeIT`.

### Step 3 — Install the one extra package

```python
!pip -q install -r requirements.txt
```

`torch` and `torchvision` are preinstalled on Colab; leave them alone.

### Step 4 — Extract the datasets

```python
!python setup_colab.py --source /content/drive/MyDrive/DeIT
```

Expected final status lines: `mini-ImageNet OK`, `Tiny-ImageNet-C OK`,
`CIFAR-10 OK`, `CIFAR-100 OK` (or `MISSING` with a download note for CIFAR).

### Step 5 — Verify label maps and datasets

```python
!python zsl.py verify --results /content/drive/MyDrive/DeIT/results
```

Expected:

- `ImageNet-1k wnids: 1000`
- `cifar10: 10 classes, unique=True`
- `cifar100: 100 classes, unique=True`
- `mini-ImageNet: 29 classes on disk, unmapped=0`
- `cifar10: 10000 test images, 10 classes`
- `cifar100: 10000 test images, 100 classes`
- `Tiny-ImageNet-C: 15 corruptions, 75 sets`
- `VERIFY OK`

### Step 6 — Evaluate the three clean sets

```python
!python zsl.py clean --dataset all --results /content/drive/MyDrive/DeIT/results
```

### Step 7 — Evaluate Tiny-ImageNet-C (resumable)

```python
!python zsl.py tiny-c --resume --results /content/drive/MyDrive/DeIT/results
```

- Writes `tiny_c_partial.json` after **every** `(corruption, severity)` set.
- After a disconnect, re-run this exact command; completed sets are skipped.
- Sampled run: `!python zsl.py tiny-c --samples 1000 --resume --results ...`
  (1,000 images per set = 75,000 images, full 15 × 5 coverage).

### Step 8 — Summary and charts

```python
!python zsl.py summary --results /content/drive/MyDrive/DeIT/results
```

### Step 9 — Or run everything in one command

```python
!bash run_colab.sh
```

`run_colab.sh` does setup → verify → clean → Tiny-C → summary, using
`/content/drive/MyDrive/DeIT` as the archive source and results directory by
default. Override with two arguments:

```bash
bash run_colab.sh /path/to/archives /path/to/results
```

---

## 5. Resume after a disconnect

1. Reconnect and re-run Steps 1–4 (fresh VM needs Drive + datasets + code).
2. Re-run Step 7:

```python
!python zsl.py tiny-c --resume --results /content/drive/MyDrive/DeIT/results
```

`tiny_c_partial.json` lives on Drive, so completed sets are not repeated. Do not
delete it unless you intend to restart Tiny-C.

---

## 6. Command reference

```bash
# verify mappings + dataset presence
python zsl.py verify

# clean sets
python zsl.py clean --dataset all
python zsl.py clean --dataset cifar10

# Tiny-C (resumable)
python zsl.py tiny-c --resume
python zsl.py tiny-c --samples 1000 --resume
python zsl.py tiny-c --corruptions gaussian_noise shot_noise --severities 1 5

# summary + charts only
python zsl.py summary

# model variant
python zsl.py clean --dataset all --model-name deit_tiny_patch16_224

# results directory (works on every subcommand)
python zsl.py verify --results /content/drive/MyDrive/DeIT/results
```

`ZSL_RESULTS` and `ZSL_MODEL` environment variables are also supported; the CLI
flags take precedence.

---

## 7. Protocol and locked decisions

| Item | Decision |
|---|---|
| **Execution** | Google Colab G4 / NVIDIA T4 (16 GB), CUDA, fp16 AMP, batch 128, 2 DataLoader workers. |
| **Model** | `timm` → `deit_small_patch16_224` (`fb_in1k`), ImageNet-1k pretrained, **original 1000-class head**. |
| **No training** | No fine-tuning, no new heads, no dataset-specific training. |
| **No attacks** | No adversarial attacks, no defenses, no blockchain, no in-memory corruption generation. |
| **Scoring** | **Zero-shot ImageNet-1k label mapping**: dataset class → wnid → 1000-way index. Top-1 / top-5. |
| **Tiny-ImageNet-C** | Evaluate the **shipped corrupted JPEGs** directly, one plain forward-pass run per `(corruption, severity)` folder. No mCE normalization. |
| **Results** | `/content/drive/MyDrive/DeIT/results` (Drive, survives disconnects). |
| **Out of scope** | Training, FGSM/PGD/C&W, preprocessing defenses, detection, blockchain, mCE, fine-tuned heads. |

Reported numbers must always be labeled **zero-shot ImageNet-1k mapping**, never
"SOTA" or "fine-tuned accuracy".

---

## 8. Model variants

| `ZSL_MODEL` / `--model-name` | Params | Notes |
|---|---|---|
| `deit_small_patch16_224` ← default | 22.05 M | Non-distilled DeiT-S; single logit tensor. |
| `deit_small_distilled_patch16_224` | 22.44 M | Distilled; `eval()` averages the two heads. |
| `deit_tiny_patch16_224` | 5.72 M | Faster, lower accuracy. |
| `deit_base_patch16_224` | 86.57 M | Larger, slower on T4, still fits. |
| `deit3_small_patch16_224.fb_in1k` | 22.44 M | DeiT III alternative. |

---

## 9. Runtime estimates (T4, fp16, batch 128)

| Run | Images | Estimate |
|---|---:|---:|
| mini-ImageNet (full) | 17,382 | ~1–2 min |
| CIFAR-10 (full) | 10,000 | ~1 min |
| CIFAR-100 (full) | 10,000 | ~1 min |
| Tiny-ImageNet-C (full) | 750,000 | ~30–60 min |
| **Total** | **~787,000** | **≈ 35–65 min** |

If the GPU is shared or throttled, use `--samples 1000` on Tiny-C; it still covers
all 15 corruptions × 5 severities.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `cuda: False` | Runtime → Restart; do not `pip install torch`. |
| `CUDA out of memory` | Set `EVAL_BATCH_SIZE` to 64: edit the `IS_COLAB` branch in `zsl.py` (`batch, workers = 64, 2`). |
| `mini-ImageNet: MISSING` | Upload `mini-ImageNet.tar` to Drive; re-run `setup_colab.py`. |
| `Tiny-ImageNet-C: MISSING` | Upload `Tiny-ImageNet-C.tar`; the extractor and `zsl.py` both auto-detect one- or two-level nesting. |
| `No curated ImageNet-1k wnid` | A CIFAR class name changed; update `CIFAR10_WNIDS` / `CIFAR100_WNIDS` in `zsl.py` and re-run `verify`. |
| DataLoader worker errors | In `zsl.py`, set `workers = 0` in the `IS_COLAB` branch. |
| Tiny-C too slow | `--samples 1000`, or `--corruptions ... --severities ...`, or `--resume`. |
| Results missing after restart | They were written to `/content`, not Drive; pass `--results /content/drive/MyDrive/DeIT/results`. |
| `summary.md` missing | Run `python zsl.py summary` after at least one result JSON exists. |
| `timm` API error | `pip install -q "timm>=1.0.28"`; `zsl.py` falls back to `synsets()` / `_synsets`. |
| Near-chance accuracy | Treat as a bug: check the mapping, 1000-class head, and tuple logits. |

---

## 11. Success criteria

- [ ] Colab T4 detected; `torch.cuda.is_available() == True`; fp16 AMP in the log line.
- [ ] `python zsl.py verify` prints `VERIFY OK`.
- [ ] One shared `deit_small_patch16_224` evaluated on all four datasets with one protocol.
- [ ] Four result JSONs (plus Tiny-C per-set data) with full provenance.
- [ ] `summary.md`, `clean_accuracy.png`, `tiny_c_severity.png` generated from real JSON.
- [ ] A disconnect during Tiny-C resumes with `--resume` without redoing completed sets.
- [ ] `summary.md` states plainly: zero-shot ImageNet-1k mapping; mini-ImageNet and
      Tiny-ImageNet-C are in-domain ImageNet subsets (optimistic); CIFAR is
      out-of-domain; no fine-tuning or attacks.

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

## Appendix D - One-screen command summary

```python
# Colab
from google.colab import drive; drive.mount('/content/drive')
!git clone <YOUR_REPO_URL> /content/DeIT
%cd /content/DeIT
!pip -q install -r requirements.txt

!python setup_colab.py --source /content/drive/MyDrive/DeIT
!python zsl.py verify --results /content/drive/MyDrive/DeIT/results
!python zsl.py clean --dataset all --results /content/drive/MyDrive/DeIT/results
!python zsl.py tiny-c --resume --results /content/drive/MyDrive/DeIT/results
!python zsl.py summary --results /content/drive/MyDrive/DeIT/results
```

Or run everything at once:

```bash
bash run_colab.sh
```
