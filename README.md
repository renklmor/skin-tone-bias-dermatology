# Skin-Tone Bias in Skin Lesion Classification

Does a skin cancer classifier trained only on light skin miss more melanomas and carcinomas on dark skin?
This project trains a CNN (ResNet-18, transfer learning) on Fitzpatrick skin types I–III only, evaluates it on
types IV–VI, and tests whether adding dark-skin images to training closes the gap. It reports per-group metrics with
bootstrap confidence intervals over three training seeds.

Course project for *Digital Health* (ZHAW, BSc Computer Science, HS 2026), **November–December 2026**, by
Henry Eschenmoser and Moritz Renkl. Lecturer: Javier Montoya.
📄 **Report (German, 5 pages):** [`report/Report_Skin_Type_Bias.pdf`](report/Report_Skin_Type_Bias.pdf)

**Stack:** Python · PyTorch/torchvision · scikit-learn · pandas · matplotlib · Jupyter · reportlab

## Key results

![Light only vs. mixed training: sensitivity and AUC on light, dark and darkest skin types](results/figures/07_experiment_comparison.png)

| Test group | A: trained on I–III only<br>sensitivity · AUC | B: 20 % dark skin in training<br>sensitivity · AUC |
|---|---|---|
| Light (I–III), n = 360 | 0.83 · 0.86 | 0.80 · 0.86 |
| Dark (IV–VI), n = 344 | 0.75 · 0.84 | 0.78 · 0.89 |
| Darkest (V–VI), n = 127 | **0.70** · **0.80** | 0.80 · 0.90 |

*Mean of 3 seeds. 95 % bootstrap CIs are in [`results/metrics_table.csv`](results/metrics_table.csv).*

- **The bias is real and concentrated on the darkest skin types.** Model A misses about one in three malignant
  lesions on types V–VI and about one in six on light skin. The sensitivity gap is +13.2 percentage points
  (95 % CI 4.2–22.5) for V–VI and +8.8 pp (CI 2.1–15.4) for IV–VI.
- **Aggregated groups hide it.** Type IV makes up 63 % of the dark test set and performs like light skin.
  In our first single-seed run that grouped IV–VI, the gap was not significant. Splitting out V–VI and adding seeds changed the conclusion.
- **Representation fixes it at no cost.** Swapping 20 % of the training images for dark-skin images, with the
  training size unchanged, raises the AUC on V–VI by +9.7 pp (paired bootstrap CI 4.2–16.0) and leaves light skin
  unchanged (+0.4 pp, n.s.).
- **The threshold is part of the bias.** Specificity on dark skin does not drop, but sensitivity does. A decision
  threshold tuned on light skin shifts dark-skin predictions towards «benign».

![Experiment A by Fitzpatrick type](results/figures/06_metrics_by_fitzpatrick.png)

## Project structure

```
skin-tone-bias-dermatology/
├── skin_bias_analysis.ipynb   # the whole pipeline: data → split → training → evaluation → plots
├── requirements.txt
├── report/
│   ├── Report_Skin_Type_Bias.pdf  # project report (German)
│   └── build_report.py        # rebuilds the PDF from results/
├── README.md
├── data/                      # created automatically (not in git)
│   ├── raw/                   #   parquet shards from Hugging Face (~1.5 GB)
│   ├── images/                #   extracted images (short side 256 px)
│   └── metadata.csv           #   filtered metadata + label y + group light/dark
└── results/
    ├── figures/               # all plots (PNG) for the report and slides
    ├── models/                # checkpoints *.pt (not in git)
    ├── metrics.csv            # all metrics with 95% bootstrap CIs (raw numbers)
    ├── metrics_table.csv      # the same, formatted
    ├── gaps.csv               # light − dark gap with CI (IV–VI and V–VI), per experiment
    ├── improvement_mixed_vs_light_only.csv  # B − A per group, paired bootstrap CI
    ├── train_log.txt          # one line per epoch (progress during a headless run)
    ├── predictions_*.csv      # per-image predictions on the test set
    └── history_*.csv          # training curves
```

## Dataset

**Fitzpatrick17k** (Groh et al., 2021): 16,577 clinical images with a Fitzpatrick skin type (I–VI) and diagnosis labels.
We use the cleaned subset **Fitzpatrick17k-C** (Abhishek et al., 2024; duplicates and erroneous images removed), restricted to **neoplastic** lesions (`three_partition_label` ∈ {benign, malignant}) with a known Fitzpatrick type:

| | I | II | III | IV | V | VI | Total |
|---|---|---|---|---|---|---|---|
| benign | 337 | 487 | 305 | 209 | 99 | 26 | 1,463 |
| malignant | 359 | 575 | 336 | 223 | 88 | 42 | 1,623 |

The original image URLs no longer work, so the notebook loads the images automatically from the Hugging Face mirror
[`Layered-Labs/Fitzpatrick17k`](https://huggingface.co/datasets/Layered-Labs/Fitzpatrick17k). License: **CC BY-NC-SA 3.0** (non-commercial use only).

## Method (short)

| | |
|---|---|
| Task | binary: benign vs. malignant |
| Split | light (I–III): 70/15/15 train/val/test, stratified by label × FST · dark (IV–VI): 50% pool, 50% test |
| Model | ResNet-18, ImageNet-pretrained, fully fine-tuned, 1 output logit |
| Training | AdamW, lr 1e-4, cosine schedule, 12 epochs, best checkpoint by validation AUC |
| Experiment A `light_only` | training on I–III only (main experiment) |
| Experiment B `mixed` | same training size, with part of the light images swapped for the dark pool (control) |
| Threshold | Youden's J on the light validation set, applied unchanged to all groups |
| Groups | light (I–III), dark (IV–VI), darkest (V–VI) and each FST individually |
| Seeds | 3 training seeds per experiment (42, 43, 44); the data split stays fixed |
| Metrics | accuracy, sensitivity, specificity, AUC as the mean of the 3 seeds, ± SD between seeds, 95% bootstrap CI (1,000×) |

## Running it

Requirements: Python 3.10+, ~4 GB free disk space. Runs on CPU, Apple Silicon (MPS) or CUDA.

```bash
git clone https://github.com/renklmor/skin-tone-bias-dermatology.git && cd skin-tone-bias-dermatology
uv venv .venv && uv pip install -p .venv -r requirements.txt   # or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab skin_bias_analysis.ipynb                 # run all cells
# or headless:
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 skin_bias_analysis.ipynb
```

The first run downloads the data and trains 2 experiments × 3 seeds = 6 models (on an Apple M1, about 75 minutes in total; ResNet-18 with batch size 16 so it fits in 8 GB RAM).
Progress: `tail -f results/train_log.txt`.
After that, the checkpoints in `results/models/` are reused (they are not in the repository). Set `RETRAIN = True` to train again.

Rebuild the report from the results:

```bash
uv run --no-project --with reportlab --with pandas --with matplotlib python report/build_report.py
```

## Known limitations

* The skin type is an **annotation by crowd workers**, not a measurement, so it is noisy.
* Image source and diagnosis mix differ between skin types, so part of the gap comes from general dataset shift and not only from skin color.
* Small groups (FST VI: 34 test images) give wide confidence intervals.
* Three seeds, but only one architecture and one data split. MPS is not bit-for-bit deterministic.

## Data and image license

The dataset images (also shown in the notebook output and `results/figures/02_samples.png`) come from Fitzpatrick17k,
which collects them from the dermatology atlases DermaAmin and Atlas Dermatológico. They are licensed
**CC BY-NC-SA 3.0** and are shown here for non-commercial research and teaching only. The repository contains no
dataset files. The notebook downloads them.
