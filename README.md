# GLEND | Nighttime light reconstruction

PyTorch training code for the Global Long-term Enhanced Nighttime-light Dataset (GLEND). The [annual GeoTIFF product](https://doi.org/10.11888/HumanNat.tpdc.303597) covers 1984–2025 on an approximately 1 km grid.

| Model | Task | Training input | Training target |
|---|---|---|---|
| NTBNet | Backward extension, 1984–1991 | 13 annual DMSP-OLS patches, 2012 down to 2000 | Eight annual patches, 1999 down to 1992 |
| NSFNet | Forward extension, 2013–2025 | 25 multisource channels for 2013 | DMSP-OLS for 2013 |

This repository covers training, patch validation and conversion of spatial TFRecords. Training requires separate [input patches](DATA_FORMAT.md). The annual GeoTIFF release alone cannot regenerate those inputs. Weights, the fitted normalizer, raw imagery exports, global inference, the historical eight-iteration production loop, MODEST, mosaicking, masks, GeoTIFF export and the global evaluation are outside this package.

## Setup

Run commands from the repository root in a fresh Python environment. The requirements list is based on direct imports. It does not pin a tested CUDA or Python environment. Choose a PyTorch build compatible with your machine. Full-size training patches require substantial memory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

In Windows PowerShell use `.\.venv\Scripts\Activate.ps1` to activate the environment. The optional CPU check uses small synthetic inputs to test output shapes and ranges. It does not train models or verify published results.

## Spatial branch

Put uncompressed `*.tfrecord` files in `data/spatial/`. Use a new tensor directory for each conversion. The check scans the files before writing and reports missing fields or unexpected sizes.

```bash
python preprocess_offline.py --check-only
python preprocess_offline.py
python NSFNet.py
```

The default mode requires one record per file. The original converter always returned the first record when indexing a file. For multi-record files, first audit the historical run for duplicate patches and overlap between splits. To convert every record exactly once, use `--allow-multi` on both preprocessing commands. This can change the historical sample population. Existing .pt files block conversion to prevent mixing runs. Keep source files unchanged during conversion.

The trainer fits min–max statistics before the 80/20 random patch split. It selects training patches using a normalized mean target threshold of 0.01 and a low-brightness quota of 30% per epoch, subject to availability. There is no fixed per-batch ratio. The default seed is 44. The model uses continuous sigmoid masking. It minimizes a zero-aware regression loss plus binary cross-entropy and activates MS-SSIM after epoch 10.

Keep `outputs/nsfnet/config.json`, `normalizer.pkl` and `models/best_model.pth` together. The lowest validation loss determines the best checkpoint. The final metrics use the last in-memory weights. To resume, use a full training checkpoint such as `models/latest_checkpoint.pth` with its original normalizer in the same run directory. Check that the file exists before starting. Only load trusted weights and normalizers.

## Temporal branch

Place at least two `*.tfrecord.gz` files in `patch/`. File order can affect the seeded 80/20 split. Preserve file lists and run settings for reproducibility. The default seed is 42. For fresh training, use a new output directory and leave resume variables unset.

```bash
python NTBNet.py --epochs 50
```

To continue from the most recent full checkpoint, set the final epoch number.

```bash
python NTBNet.py --resume outputs/ntbnet/checkpoints/last_skip_gate_only_checkpoint.pth --epochs 100
```

Weights for the lowest validation loss are in `outputs/ntbnet/checkpoints/best_skip_gate_only_model.pth`. Each forward pass returns eight channels reshaped into eight target years. Validation logs use the 0–6300 storage scale. Distinguish these from product evaluations on the 0–63 DN scale.

## Paths and defaults

| Environment variable | Default | Purpose |
|---|---|---|
| GLEND_SPATIAL | ./data/spatial/ | Spatial input records |
| GLEND_TENSORS | ./offline_tensors2013/ | Shared converter output and NSFNet input |
| GLEND_TEMPORAL | ./patch/ | Temporal input records |
| GLEND_NSF_OUTPUT | ./outputs/nsfnet | Spatial results |
| GLEND_NTB_OUTPUT | ./outputs/ntbnet | Temporal results |
| GLEND_NSF_RESUME | unset | Spatial training checkpoint |
| GLEND_NTB_RESUME | unset | Temporal checkpoint, overridden by --resume |

The converter accepts `--input` and `--output` overrides. If using a nondefault tensor path, set GLEND_TENSORS for training as well. The training scripts use the original model class names and state-dict keys. The repository changes path defaults and starts NTBNet from scratch unless a checkpoint is supplied. It preserves the two training loops, losses, sampling and optimizer settings. Fixed seeds alone do not guarantee identical runs across machines.

## Attribution

Use the linked dataset record for data attribution and identify the exact code revision separately. The dataset license does not grant software reuse rights.
