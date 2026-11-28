# CMX Multi-Modal Semantic Segmentation — Baselines and Complementary Masking

Google Colab notebooks that train the **CMX** model (dual MiT-B2 / SegFormer-B2
encoder + MLP decoder) for RGB–Thermal / RGB–Infrared semantic segmentation.
They also add a training-time regularizer that makes the model more robust when one
modality is missing: **Complementary Random Masking + Self-Distillation (CRM)**.

All notebooks build on the official CMX code,
[huaaaliu/RGBX_Semantic_Segmentation](https://github.com/huaaaliu/RGBX_Semantic_Segmentation),
which is cloned at runtime.

## Repository layout

```
AI512_Code/
├── Baseline/                       # plain CMX training (cross-entropy only)
│   ├── CMX_PST900.ipynb            # PST900 RGB–Thermal
│   ├── CMX_RGB_IR.ipynb            # RGB + IR urban scene dataset
│   └── CMX_IRDet.ipynb             # ir_det_dataset (pseudo-masks from YOLO boxes)
└── Complementary_masking/          # CMX + CRM (our improvement)
    ├── PST900_Improved.ipynb
    └── RGB_IR_Improved.ipynb
```

## Datasets

| | PST900 | RGB + IR | ir_det_dataset |
|---|---|---|---|
| Modal-X | Thermal (1-ch, replicated to 3-ch) | Infrared (3-ch PNG) | Far-infrared (1-ch) |
| Classes | 5 | 15 | 10 (background + 9 objects) |
| Native size | 360×640 | 600×800 | 480×640 |
| Train / test | 597 / 288 | 1220 / 281 | 80 / 20 random split (seed 42) |
| Labels | 0-indexed, 0 = background | 0–14 valid, 240–255 = ignore | pseudo-masks rasterized from YOLO boxes |
| File in My Drive | `PST900_RGBT_Dataset.zip` | `train.zip`, `test.zip` | `ir_det_dataset.tar.gz` (or the extracted folder) |

### Download links

| Dataset | Download | Files to put in My Drive |
|---|---|---|
| PST900 | [Google Drive](https://drive.google.com/file/d/1hZeM-MvdUC_Btyok7mdF00RV-InbAadm/view?usp=drive_open) ([project page](https://github.com/ShreyasSkandanS/pst900_thermal_rgb)) | `PST900_RGBT_Dataset.zip` |
| RGB + IR | [Google Drive folder](https://drive.google.com/drive/folders/1T_jVi80tjgyHTQDpn-TjfySyW4CK1LlF) | `train.zip`, `test.zip` |
| ir_det_dataset | [MIL multispectral project page](https://www.mi.t.u-tokyo.ac.jp/static/projects/mil_multispectral/) | `ir_det_dataset.tar.gz` |

## Method: Complementary Random Masking + Self-Distillation

Adapted from *"Complementary Random Masking for RGB-T Semantic Segmentation"*
(Shin, Lee, Kweon, 2023 — [arXiv:2303.17386](https://arxiv.org/abs/2303.17386)).
Each training step runs CMX on several views of the same image pair:

1. **Clean view (teacher):** full RGB + X with plain cross-entropy, exactly as in the baseline.
2. **Complementary-masked view:** 32×32 patches with a 50% mask ratio, using the
   `rand_comp` strategy. RGB is masked with *M* and X with *1−M*, or one modality is
   kept clean while the other is masked. Trained with CE plus KL distillation to the
   clean view (*L_SDC*).
3. **Single-modality views:** RGB-only (X zeroed) and X-only (RGB zeroed), each with
   CE plus distillation to the clean view (*L_MWS* + *L_SDN*).

All loss weights are 1.0. Masked and single-modality passes use frozen BatchNorm
statistics. The CMX architecture is unchanged, and inference is the same as the
baseline. A training step costs about 4 forward/backward passes instead of 1.

## Results (10 epochs, mIoU %)

"RGB drop" means RGB is zeroed and only the thermal/IR input remains.
"THR/IR drop" means the thermal/IR input is zeroed and only RGB remains.

**PST900**

| Method | RGB-T | RGB drop | THR drop | Avg drop |
|---|---|---|---|---|
| Baseline | **58.0** | 19.4 (−38.5) | 53.7 (−4.3) | −21.4 |
| CRM (ours) | 56.1 | **30.1** (−26.0) | **54.5** (−1.6) | **−13.8** |

**RGB + IR**

| Method | RGB-T | RGB drop | IR drop | Avg drop |
|---|---|---|---|---|
| Baseline | **47.4** | 33.6 (−13.8) | 41.3 (−6.1) | −10.0 |
| CRM (ours) | 46.0 | **42.1** (−3.9) | **43.2** (−2.8) | **−3.4** |

CRM gives up about 1–2 mIoU when both modalities are present, and in exchange it is
much more robust when either modality is missing. Per-class IoU tables are printed
by Cell 10 of each improved notebook.

## How to run

1. Open a notebook in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Download the dataset from the [links above](#download-links) and upload the file(s)
   to the root of **My Drive**.
3. In **Cell 3**, check the paths and hyper-parameters (`EPOCHS`, `BATCH_SIZE`,
   `RESUME_CHECKPOINT`, and so on).
4. Run all cells in order. Each notebook will:
   - clone the CMX repo, install dependencies and apply a Python 3.10+ patch,
   - extract the dataset into the flat layout CMX expects,
   - download the MiT-B2 ImageNet backbone (or use `BACKBONE_PATH` if it is set),
   - train and save checkpoints to Google Drive.

### Order for the improved notebooks

The improved notebooks compare against a baseline that has already been trained, so
run them in this order:

1. Run the matching **Baseline** notebook. It writes checkpoints to
   `cmx_pst900_checkpoints/` or `cmx_mfnet_checkpoints/` in My Drive.
2. Run the **Improved** notebook with `USE_NOVELTY = True`. It saves to a separate
   `*_novel/` folder and never overwrites the baseline.
3. **Cell 10** loads both `epoch-10.pth` checkpoints and prints the
   modality-dropout robustness table.

Set `USE_NOVELTY = False` to retrain a plain-CE baseline into a `*_rerun/` folder instead.

## Default training settings

| Setting | Value |
|---|---|
| Epochs | 10 |
| Batch size | 2 (3 for IRDet) |
| Training crop | 360×640 (PST900), 360×480 (RGB + IR, IRDet) |
| Checkpoint every | 5 epochs (10 for IRDet) |
| CRM mask patch / ratio | 32 px / 0.5, `rand_comp` |
| Distillation temperature | 1.0 |
