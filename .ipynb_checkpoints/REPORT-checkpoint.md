# Project B2: What Was Implemented

This file covers the first version of every TODO in `B2_Phase1.ipynb` and `B2_Phase2.ipynb`: the model and strategy chosen for each task, the fixes made to the templates, and where the code can still improve. Each place with room to improve is marked in the notebook with a `# TO IMPROVE:` comment. Search for `TO IMPROVE` to find them (6 in each notebook).

> **Status:** the notebooks have **not been run yet**, so there are no results. This machine has no torch or pandas. Checks done so far: every code cell parses, the augmentation functions were tested with numpy, the ECG-Net flatten size was confirmed by hand (2880), and `calculate_statistics` reproduces `lung_stats.csv` exactly for all 267 images.

---

## Phase 1: ECG arrhythmia classification (1D CNN)

### Pipeline

```
mitbih_train.csv ──► class balance plot ──► resample to 20k/class ──► balance plot
                                                   │
                                                   ▼
                     waveform per class ◄── class_df     augment (scale → shift → noise)
                                                   │
                                                   ▼
mitbih_test.csv (untouched) ──► tensors (N,1,187) ──► DataLoaders ──► ECG-Net ──► train 5 epochs
                                                                                    │
                                              learning curves + confusion matrix + F1 report
```

### Decisions per task

| Task | What was done |
|---|---|
| Setup | Added a `device` variable (GPU if available, otherwise CPU) and a fixed seed of 42. `base_path` now uses the folder that `kagglehub` returns instead of a hardcoded Colab path. |
| 1.2 Imbalance plot | Bar chart of counts next to a pie chart of percentages (`plot_class_balance`, reused after resampling). |
| 1.3 Resampling | `sklearn.utils.resample`: classes 1–4 are **upsampled** with replacement to 20,000 each, and class 0 is **downsampled** from 72,471 to 20,000, so the training set is exactly balanced at 100,000 beats. The test set is not resampled. |
| 1.5 Waveforms | 1×5 subplots with one beat per class, a time axis in seconds (125 Hz) and the class name as each title. |
| 1.7 Augmentation | `add_gaussian_noise` (σ = 0.02, since beats are normalized to [0, 1]), `random_scale` (×0.9–1.1), and `random_shift` (±5 samples with zero fill, no wrap-around). `augment` applies scale, then shift, then noise. Time reversal ("flipping") was **left out on purpose** because a reversed heartbeat isn't a real heartbeat shape. The plot is 2 rows × 5 classes with the original and augmented beats overlaid. |
| 2 Data | All 187 sample columns become a tensor of shape `(N, 1, 187)` for Conv1d. Augmentation is applied **once** to the full training set. Batch size is 128 for training and 512 for test. |
| 2.1 ECG-Net | Built exactly to the spec, with ReLU added after each BatchNorm and after the hidden FC layers. Sequence length: 187 → conv6 → 182 → pool → 91 → conv3 → 89 → pool → 45, so **FC1 input = 64 × 45 = 2880**, computed with a dummy forward pass rather than hardcoded. The output layer is 32 → **5** logits. |
| Training | Adam (lr 1e-3), CrossEntropyLoss, the StepLR scheduler from the template (step 2, γ 0.4), 5 epochs. Each epoch prints the lr, train loss/accuracy, test loss/accuracy and time. |
| 2.2 Evaluation | Learning curves (loss and accuracy, train vs. test). Confusion matrix as both raw counts and row-normalized (recall per class). `classification_report` and macro F1, because the test set is about 83% normal beats and accuracy alone is misleading. |

### TO IMPROVE (Phase 1)

1. **Resampling** (cell 1.3): duplicating beats (641 Fusion beats become 20,000 copies) encourages memorization. Try SMOTE or augmentation-generated beats, or keep all the normal beats and use a class-weighted or focal loss.
2. **Augmentation strength**: σ, the scale range and the shift were picked by eye. Tune them against test macro F1.
3. **Static augmentation**: noise is added once. A custom `Dataset` that augments on the fly gives new variations every epoch, and part of the training data could stay clean.
4. **No validation set**: the test set is used to monitor training. Split a validation set off the *original* training data **before** resampling, so duplicated beats don't leak into it.
5. **Model**: add dropout, more or residual conv blocks, or global average pooling.
6. **Optimization**: lr and batch size, weight decay, label smoothing, more epochs with early stopping, cosine or OneCycle scheduling.

---

## Phase 2: Lung CT segmentation (U-Net / ResNet34)

### Pipeline

```
2d_images/*.tif (int32 HU) ──► clip [-1000, 400] HU ──► 0-255 ──► RGB ──► Resize 512 ──► ImageNet Normalize ─┐
2d_masks/*.tif (0/255)     ──► Resize 512 (nearest) ──► ToTensor (0/1) ─────────────────────────────────────┤
                                                                                                           ▼
                                                     80/20 random split (seed 42) ──► U-Net(ResNet34, ImageNet)
                                                                                                           │
                                       BCE + Dice loss, Adam 1e-4, cosine LR, 10 epochs, keep best val Dice
                                                                                                           │
      predicted mask (sigmoid > 0.5) ──► visualization (CT | GT | pred | overlay) ──► HU statistics vs. CSV
```

### Decisions per task

| Task | What was done |
|---|---|
| Paths | The Colab drive mount is commented out. `DATA_ROOT = 'Lung_CT-20261105T215716Z-1-001/Lung_CT'` (relative to the notebook), with the Drive path left as a commented alternative. Also defines `csv_path`. |
| 1.1 Dataset | **Key fix:** the slices are 32-bit integer Hounsfield Unit images, which the template's `ToTensor` + 3-channel `Normalize` can't handle. Each slice is clipped to a lung window of **[-1000, 400] HU**, scaled to 0–255 and converted to 3-channel RGB. `__init__` builds a sorted file list and checks that every image has a mask, `__len__` was added, and masks are thresholded to strictly 0/1. Helpers `load_ct` (raw HU), `ct_to_rgb` and `load_mask` are reused everywhere. |
| Transforms | Same as the template, but the mask resize uses `InterpolationMode.NEAREST` (avoids the PIL-constant deprecation warning). No augmentation yet. |
| Split | 80/20 with `random_split` and a seeded generator, giving 213 training and 54 validation images. `val_files` keeps the validation filenames so all later visualizations and statistics use **unseen** images. `num_workers=0` so the notebook-defined Dataset works on Windows. |
| 1.3 Visualization | 4 random slices (lung window) above their masks, with the lung fraction shown in each title. |
| 2.1.1 | Fixed the template's leading space before `import`, which caused an `IndentationError`. |
| 2.1.2 Training | `smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)`. The loss is **BCEWithLogits + Dice**: BCE gives stable per-pixel gradients and Dice keeps the background, about 70% of each image, from dominating. Adam lr 1e-4, CosineAnnealingLR, **10 epochs**. Each epoch prints train loss, val loss, val Dice, val IoU and time. The weights with the **best validation Dice** are restored at the end. Learning curves are plotted. |
| 2.2 Prediction view | `visualize_random_prediction` picks a random validation image and shows 4 panels: CT scan, ground-truth mask, predicted mask, and an overlay (prediction in red, ground-truth outline in green), with Dice in the title. `predict_mask` resizes the prediction back to the original resolution when needed. |
| 2.3 Statistics | `calculate_statistics` counts the mask pixels (area and fraction) and computes the mean, 95th and 5th percentile of the **raw HU** values inside the mask. An empty mask returns NaN for the HU statistics. It was verified to match the CSV **exactly** on all 267 ground-truth masks. `visualize_stats` returns a table with rows for CSV ground truth, computed ground-truth mask, predicted mask, prediction error and prediction error %, plus the Dice. The notebook's call to the misnamed `visualize_and_calculate_statistics` was changed to `visualize_stats`. |
| 2.3.1 (added) | Runs the same comparison on **all validation images**: mean, median and max absolute % error and correlation for each statistic, plus a predicted-vs-ground-truth scatter for each metric. This gives the 2.4 answers more support than a single random image. |
| 2.4 Answers | A **draft** that explains why each metric reacts differently to segmentation errors. The `[ ]` placeholders need the numbers from your run. |

### TO IMPROVE (Phase 2)

1. **Input windowing**: tune the HU window, or use 3 *different* windows (lung, mediastinum, bone) as the 3 channels.
2. **Augmentation**: none yet. Geometric augmentations must be applied to the image and mask together, using `torchvision.transforms.v2` with `tv_tensors.Mask` or albumentations.
3. **Split**: a random slice-level split may leak slices from the same patient into both sets. Use a patient-level split or k-fold cross-validation.
4. **Speed**: `num_workers > 0` on Linux or Colab, and mixed precision.
5. **Loss and optimization**: Dice only, Focal + Dice, or Lovász loss; lr tuning; longer training; freeze the encoder for the first epochs, then unfreeze.
6. **Post-processing**: tune the 0.5 threshold on the validation set, keep the two largest connected components and fill holes.

---

## Running notes

- Phase 1 downloads its data with `kagglehub`. Phase 2 expects the notebook to run from the repo root so the relative `DATA_ROOT` resolves. On Colab, switch to the Drive path in the paths cell.
- Phase 2 needs `segmentation-models-pytorch` (`pip install segmentation-models-pytorch`).
- Both notebooks use a GPU automatically when one is available, and seeds are fixed at 42.
- For the report, the README asks for explanations, a diagram or flowchart and results, **not source code**. The pipelines above can serve as starting points for the diagrams.
