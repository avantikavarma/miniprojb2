# Project B2: What Was Implemented

This file covers the first version of every TODO in `B2_Phase1.ipynb` and `B2_Phase2.ipynb`: the model and strategy chosen for each task, the fixes made to the templates, and where the code can still improve. Each place with room to improve is marked in the notebook with a `# TO IMPROVE:` comment. Search for `TO IMPROVE` to find them (6 in each notebook).

> **Status:** both notebooks were run once, **on CPU** (`Using device: cpu` in both), with seed 42. The results from that run are recorded under **Results** in each phase. Phase 1 trained in 103 s. Phase 2 took about 46 min (≈278 s per epoch).
>
> **Headline:** ECG-Net reached **93.08% test accuracy** but only **0.755 macro F1**. The U-Net reached a **0.9738 mean validation Dice** (0.983 without one mislabeled image).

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

### Results (Phase 1)

Data: the training set was 100,000 beats after resampling (20,000 per class). The test set was 21,892 beats with the original imbalance: 18,118 N, 556 S, 1,448 V, 162 F and 1,608 Q.

**Training log** (lr is the value used during that epoch)

| Epoch | lr | Train loss | Train acc | Test loss | Test acc | Time |
|---|---|---|---|---|---|---|
| 1 | 1.0e-3 | 0.3842 | 86.02% | 0.3230 | 87.91% | 17.2 s |
| 2 | 1.0e-3 | 0.2201 | 92.12% | 0.3734 | 85.66% | 20.0 s |
| 3 | 4.0e-4 | 0.1475 | 94.82% | 0.2102 | 92.47% | 21.5 s |
| 4 | 4.0e-4 | 0.1272 | 95.56% | 0.3192 | 88.98% | 18.9 s |
| 5 | 1.6e-4 | 0.1023 | 96.48% | 0.1952 | **93.08%** | 18.6 s |

**Per-class test metrics**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal (N) | 0.9947 | 0.9261 | 0.9592 | 18,118 |
| Supraventricular (S) | 0.5144 | 0.8345 | 0.6365 | 556 |
| Ventricular (V) | 0.8064 | 0.9634 | 0.8779 | 1,448 |
| Fusion (F) | 0.2033 | 0.9074 | **0.3322** | 162 |
| Unknown (Q) | 0.9538 | 0.9894 | 0.9713 | 1,608 |
| **Macro avg** | 0.6945 | 0.9242 | **0.7554** | |
| Weighted avg | 0.9612 | 0.9308 | 0.9418 | |

**Confusion matrix (counts, rows = true class)**

| True \ Pred | N | S | V | F | Q |
|---|---|---|---|---|---|
| N | **16,779** | 428 | 302 | 541 | 68 |
| S | 63 | **464** | 17 | 9 | 3 |
| V | 17 | 6 | **1,395** | 24 | 6 |
| F | 1 | 2 | 12 | **147** | 0 |
| Q | 9 | 2 | 4 | 2 | **1,591** |

**What the results show**

- **The 60% target is easily met**, with 93.08% test accuracy. Accuracy is still flattering here because 83% of the test set is normal beats.
- **The model finds minority classes well but raises too many false alarms.** Recall is high for every minority class (S 0.83, V 0.96, F 0.91, Q 0.99), but precision is low for S (0.51) and F (0.20). The false positives come almost entirely from **normal beats**: 1,339 of 18,118 (7.4%) are misclassified, including 541 as Fusion, 428 as S and 302 as V. Because normal beats outnumber Fusion beats about 110 to 1, even 3% of normals mislabeled as F (541) swamps the 147 true Fusion hits.
- **Likely cause:** the training data is balanced (20% per class), but real data is 83% normal, so the model has learned that minority classes are far more common than they are. Downsampling also discarded about 52k normal beats, so the model saw less of the variety within normal beats.
- **Unstable test curve:** test loss goes 0.32 → 0.37 → 0.21 → 0.32 → 0.20 while train loss falls steadily, so the epoch-5 score partly depends on where training happened to stop. There's a gap of about 3.4 points between train accuracy (96.5%) and test accuracy (93.1%).
- **Biggest true-class confusions:** S → N (63 beats, 11% of S) and F → V (12 beats, 7% of F). Both are clinically similar pairs.

### TO IMPROVE (Phase 1)

> **Priority from the results:** the main weakness is **precision on S and F, driven by normal beats predicted as minority classes**. Items 1 and 6 target it directly: keep more normal beats, or correct the class prior or decision threshold at inference. Item 4, adding a validation set, is needed to tune those choices without overfitting to the test set.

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

### Results (Phase 2)

Split: 213 training and 54 validation images. ImageNet weights for ResNet34 were downloaded from the Hugging Face Hub.

**Training log**

| Epoch | Train loss | Val loss | Val Dice | Val IoU | Time |
|---|---|---|---|---|---|
| 1 | 0.7719 | 0.6295 | 0.9199 | 0.8580 | 284.5 s |
| 2 | 0.5648 | 0.5311 | 0.9599 | 0.9303 | 287.7 s |
| 3 | 0.4782 | 0.4604 | 0.9656 | 0.9410 | 275.7 s |
| 4 | 0.4107 | 0.3855 | 0.9709 | 0.9513 | 272.5 s |
| 5 | 0.3521 | 0.3566 | 0.9716 | 0.9526 | 274.4 s |
| 6 | 0.3116 | 0.3257 | 0.9716 | 0.9525 | 280.3 s |
| 7 | 0.2833 | 0.3026 | 0.9722 | 0.9537 | 275.1 s |
| 8 | 0.2684 | 0.2940 | 0.9732 | 0.9558 | 274.8 s |
| 9 | 0.2607 | 0.2890 | 0.9735 | 0.9564 | 273.4 s |
| 10 | 0.2594 | 0.2868 | **0.9738** | **0.9569** | 273.3 s |

The best model is from the last epoch. Validation loss and Dice were **still improving at epoch 10**, so the model is not yet fully trained.

**Single random validation image (section 2.3): `ID_0241_Z_0124.tif`, Dice 0.9798**

| | Area (px) | Volume fraction | Mean HU | 95th pct HU | 5th pct HU |
|---|---|---|---|---|---|
| Ground truth (CSV) | 21,716 | 0.0828 | -583.96 | -351.75 | -732.0 |
| Ground-truth mask (computed) | 21,716 | 0.0828 | -583.96 | -351.75 | -732.0 |
| Predicted mask | 22,450 | 0.0856 | -573.31 | -266.45 | -732.0 |
| Error | +734 | +0.0028 | +10.65 | +85.30 | 0.0 |
| Error (%) | 3.38% | 3.38% | 1.82% | **24.25%** | 0.00% |

This slice has the second-smallest lung area in the whole dataset, so a thin band of extra boundary pixels already produces a 3.4% area error.

**Whole validation set (section 2.3.1, 54 images)**: mean Dice 0.9738, worst image `ID_0254_Z_0075.tif` at 0.4943

| Statistic | Mean \|error\| | Median \|error\| | Max \|error\| | Correlation (pred vs CSV) |
|---|---|---|---|---|
| Lung area / volume fraction | 3.18% | **1.00%** | 66.91% | 0.687 |
| Mean HU | 0.97% | 0.62% | 10.78% | 0.969 |
| 95th pct HU | **17.85%** | **12.14%** | 100.63% | 0.880 |
| 5th pct HU | 0.23% | 0.00% | 6.60% | 0.966 |

**What the results show**

- **The segmentation is very accurate.** Almost every validation image scores Dice 0.975–0.995, and the ground-truth-mask statistics match the CSV exactly, so the statistics code itself contributes no error.
- **Two outliers are caused by bad labels, not model failures.** For `ID_0254_Z_0075` and `ID_0134_Z_0137`, the ground-truth masks label the **air outside the patient's body**, inside the scanner's circular field of view, as lung. The CSV row for ID_0254 claims 57% of the image is lung. In both cases the model segments the real lungs (predicted area about 50k px against labeled areas of 150k and 98k px). That produces the two points far below the line in the area scatter, the 66.9% maximum area error and the 0.49 worst Dice. The low area correlation (0.687) comes almost entirely from these two images; every other point lies on the diagonal. **Without ID_0254, mean Dice is about 0.983** (computed from the logged mean). A third mask with the same defect, `ID_0052_Z_0108`, appears to be in the **training** set, where it teaches the model a wrong label.
- **Area and mean HU are reliable.** The median area error is 1.0%, and mean HU is within about 1% (correlation 0.97). The mean averages tens of thousands of pixels, so boundary errors barely move it.
- **The 5th percentile HU is the most robust statistic** (median error 0%). The darkest air-filled pixels are in the middle of the lung, and both masks contain them.
- **The 95th percentile HU is the weakest statistic** (mean error 17.9%, median 12.1%). In the scatter, most points sit **above** the diagonal, meaning the predicted 95th percentile is systematically brighter (less negative) than the ground truth. The model tends to include a few dense boundary pixels (vessels near the hilum, the lung–chest-wall border), and those pixels are exactly what sets the top 5% of HU values. The percentages also exaggerate the gap because these values are close to 0 HU (often −100 to −400), which makes the denominator small. In absolute terms the example image is off by 85 HU.

### TO IMPROVE (Phase 2)

> **Priority from the results:** (a) **fix or exclude the 3 mislabeled masks** (`ID_0052_Z_0108`, `ID_0134_Z_0137`, `ID_0254_Z_0075`). They distort both training and evaluation, and are not a model problem. (b) **Train longer**, since Dice and validation loss were still improving at epoch 10. Use a GPU; CPU takes about 4.6 min per epoch. (c) **Tighten the boundaries** to reduce the 95th-percentile HU bias, through threshold tuning or post-processing (item 6) and a boundary-aware loss (item 5).

0. **Label noise (new, found in this run):** 3 of the 267 masks include air outside the body. Drop them from training and validation, or repair them by keeping only the connected components inside the body. Report metrics both with and without them.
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
