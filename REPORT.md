# EEC174AY Project B2 Report: ECG Arrhythmia Classification and Lung CT Segmentation

**Group members:** Pat Feungtaweechoke, Avantika Varma

---

## Introduction

This project covers two medical deep-learning tasks. In **Phase 1** we trained a 1D convolutional network (ECG-Net) to classify single heartbeats from the MIT-BIH arrhythmia dataset into five classes. In **Phase 2** we trained a U-Net with a pretrained ResNet34 encoder to segment the lungs in 2D CT slices, then used the predicted masks to measure lung area and density.

Each phase was done in two rounds (versions 1 and 2). The first round (v1) was implemented by *Claude Code*. After that, we improved the model performance by studying the v1 results, identifying the main weakness, and making a second round (v2) that targeted it.

| | Phase 1: ECG-Net | Phase 2: U-Net |
|---|---|---|
| Main metric | Test accuracy / macro F1 | Mean validation Dice |
| v1 result (AI-assisted) | 93.08% / 0.755 | 0.9885 (52 correctly labeled slices) |
| v2 result (our code revision) | **96.13% / 0.830** | **0.9900** (52 correctly labeled slices) |
| Main weakness found in v1 | Normal beats predicted as rare classes (low precision on S and F) | 3 mislabeled masks; slow convergence |
| What fixed it in v2 | Validation split and partial resampling | Removing bad labels, 3-window input, augmentation, higher decoder learning rate |

*Table 1. Summary of both phases.*

---

## 1. Workflow and Contributions

We split the project by phase: **Avantika** owned Phase 1 (ECG) and **Pat** owned Phase 2 (lung CT). Both phases followed the seven steps in Figure 1.

![Project workflow](figures/fig_workflow.png)

*Figure 1. Project workflow. Each row shows who did each step; dashed arrows are hand-offs between people.*

Claude Code wrote the v1 notebooks, leaving a "TO IMPROVE" note wherever it lacked the insight to tune the model. Each of us ran our own phase on a CPU with a fixed seed (42), and the v1 results were recorded as a baseline. We then studied those results to find the single biggest weakness, changed the code to target it while keeping everything else the same, and re-ran the notebook so that v1 and v2 could be compared on the same data.

| Task | Contributor | AI usage |
|---|---|---|
| Phase 1: analysis and v2 revision | Avantika Varma | First draft (v1) only |
| Phase 2: analysis and v2 revision | Pat Feungtaweechoke | First draft (v1) only |
| Report | Avantika and Pat | v1 results   and figures/diagrams |

*Table 2. Contributions.*

**Prompt used for v1:** *"Generate the code for B2_Phase1.ipynb and B2_Phase2.ipynb. After we run this code, record the results and the model performance in REPORT.md, which we will compare with our code revision later. If you don't have enough context or insight to maximize the model performance, just leave the code and mark comments # with a message 'TO IMPROVE'."*

**Prompt used for flow charts/diagrams**: *"Generate make_figures.py to create the project workflow diagram (based on the Workflow and Contributions section in the report), the code flow chart (based on the steps written in the report), filter layers we coded in phase 1, and the result comparison between v1&v2 for both phases1&2."*

---

## 2. Phase 1: ECG Arrhythmia Classification

### 2.1 Problem and data

Each sample is one heartbeat: 187 values sampled at 125 Hz and normalized to the range 0 to 1, labeled Normal (N), Supraventricular (S), Ventricular (V), Fusion (F) or Unknown (Q). The data is heavily imbalanced: 72,471 of the 87,554 training beats (83%) are normal, and Fusion has only 641. The test set (21,892 beats) has the same imbalance, so a model that always answered "Normal" would already score 83% accuracy. We therefore also report **macro F1**, the plain average of the five per-class F1 scores, in which a rare class counts as much as the normal class.

### 2.2 How the code works

![Phase 1 data pipeline](figures/fig_p1_pipeline.png)

*Figure 2. Phase 1 data pipeline (v2). The test file stays untouched until the final evaluation. v1 is the same except that it has no validation split and resamples every class to 20,000 beats.*

**Step 1: split before resampling.** The training file is divided into 80% training and 20% validation, keeping the class proportions the same in both parts. This must happen before resampling: resampling copies beats, and copies of one beat in both parts would make the validation score unrealistically high.

**Step 2: resampling.** Only the training part is resampled. Rare classes are upsampled by drawing extra copies of existing beats at random. In v1 every class was set to 20,000 beats, which meant discarding most normal beats and copying each Fusion beat about 31 times. In v2 all normal beats are kept and the rare classes are only partly upsampled, giving 88,977 beats of which 65% are normal.

**Step 3: augmentation.** Because copied beats are identical, each training beat gets three small random changes: amplitude scaling (×0.9 to ×1.1, as beat height varies between patients), a time shift (up to ±5 samples, as the peak position varies) and Gaussian noise (standard deviation 0.02, as recordings contain sensor noise). We did **not** reverse beats in time, because a backward heartbeat does not occur in real ECGs.

**Step 4: the model.** ECG-Net (Figure 3) follows the layer specification in the assignment. Two convolution blocks learn local waveform patterns such as the sharp QRS spike, and each pooling layer halves the signal length. Three fully connected layers combine these patterns into five class scores. The flattened size (2,880) is calculated automatically with a dummy input, so the model still works if a layer setting changes.

![ECG-Net architecture](figures/fig_ecgnet.png)

*Figure 3. ECG-Net architecture. Box height shows roughly how much data each layer passes on; the numbers below are output sizes (channels × length).*

**Step 5: training and evaluation.** The model trains for 5 epochs with Adam (learning rate 0.001, batch size 128) and cross-entropy loss. The learning rate is multiplied by 0.4 every 2 epochs, so the model takes smaller steps as it nears a good solution. In each epoch, the model predicts every training batch, measures the loss and adjusts its weights, and is then checked on the validation set. Afterwards it predicts every test beat once, and we compute a confusion matrix and the precision, recall and F1 of each class.

### 2.3 Baseline results (v1, Claude Code)

v1 reached **93.08% test accuracy**, well above the 60% target, but a macro F1 of only **0.755**. It found the rare classes well (recall 0.83 for S, 0.96 for V, 0.91 for F, 0.99 for Q), but raised too many **false alarms**: 1,339 normal beats (7.4%) were predicted as arrhythmias, 541 of them as Fusion. Since normal beats outnumber Fusion beats about 110 to 1, those 541 false alarms outnumbered the 147 correctly found Fusion beats, and Fusion precision fell to 0.20 (S: 0.51).

We identified two causes. First, the model was trained on data where each class is 20% of the beats, so it learned that arrhythmias are far more common than they are. Second, downsampling threw away about 52,000 normal beats, so the model saw fewer slightly unusual normal beats. In addition, v1 **used the test set to monitor training**, and its test loss jumped between epochs (0.32, 0.37, 0.21, 0.32, 0.20), so the final score depended on where training happened to stop.

### 2.4 Our improvements (v2)

We changed **only the data pipeline**, so any difference in results comes from the data:

1. **Validation split** (Step 1). Training is monitored on 17,511 validation beats with the real class mix; the test set is used once, at the end.
2. **Partial resampling** (Step 2). All 57,977 normal training beats are kept, and the rare classes are upsampled to S 8,000, V 10,000, F 3,000 and Q 10,000. Fusion beats are now copied about 6 times instead of 31.

### 2.5 Results and discussion

![Per-class precision, recall and F1, v1 vs v2](figures/fig_p1_results.png)

*Figure 4. Per-class test results, v1 (blue) and v2 (orange). Labels show the v2 value.*

| | v1 | v2 |
|---|---|---|
| Test accuracy | 93.08% | **96.13%** |
| Macro F1 | 0.755 | **0.830** |
| Normal beats predicted as an arrhythmia | 1,339 (7.4%) | **578 (3.2%)** |
| Normal beats predicted as Fusion | 541 | **120** |

*Table 3. Overall test results. Full confusion matrices are in Appendix A.*

**The change fixed the main weakness.** False alarms from normal beats fell by more than half, so Fusion precision more than doubled (0.20 to 0.46) and S precision rose from 0.51 to 0.70 (Figure 4). Macro F1 rose by 0.074 and accuracy by 3 points; because both rose together, the gain does not just come from favoring the majority class. Validation loss also fell steadily until epoch 4, unlike v1's jumping test loss.

**There is a trade-off in recall.** The model now treats arrhythmias as rarer, so it misses more of them: S recall fell from 0.83 to 0.77 and F recall from 0.91 to 0.80. The main remaining confusions are S predicted as N (17% of S beats) and F predicted as V (15% of F beats), pairs that also look alike to a cardiologist. Since a missed arrhythmia can be worse than a false alarm, the right balance depends on the use case; a separate decision threshold per class, tuned on the validation set, could shift it without retraining.

**Next steps:** keep the epoch with the best validation score (epoch 4) instead of the last one and choose it by macro F1 rather than accuracy; try a class-weighted loss instead of copying beats; and apply new random augmentations every epoch instead of once.

---

## 3. Phase 2: Lung CT Segmentation

### 3.1 Problem and data

The dataset has 267 2D CT slices with hand-drawn lung masks, plus a table (`lung_stats.csv`) giving each slice's lung area, lung fraction of the image, and mean, 5th-percentile and 95th-percentile density inside the lung. Density is in Hounsfield Units (HU): air is −1000 HU, water 0 HU, and healthy lung roughly −900 to −500 HU. The goal is to predict the lung mask, then check how closely the statistics from the predicted mask match the table. We split the slices 80/20 at random with a fixed seed (213 training, 54 validation); all results below are on validation slices.

### 3.2 How the code works

![Phase 2 pipeline](figures/fig_p2_pipeline.png)

*Figure 5. Phase 2 pipeline (v2). The top row turns a CT slice into a lung probability for each pixel; the bottom row turns that into a mask and compares its statistics with the table.*

**Step 1: turning HU values into an image.** The slices are 32-bit integers in HU, which the template's image loading could not handle, and the pretrained encoder expects RGB images. We therefore apply a *window*: values inside an HU range are stretched to 0–255 and values outside it are clipped. v1 copied one lung window (−1000 to 400 HU) into all three channels. In v2 each channel gets a different window: red shows the overall lung (−1000 to 400), green shows soft tissue such as the chest wall and vessels at the lung border (−160 to 240), and blue shows contrast inside the lung (−1000 to −400).

**Step 2: augmentation (training only, v2).** Each training slice is randomly rotated (±10°), shifted (±5%) and zoomed (0.9 to 1.1×), with the same values applied to its mask so the two stay aligned. We did not mirror slices, because the heart is on the left side of the chest.

**Step 3: resizing and normalizing.** Slices are resized to 512 × 512 and normalized with ImageNet statistics, as the pretrained encoder expects. Masks are resized with nearest-neighbor interpolation so every pixel stays exactly 0 or 1.

**Step 4: the model.** In a U-Net, the *encoder* (ResNet34, pretrained on ImageNet) repeatedly shrinks the image while learning what is in it, and the *decoder* enlarges it back and decides for every pixel whether it is lung. Skip connections pass fine detail from encoder to decoder, which keeps the lung boundary sharp.

**Step 5: training.** The loss adds *binary cross-entropy*, which checks each pixel and gives a steady learning signal, to *Dice loss*, which measures overall overlap and is therefore not dominated by the background (about 70% of each image). Overlap is reported as

$$\text{Dice} = \frac{2 \times \text{overlapping lung pixels}}{\text{predicted lung pixels} + \text{true lung pixels}}$$

where 1 is a perfect match. After training we keep the weights from the epoch with the best validation Dice.

**Step 6: from probability to mask (v2).** Pixels with a lung probability above 0.5 are marked as lung, and any blob smaller than 5% of the largest blob is removed, since in the ground truth the smaller lung is always at least 26% of the larger one. Holes are not filled, because 116 of the 267 true masks contain holes.

**Step 7: statistics.** For each mask we count the lung pixels and calculate the mean, 5th- and 95th-percentile of the **original** HU values inside it. Statistics from the true masks match the table exactly for all 267 slices, so any difference in the predicted statistics comes from the segmentation alone.

### 3.3 Baseline results (v1, Claude Code)

Validation Dice rose from 0.920 after epoch 1 to **0.974** after epoch 10, and validation loss was still falling, so the model had not finished learning (each epoch took about 4.6 minutes on a CPU). Almost every slice scored 0.975–0.995, but two scored far lower: `ID_0254_Z_0075` (0.49) and `ID_0134_Z_0137` (0.69). On inspection, the model was right and the **labels were wrong**: their masks mark the air outside the body, inside the scanner's circular field of view, as lung, while the model outlined the real lungs. A third mask with the same error, `ID_0052_Z_0108`, was in the training set. Without the two bad validation slices, v1's mean Dice was **0.9885**.

Among the statistics, area and mean HU were accurate (median errors 1.0% and 0.6%) and the 5th percentile was almost exact. The **95th percentile was the weakest** (median error 12.1%) and was usually too high, suggesting the model included dense pixels at the lung edge.

### 3.4 Our improvements (v2)

The architecture, loss, schedule, epochs and validation split are unchanged, so v1 and v2 are evaluated on the same 54 slices.

1. **Clean labels.** The mislabeled training slice was removed (212 training slices). The two mislabeled validation slices were kept for comparability, but every metric is also reported on the 52 correct ones, and the best epoch is chosen on those.
2. **Three-window input** (Step 1), giving the network more information about the lung boundary.
3. **Augmentation** (Step 2), so the network relies less on memorizing 212 slices.
4. **Separate learning rates.** The pretrained encoder keeps 0.0001, while the new decoder uses 0.001, letting it learn quickly without disturbing the encoder (AdamW, weight decay 0.0001).
5. **Small-blob removal** (Step 6).

### 3.5 Results and discussion

![U-Net results, v1 vs v2](figures/fig_p2_results.png)

*Figure 6. Left: validation Dice per epoch (dotted line = v1's final score). Right: median error of each statistic over all 54 validation slices.*

| | v1 | v2 |
|---|---|---|
| Mean Dice, all 54 slices | 0.9738 | **0.9753** |
| Mean Dice, 52 correctly labeled slices | 0.9885 | **0.9900** |
| Worst correctly labeled slice (`ID_0243_Z_0056`) | 0.9749 | **0.9784** |
| First epoch reaching v1's final score | 10 | **5** |

*Table 4. Segmentation overlap, v1 and v2 (same validation slices).*

| Statistic (52 correctly labeled slices) | Mean error | Median error | Largest error | Correlation |
|---|---|---|---|---|
| Lung area / fraction | 0.84% | 0.76% | 2.6% | 0.9993 |
| Mean HU | 0.62% | 0.40% | 2.8% | 0.994 |
| 95th percentile HU | **14.4%** | **7.7%** | **108.9%** | 0.918 |
| 5th percentile HU | 0.02% | 0.00% | 0.14% | 0.9999 |

*Table 5. Error of the v2 predicted statistics compared with the table.*

**Faster learning was the clearest gain.** v2 reached a Dice of 0.969 after one epoch and passed v1's final score at epoch 5 (Figure 6), most likely because of the higher decoder learning rate. **Accuracy improved slightly but consistently**: 43 of the 52 correctly labeled slices improved, and none dropped by more than 0.0023. v1 was already near the best possible score, so there was little room left. **The edge-sensitive statistics improved the most**: the median 95th-percentile error fell from 12.1% to 8.0%, and its errors are now spread on both sides instead of mostly too high. Small-blob removal made no measurable difference (0.9900 with, 0.9901 without), because the model produced almost no stray blobs. After epoch 5, training loss kept falling while validation loss stayed at about 0.11, a sign of mild overfitting; this is why the best epoch (8) is kept rather than the last.

**Next steps:** a loss focused on the lung edge to improve the 95th percentile; repairing the three bad masks instead of removing them; and a patient-level split, since slices from one patient may currently appear in both training and validation.

### 3.6 Answers to the Section 2.4 questions

**How close are the predictions to the ground truth?** Very close. On the 52 correctly labeled validation slices, the mean Dice is **0.990** (worst slice 0.978), the predicted lung area is within 0.84% of the table on average (2.6% at most), and the mean HU is within 0.62%. Over all 54 slices the mean Dice is 0.975, but this drop comes entirely from the two mislabeled slices, where the model outlines the real lungs and the table values are wrong.

**Are there significant differences for specific metrics?** Only for the **95th percentile HU** (Table 5).

- **Lung area and volume fraction** count mask pixels directly, but the mistakes are only a thin band along the lung edge, so the difference stays under 1% on a typical slice.
- **Mean HU** averages tens of thousands of pixels, so a few hundred wrong edge pixels barely change it (0.6% is about 4 HU).
- **5th percentile HU** is practically identical: the darkest, air-filled pixels are in the middle of each lung, and both masks contain them.
- **95th percentile HU** has a median error of 7.7% and a maximum of 109%. The brightest 5% of lung pixels are vessels and tissue at the lung edge, exactly where the predicted and true boundaries disagree, so a few hundred of them move the value by tens of HU. The percentage is also inflated because these values are close to 0 HU (about −500 to −30 HU). In the worst case, the table gives about −155 HU and the prediction about −330 HU.

**Reflection.** The hardest correctly labeled slices (`ID_0243_Z_0056`, `ID_0197_Z_0123`, `ID_0101_Z_0196`, `ID_0264_Z_0080`; Dice 0.978–0.983) have a small lung area (12–25% of the image), so edge errors are a larger share of the total, and denser lung tissue than usual (mean −504 to −613 HU versus −650 to −725 HU), which points to slices near the lung base or with abnormal tissue, where the edge has less contrast. The biggest problem in the data was label noise: 3 of the 267 masks include the air outside the body. For lung area, volume fraction and mean density, the model is accurate enough for automatic use (within 3% on every correctly labeled slice); the 95th percentile would need tighter boundaries before it could be used, for example, to flag dense regions.

---

## 4. Conclusion

In both phases, the largest improvement came from fixing the **data** rather than the model. For ECG classification, keeping all normal beats and only partly upsampling rare classes gave the model a realistic sense of how common each class is, cutting false alarms by more than half and raising macro F1 from 0.755 to 0.830. For lung segmentation, inspecting the worst predictions revealed mislabeled masks that would otherwise have looked like model errors; removing them, together with a richer input and a faster-learning decoder, gave a slightly more accurate model (Dice 0.990) in half the epochs. Both phases also showed that a single headline number can mislead: 93% accuracy hid a Fusion F1 of 0.33, and a 0.974 mean Dice hid that the largest remaining errors were in the labels.

---
