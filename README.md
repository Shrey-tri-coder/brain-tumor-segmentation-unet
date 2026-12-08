# Brain Tumour Segmentation with a 2D U-Net (BraTS 2021)

Pixel-wise **whole-tumour segmentation** of FLAIR MRI with a 4-level U-Net in TensorFlow / Keras, trained on 100 BraTS 2021 patients with a **patient-wise** train / validation / test split, so no slice of a test patient is ever seen in training.

BioX, IIT Bombay · Shreyansh Tripathi

## Results on 10 held-out test patients

Best checkpoint (epoch 14), threshold 0.5, 1,200 test slices, inference on CPU in 107 s.

| Metric | Validation | **Test** |
| --- | --- | --- |
| Per-patient 3D Dice (mean ± std) | 0.840 ± 0.137 | **0.777 ± 0.196** |
| Per-patient 3D IoU (mean ± std) | 0.745 ± 0.172 | **0.671 ± 0.227** |
| Global Dice / IoU (all pixels pooled) | 0.883 / 0.791 | 0.774 / 0.631 |
| Pixel precision / recall | 0.948 / 0.827 | 0.948 / 0.654 |
| Pixel specificity | 0.9992 | 0.9993 |
| Tumour slices detected | 94.3% | 93.0% |
| Empty slices with a false positive | 8.6% | 16.9% |

![Per-patient test Dice](figures/test_dice_per_patient.png)

**Reading the numbers**
- The model **under-segments** rather than over-segments: precision stays at 0.95 while test recall drops to 0.65, so it mostly misses tumour edges.
- Six of ten test patients score above 0.85 Dice. Two patients (01188 at 0.30 and 01210 at 0.61) account for most of the validation-to-test gap.
- A threshold tuned on validation (0.30) raises test Dice only to 0.782 (+0.005), so 0.5 is kept as the headline.

Full numbers, per-patient lists and the threshold sweep: [`results/test_metrics.json`](results/test_metrics.json).

## Method

| Component | Setting |
| --- | --- |
| Data | 100 BraTS 2021 patients, FLAIR modality, axial slices 20–139 (120 per patient) |
| Target | Binary whole-tumour mask (any BraTS label > 0) |
| Preprocessing | Nibabel load → per-slice min–max normalisation → OpenCV resize to 128 × 128 × 1 |
| Split | Patient-wise 80 / 10 / 10, seed 42 |
| Class imbalance | Keep every tumour slice and 15% of tumour-free training slices (val / test keep all) |
| Model | U-Net, encoder 64 → 128 → 256, 512-filter bottleneck, skip connections, 1 × 1 sigmoid output |
| Loss | BCE + Dice, Adam lr 1e-4, batch 16 |
| Callbacks | Early stopping on val Dice (restores best weights), LR halved after 5 flat epochs, resumable checkpoints |
| Hardware | CPU only; 22 epochs in 32.2 h |

## What went wrong, and how it was fixed

1. **Dice-loss collapse.** With pure Dice loss the model predicted "no tumour" everywhere within the first epoch, at both lr 1e-3 and 1e-4 (train Dice 0.001–0.01, see `results/experiments/collapsed_*`). Adding a BCE term keeps gradients alive when predictions are near zero, and training then proceeded normally.
2. **Divergence at epoch 15.** Validation Dice climbed from 0.48 to 0.655 by epoch 14, then the loss jumped and never recovered (likely because there is no gradient clipping or batch normalisation). Early stopping kept the epoch-14 weights, which are the model evaluated above.

![Training curves](figures/training_curves_100_patients.png)

The training-time "validation Dice 0.655" is Keras' per-batch soft Dice; the test table uses hard (thresholded) per-patient 3D Dice, which is why the numbers differ.

## A cautionary control experiment

A single-patient run (BraTS2021_00495, slices split randomly) reached **test Dice 0.961**. That number is not meaningful: neighbouring slices of the same brain end up in train and test, which is exactly the leakage the patient-wise split above prevents. It is kept in `results/experiments/single_patient/` as a reminder.

![Single-patient predictions](figures/single_patient_predictions.png)

## Run it

```bash
pip install -r requirements.txt
# DATA_DIR must contain BraTS2021_xxxxx/ folders, each with *_flair.nii.gz and *_seg.nii.gz
DATA_DIR=/path/to/BraTS2021 OUTPUT_DIR=outputs LOSS=bce_dice LR=1e-4 python train_unet.py

# evaluate the released weights (or your checkpoint with --model) on the held-out patients
DATA_DIR=/path/to/BraTS2021 python evaluate.py
```

`weights/unet_best_epoch14.weights.h5` (28 MB) holds the trained epoch-14 weights evaluated above; `evaluate.py` loads them into `build_unet()` and reproduces `results/test_metrics.json` and the per-patient figure.

Other settings (`EPOCHS`, `BATCH_SIZE`, `PATIENCE`, `EMPTY_KEEP_FRAC`) are read from environment variables. Training resumes from the last checkpoint if interrupted.

**Data.** BraTS 2021 MRI is not included: its data-use agreement does not allow redistribution. Request it from the [RSNA-ASNR-MICCAI BraTS 2021 challenge](https://www.synapse.org/brats2021).

## Repository layout

```
train_unet.py                 data pipeline, U-Net, training, test evaluation
evaluate.py                   held-out val/test metrics, threshold tuned on val, per-patient figure
weights/                      trained U-Net weights (best epoch 14)
results/test_metrics.json     final validation and test metrics
results/training_log.csv      100-patient training log (per epoch)
results/experiments/          collapsed Dice-loss runs, 1-epoch baseline, single-patient control
figures/                      training curves, per-patient test Dice, sample predictions
docs/training_report.pdf      training write-up (written before the test evaluation above)
```

## References

- Ronneberger, Fischer & Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- Baid et al. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* arXiv:2107.02314.
