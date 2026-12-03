import os
import csv
import json
import time
import numpy as np
import nibabel as nib
import cv2
import matplotlib
matplotlib.use("Agg")  # save figures to disk without opening windows
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K


# Global configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.getenv("DATA_DIR", BASE_DIR)
OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(BASE_DIR, "outputs"))
MODALITY = "flair"
IMG_SIZE = 128
SLICE_START = 20
SLICE_END = 140
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
EPOCHS = int(os.getenv("EPOCHS", "150"))
PATIENCE = int(os.getenv("PATIENCE", "10"))          # early stopping
LR_PATIENCE = int(os.getenv("LR_PATIENCE", "5"))     # ReduceLROnPlateau
LEARNING_RATE = float(os.getenv("LR", "1e-3"))
LOSS = os.getenv("LOSS", "dice")  # "dice" or "bce_dice" (BCE term keeps gradients alive if predictions collapse to 0)
EMPTY_KEEP_FRAC = float(os.getenv("EMPTY_KEEP_FRAC", "0.15"))  # share of tumour-free train slices kept
VAL_FRAC = 0.1
TEST_FRAC = 0.1
THRESHOLD = 0.5
N_EXAMPLES = 6
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# Device selection
def setup_device():
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)  # allocate GPU memory as needed
    device = f"GPU ({', '.join(g.name for g in gpus)})" if gpus else "CPU (no GPU found)"
    print(f"Using device: {device}")
    return device


# Utility functions
def normalize(img):
    img = img.astype(np.float32)
    img -= img.min()
    if img.max() != 0:
        img /= img.max()
    return img


def load_nifti(path):
    return nib.load(path).get_fdata()


# Convert volume to slices
def extract_slices(volume, mask):
    images, masks = [], []

    depth = volume.shape[2]
    start = min(SLICE_START, depth - 1)
    end = min(SLICE_END, depth)

    for i in range(start, end):
        img_slice = volume[:, :, i]
        mask_slice = mask[:, :, i]

        img_slice = normalize(img_slice)
        img_slice = cv2.resize(img_slice, (IMG_SIZE, IMG_SIZE))

        mask_slice = cv2.resize(mask_slice, (IMG_SIZE, IMG_SIZE))
        mask_slice = (mask_slice > 0).astype(np.float32)

        images.append(img_slice)
        masks.append(mask_slice)

    return images, masks


# Dataset preparation: keep slices grouped by patient so splits never share a patient
def load_patients(data_dir):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    patients = {}
    for patient in sorted(os.listdir(data_dir)):
        patient_path = os.path.join(data_dir, patient)
        if not os.path.isdir(patient_path):
            continue

        img_path = os.path.join(patient_path, f"{patient}_{MODALITY}.nii.gz")
        mask_path = os.path.join(patient_path, f"{patient}_seg.nii.gz")
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue

        imgs, masks = extract_slices(load_nifti(img_path), load_nifti(mask_path))
        patients[patient] = (
            np.array(imgs)[..., np.newaxis],
            np.array(masks)[..., np.newaxis],
        )

    print(f"Found {len(patients)} patients with {MODALITY} + seg files")
    if len(patients) < 3:
        raise ValueError(
            f"A patient-wise train/val/test split needs at least 3 patients, "
            f"found {len(patients)} in {data_dir}. Add more BraTS patient folders."
        )
    return patients


def split_patients(patient_ids):
    # Shuffle patients with a fixed seed, then cut 80/10/10 (at least 1 patient in val and test)
    ids = list(np.random.default_rng(SEED).permutation(patient_ids))
    n_test = max(1, round(len(ids) * TEST_FRAC))
    n_val = max(1, round(len(ids) * VAL_FRAC))
    return ids[n_test + n_val:], ids[n_test:n_test + n_val], ids[:n_test]


def stack_split(patients, ids):
    X = np.concatenate([patients[p][0] for p in ids])
    Y = np.concatenate([patients[p][1] for p in ids])
    pid = np.concatenate([[p] * len(patients[p][0]) for p in ids])
    return X, Y, pid


def has_tumour(Y):
    return Y.reshape(len(Y), -1).sum(axis=1) > 0


def drop_empty_slices(X, Y, keep_frac):
    # Keep every tumour slice and a random fraction of empty ones
    keep = has_tumour(Y) | (np.random.default_rng(SEED).random(len(Y)) < keep_frac)
    return X[keep], Y[keep]


# Metrics
def dice_coef(y_true, y_pred, smooth=1):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    intersection = K.sum(y_true * y_pred)
    return (2. * intersection + smooth) / (
        K.sum(y_true) + K.sum(y_pred) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + dice_loss(y_true, y_pred)


def iou(y_true, y_pred, smooth=1):
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


LOSSES = {"dice": dice_loss, "bce_dice": bce_dice_loss}
CUSTOM_OBJECTS = {"dice_coef": dice_coef, "dice_loss": dice_loss,
                  "bce_dice_loss": bce_dice_loss, "iou": iou}


# U Net model
def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1)):
    inputs = layers.Input(input_shape)

    c1 = layers.Conv2D(64, 3, activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(64, 3, activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(128, 3, activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(128, 3, activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D()(c2)

    c3 = layers.Conv2D(256, 3, activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(256, 3, activation="relu", padding="same")(c3)
    p3 = layers.MaxPooling2D()(c3)

    b = layers.Conv2D(512, 3, activation="relu", padding="same")(p3)
    b = layers.Conv2D(512, 3, activation="relu", padding="same")(b)

    u1 = layers.UpSampling2D()(b)
    u1 = layers.concatenate([u1, c3])
    c4 = layers.Conv2D(256, 3, activation="relu", padding="same")(u1)

    u2 = layers.UpSampling2D()(c4)
    u2 = layers.concatenate([u2, c2])
    c5 = layers.Conv2D(128, 3, activation="relu", padding="same")(u2)

    u3 = layers.UpSampling2D()(c5)
    u3 = layers.concatenate([u3, c1])
    c6 = layers.Conv2D(64, 3, activation="relu", padding="same")(u3)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c6)

    return models.Model(inputs, outputs)


# Resume support: the latest model (with optimizer state) is saved every epoch,
# and the callbacks' best/wait counters are rebuilt from training_log.csv
def read_log(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    return {key: [float(r[key]) for r in rows] for key in rows[0]} if rows else {}


def resume_state(log):
    # Best val Dice, epochs since it, and epochs since the last LR change
    val = log["val_dice_coef"]
    best_idx = int(np.argmax(val))
    lr = log["learning_rate"]
    last_lr_change = max([i for i in range(1, len(lr)) if lr[i] != lr[i - 1]], default=0)
    return {
        "best": val[best_idx],
        "wait": len(val) - 1 - best_idx,
        "lr_wait": len(val) - 1 - max(best_idx, last_lr_change),
    }


class ResumableEarlyStopping(tf.keras.callbacks.EarlyStopping):
    def __init__(self, resume=None, **kwargs):
        super().__init__(**kwargs)
        self.resume = resume

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self.resume:
            self.best, self.wait = self.resume["best"], self.resume["wait"]


class ResumableReduceLR(tf.keras.callbacks.ReduceLROnPlateau):
    def __init__(self, resume=None, **kwargs):
        super().__init__(**kwargs)
        self.resume = resume

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self.resume:
            self.best, self.wait = self.resume["best"], self.resume["lr_wait"]


# Training: halve the batch size and retry if the device runs out of memory
def train(X_train, Y_train, X_val, Y_val, checkpoint_path):
    log_path = os.path.join(OUTPUT_DIR, "training_log.csv")
    last_path = os.path.join(OUTPUT_DIR, "last_model.keras")
    state_path = os.path.join(OUTPUT_DIR, "train_state.json")

    resuming = os.path.exists(last_path) and os.path.exists(log_path)
    resume, initial_epoch, prior_time = None, 0, 0.0
    if resuming:
        log = read_log(log_path)
        initial_epoch = len(log["loss"])
        resume = resume_state(log)
        if os.path.exists(state_path):
            with open(state_path) as file:
                prior_time = json.load(file)["elapsed_s"]
        print(f"Resuming after epoch {initial_epoch} "
              f"(best val Dice {resume['best']:.4f}, {resume['wait']} epochs since best)")

    batch_size = BATCH_SIZE
    while True:
        try:
            K.clear_session()
            tf.keras.utils.set_random_seed(SEED)
            if resuming:
                model = tf.keras.models.load_model(last_path, custom_objects=CUSTOM_OBJECTS)
            else:
                model = build_unet()
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                    loss=LOSSES[LOSS],
                    metrics=[dice_coef, iou]
                )

            start = time.time()
            save_state = tf.keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: json.dump(
                    {"epochs_done": epoch + 1, "elapsed_s": prior_time + time.time() - start},
                    open(state_path, "w")
                )
            )
            callbacks = [
                ResumableEarlyStopping(
                    resume=resume, monitor="val_dice_coef", mode="max",
                    patience=PATIENCE, restore_best_weights=True, verbose=1
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    checkpoint_path, monitor="val_dice_coef", mode="max",
                    save_best_only=True, verbose=1,
                    initial_value_threshold=resume["best"] if resume else None
                ),
                ResumableReduceLR(
                    resume=resume, monitor="val_dice_coef", mode="max", factor=0.5,
                    patience=LR_PATIENCE, min_lr=1e-6, verbose=1
                ),
                tf.keras.callbacks.CSVLogger(log_path, append=resuming),
                tf.keras.callbacks.ModelCheckpoint(last_path),  # latest epoch, for resuming
                save_state,
            ]
            model.fit(
                X_train, Y_train,
                validation_data=(X_val, Y_val),
                epochs=EPOCHS,
                initial_epoch=initial_epoch,
                batch_size=batch_size,
                callbacks=callbacks
            )
            # Full history across all sessions comes from the CSV log
            return model, read_log(log_path), prior_time + time.time() - start, batch_size
        except tf.errors.ResourceExhaustedError:
            if batch_size == 1:
                raise
            batch_size //= 2
            print(f"Out of memory, retrying with batch size {batch_size}")


# Evaluation on binary (thresholded) masks
def dice_iou_np(gt, pred):
    # Both masks empty counts as a perfect match
    inter = np.logical_and(gt, pred).sum()
    total = gt.sum() + pred.sum()
    if total == 0:
        return 1.0, 1.0
    return 2 * inter / total, inter / (total - inter)


def safe_div(a, b):
    return float(a / b) if b else 0.0


def evaluate_test(model, X_test, Y_test, pid_test):
    probs = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    pred = probs > THRESHOLD
    gt = Y_test > 0.5

    # Per slice: all slices, and only slices that contain tumour
    per_slice = np.array([dice_iou_np(g, p) for g, p in zip(gt, pred)])
    tumour = has_tumour(Y_test)
    tumour_slices = per_slice[tumour] if tumour.any() else np.full((1, 2), np.nan)

    # Per patient: Dice/IoU over each patient's stacked slices
    per_patient = np.array([
        dice_iou_np(gt[pid_test == p], pred[pid_test == p]) for p in np.unique(pid_test)
    ])

    # Pixel-wise confusion counts over the whole test set
    tp = np.sum(gt & pred)
    fp = np.sum(~gt & pred)
    fn = np.sum(gt & ~pred)
    tn = np.sum(~gt & ~pred)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    metrics = {
        "dice_per_slice": float(per_slice[:, 0].mean()),
        "iou_per_slice": float(per_slice[:, 1].mean()),
        "dice_per_slice_tumour_only": float(tumour_slices[:, 0].mean()),
        "iou_per_slice_tumour_only": float(tumour_slices[:, 1].mean()),
        "dice_per_patient": float(per_patient[:, 0].mean()),
        "iou_per_patient": float(per_patient[:, 1].mean()),
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2 * precision * recall, precision + recall),
        "specificity": safe_div(tn, tn + fp),
    }
    return metrics, probs


# Visualization
def plot_curves(history, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, [("loss", f"Loss ({LOSS})"), ("dice_coef", "Dice"), ("iou", "IoU")]):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="Train")
        ax.plot(epochs, history[f"val_{key}"], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(X, Y, probs, path, n=N_EXAMPLES):
    # Prefer slices that contain tumour so the examples are informative
    tumour_idx = np.where(has_tumour(Y))[0]
    pool = tumour_idx if len(tumour_idx) >= n else np.arange(len(X))
    idx = np.sort(np.random.default_rng(SEED).choice(pool, size=min(n, len(pool)), replace=False))

    titles = ["MRI slice", "Ground truth", "Prediction", "Overlay (tumour probability)"]
    fig, axes = plt.subplots(len(idx), 4, figsize=(13, 3.2 * len(idx)), squeeze=False)
    for row, i in enumerate(idx):
        img = X[i, :, :, 0]
        axes[row, 0].imshow(img, cmap="gray")
        axes[row, 1].imshow(Y[i, :, :, 0], cmap="gray")
        axes[row, 2].imshow(probs[i, :, :, 0] > THRESHOLD, cmap="gray")
        axes[row, 3].imshow(img, cmap="gray")
        axes[row, 3].imshow(probs[i, :, :, 0], cmap="jet", alpha=0.4, vmin=0, vmax=1)
        for col, ax in enumerate(axes[row]):
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col])
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Final report
def format_summary(s):
    m = s["test"]
    minutes, seconds = divmod(int(round(s["training_time_s"])), 60)
    hours, minutes = divmod(minutes, 60)
    lines = [
        "=" * 64,
        "BRAIN TUMOUR SEGMENTATION | 2D U-Net | BraTS (FLAIR, 128x128)",
        "=" * 64,
        f"Device                      : {s['device']}",
        f"Trainable parameters        : {s['trainable_params']:,}",
        f"Patients  train / val / test: {s['patients']['train']} / {s['patients']['val']} / {s['patients']['test']}",
        f"Slices    train / val / test: {s['slices']['train']} / {s['slices']['val']} / {s['slices']['test']}",
        f"Epochs run / best epoch     : {s['epochs_run']} / {s['best_epoch']}",
        f"Training time               : {hours}h {minutes:02d}m {seconds:02d}s",
        f"Batch size / loss / init LR : {s['batch_size']} / {s['loss']} / {s['learning_rate']:g}",
        "-" * 64,
        f"TEST SET (best checkpoint, threshold {THRESHOLD})",
        f"Mean Dice  per slice        : {m['dice_per_slice']:.4f}",
        f"Mean IoU   per slice        : {m['iou_per_slice']:.4f}",
        f"Mean Dice  per tumour slice : {m['dice_per_slice_tumour_only']:.4f}",
        f"Mean IoU   per tumour slice : {m['iou_per_slice_tumour_only']:.4f}",
        f"Mean Dice  per patient      : {m['dice_per_patient']:.4f}",
        f"Mean IoU   per patient      : {m['iou_per_patient']:.4f}",
        f"Pixel precision             : {m['precision']:.4f}",
        f"Pixel recall (sensitivity)  : {m['recall']:.4f}",
        f"Pixel F1                    : {m['f1']:.4f}",
        f"Pixel specificity           : {m['specificity']:.4f}",
        "=" * 64,
    ]
    return "\n".join(lines)


# Main execution
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = setup_device()

    # Patient-wise split, then drop most empty slices from training only
    patients = load_patients(DATA_DIR)
    train_ids, val_ids, test_ids = split_patients(list(patients))
    X_train, Y_train, _ = stack_split(patients, train_ids)
    X_val, Y_val, _ = stack_split(patients, val_ids)
    X_test, Y_test, pid_test = stack_split(patients, test_ids)
    n_train_all = len(X_train)
    X_train, Y_train = drop_empty_slices(X_train, Y_train, EMPTY_KEEP_FRAC)

    print(f"Train: {len(train_ids)} patients, {len(X_train)} slices "
          f"({n_train_all} before dropping empty, {has_tumour(Y_train).sum()} with tumour)")
    print(f"Val:   {len(val_ids)} patients, {len(X_val)} slices ({has_tumour(Y_val).sum()} with tumour)")
    print(f"Test:  {len(test_ids)} patients, {len(X_test)} slices ({has_tumour(Y_test).sum()} with tumour)")
    print(f"Test patients: {', '.join(test_ids)}")

    # Train
    checkpoint_path = os.path.join(OUTPUT_DIR, "brain_tumor_unet.keras")
    model, history, train_time, batch_size = train(X_train, Y_train, X_val, Y_val, checkpoint_path)
    history = {k: [float(v) for v in vals] for k, vals in history.items()}
    trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))

    # Evaluate the saved best checkpoint on the test patients
    best_model = tf.keras.models.load_model(checkpoint_path, custom_objects=CUSTOM_OBJECTS)
    test_metrics, test_probs = evaluate_test(best_model, X_test, Y_test, pid_test)

    summary = {
        "device": device,
        "trainable_params": trainable_params,
        "patients": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "slices": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "test_patients": list(test_ids),
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmax(history["val_dice_coef"])) + 1,
        "training_time_s": train_time,
        "batch_size": batch_size,
        "loss": LOSS,
        "learning_rate": LEARNING_RATE,
        "test": test_metrics,
    }

    # Save outputs
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as file:
        json.dump(history, file, indent=2)
    with open(os.path.join(OUTPUT_DIR, "evaluation_metrics.json"), "w") as file:
        json.dump(summary, file, indent=2)
    plot_curves(history, os.path.join(OUTPUT_DIR, "training_curves.png"))
    plot_examples(X_test, Y_test, test_probs, os.path.join(OUTPUT_DIR, "test_examples.png"))

    report = format_summary(summary)
    with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as file:
        file.write(report + "\n")
    print("\n" + report)


# Entry point
if __name__ == "__main__":
    main()
