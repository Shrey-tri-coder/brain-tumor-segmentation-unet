"""Evaluate the trained U-Net on the held-out patients (inference only).

Reuses train_unet.py's loading, preprocessing and patient-wise split, so the
validation and test patients are exactly the ones held out during training.

    DATA_DIR=/path/to/BraTS2021 python evaluate.py                       # released weights
    DATA_DIR=... python evaluate.py --model outputs/brain_tumor_unet.keras  # your own checkpoint
    python evaluate.py --plot-only                                       # redraw the figure from the JSON

Writes results/test_metrics.json and figures/test_dice_per_patient.png.
Metrics (hard masks): per-patient 3D Dice/IoU (mean, population std, per patient),
global Dice/IoU, per-slice Dice/IoU on tumour slices and on all slices (an empty
prediction on an empty mask scores 1), pixel precision/recall/specificity, and
slice-level detection. A threshold is also tuned on VALIDATION only (0.30-0.70)
and its test scores are reported separately.
"""
import argparse
import json
import os
import time

import numpy as np

import train_unet as T

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.05), 2)


def scores(probs, Y, pid, thr):
    pred = probs[..., 0] > thr
    gt = Y[..., 0] > 0.5
    per_slice = np.array([T.dice_iou_np(g, p) for g, p in zip(gt, pred)])
    tumour = gt.reshape(len(gt), -1).any(axis=1)
    patients = list(dict.fromkeys(pid))
    pp = {p: T.dice_iou_np(gt[pid == p], pred[pid == p]) for p in patients}
    pp_arr = np.array(list(pp.values()))
    tp, fp = int(np.sum(gt & pred)), int(np.sum(~gt & pred))
    fn, tn = int(np.sum(gt & ~pred)), int(np.sum(~gt & ~pred))
    g_dice, g_iou = T.dice_iou_np(gt, pred)
    any_pred = pred.reshape(len(pred), -1).any(axis=1)
    return {
        "threshold": float(thr),
        "per_patient_dice_mean": float(pp_arr[:, 0].mean()),
        "per_patient_dice_std": float(pp_arr[:, 0].std()),
        "per_patient_iou_mean": float(pp_arr[:, 1].mean()),
        "per_patient_iou_std": float(pp_arr[:, 1].std()),
        "per_patient": {p: {"dice": float(d), "iou": float(i)} for p, (d, i) in pp.items()},
        "global_dice": float(g_dice),
        "global_iou": float(g_iou),
        "per_slice_dice_tumour_slices": float(per_slice[tumour, 0].mean()),
        "per_slice_iou_tumour_slices": float(per_slice[tumour, 1].mean()),
        "per_slice_dice_all_slices": float(per_slice[:, 0].mean()),
        "per_slice_iou_all_slices": float(per_slice[:, 1].mean()),
        "pixel_precision": T.safe_div(tp, tp + fp),
        "pixel_recall": T.safe_div(tp, tp + fn),
        "pixel_specificity": T.safe_div(tn, tn + fp),
        "pixel_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "tumour_slices_detected_pct": 100.0 * float(any_pred[tumour].mean()),
        "empty_slices_with_fp_pct": 100.0 * float(any_pred[~tumour].mean()),
        "n_slices": int(len(gt)),
        "n_tumour_slices": int(tumour.sum()),
        "n_empty_slices": int((~tumour).sum()),
    }


def plot(metrics_path, out_png):
    import matplotlib.pyplot as plt

    m = json.load(open(metrics_path))["threshold_0.5"]["test"]
    items = sorted(m["per_patient"].items(), key=lambda kv: kv[1]["dice"])
    names = [k.replace("BraTS2021_", "") for k, _ in items]
    dice = [v["dice"] for _, v in items]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(names, dice, color="#3a6ea5", height=0.6)
    ax.axvline(m["per_patient_dice_mean"], color="#c8754f", lw=1.5,
               label=f"mean {m['per_patient_dice_mean']:.3f} ± {m['per_patient_dice_std']:.3f}")
    for y, d in enumerate(dice):
        ax.text(d + 0.01, y, f"{d:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("3D Dice (threshold 0.5)")
    ax.set_title(f"Per-patient Dice on {len(dice)} held-out test patients")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("wrote", out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(HERE, "weights", "unet_best_epoch14.weights.h5"),
                    help=".weights.h5 (loaded into train_unet.build_unet) or a full .keras checkpoint")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "test_metrics.json"))
    ap.add_argument("--figure", default=os.path.join(HERE, "figures", "test_dice_per_patient.png"))
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        return plot(args.out, args.figure)

    t0 = time.time()
    if args.model.endswith(".weights.h5"):
        model = T.build_unet()
        model.load_weights(args.model)
    else:
        model = T.tf.keras.models.load_model(args.model, compile=False)

    patients = T.load_patients(T.DATA_DIR)
    _, val_ids, test_ids = T.split_patients(list(patients))
    splits = {"val": T.stack_split(patients, val_ids), "test": T.stack_split(patients, test_ids)}
    probs = {k: model.predict(X, batch_size=T.BATCH_SIZE, verbose=0) for k, (X, _, _) in splits.items()}

    def at(thr):
        return {k: scores(probs[k], Y, pid, thr) for k, (_, Y, pid) in splits.items()}

    sweep = []
    for t in THRESHOLDS:
        v = scores(probs["val"], splits["val"][1], splits["val"][2], t)
        sweep.append({"threshold": float(t), "val_per_patient_dice": v["per_patient_dice_mean"],
                      "val_global_dice": v["global_dice"]})
    best = max(sweep, key=lambda r: r["val_per_patient_dice"])["threshold"]
    tuned = at(best)
    out = {
        "model": os.path.relpath(args.model, HERE),
        "data_dir": os.path.basename(os.path.normpath(T.DATA_DIR)),
        "split": {"seed": T.SEED, "train": len(patients) - len(val_ids) - len(test_ids),
                  "val": list(val_ids), "test": list(test_ids)},
        "preprocessing": {"modality": T.MODALITY, "slices": [T.SLICE_START, T.SLICE_END - 1], "img_size": T.IMG_SIZE,
                          "norm": "per-slice min-max before resize",
                          "mask": "cv2 bilinear resize, then > 0 (whole tumour)"},
        "notes": ["Per-patient = 3D Dice/IoU over all of a patient's slices; std is population std (ddof=0).",
                  "Per-slice 'all slices' scores an empty prediction on an empty mask as 1.0.",
                  "Threshold tuned on VAL by mean per-patient Dice; tuned TEST scores are reported separately."],
        "threshold_0.5": at(0.5),
        "threshold_sweep_val": sweep,
        "threshold_tuned_on_val": {"threshold": best, **tuned},
        "runtime_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    for k in ("val", "test"):
        s = out["threshold_0.5"][k]
        print(f"{k:4s}  per-patient Dice {s['per_patient_dice_mean']:.3f} ± {s['per_patient_dice_std']:.3f}"
              f"  IoU {s['per_patient_iou_mean']:.3f}  precision {s['pixel_precision']:.3f}"
              f"  recall {s['pixel_recall']:.3f}")
    print(f"threshold tuned on val: {best:.2f} -> test Dice {tuned['test']['per_patient_dice_mean']:.3f}")
    plot(args.out, args.figure)


if __name__ == "__main__":
    main()
