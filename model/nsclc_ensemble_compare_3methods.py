# -*- coding: utf-8 -*-
"""
NSCLC 3-model ensemble evaluation
- Keeps the TransAttUNet architecture and dataset implementation from
  nsclc_eval_by_size3_3ch_modes.py.
- Evaluates the same patient-level test split (test_size=0.2, random_state=42).
- The dataset is evaluated with mode="max", matching the original script:
  one maximum-tumor slice per patient.
- Methods:
  1) Patient-wise inter-model agreement (pairwise Dice + normalized weights)
  2) Patient-wise pixel disagreement (variance of probability maps)
  3) Agreement-weighted probability ensemble + spatial-feature reporting

IMPORTANT:
Agreement/disagreement are not ground-truth correctness estimates.
Spatial features are reported, not used as arbitrary hard filters.
"""

import os
import csv
import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from sklearn.model_selection import train_test_split

from TransAttUnet import UNet_Attention_Transformer_Multiscale
from nsclc_train_by_size3_3ch import (
    NSCLCSliceDataset,
    fix_slice_axis,
    IMAGES_DIR,
    LABELS_DIR,
    TARGET_SIZE,
)

# =========================================================
# 設定：環境に合わせて必要な箇所を変更
# =========================================================
CHECKPOINTS = {
    "Small": "checkpoints_by_all_size_3ch/cv_5fold/fold1/35-919px/250_model.pth",
    "Middle": "checkpoints_by_all_size_3ch/cv_5fold/fold1/919-1804px/250_model.pth",
    "Large": "checkpoints_by_all_size_3ch/cv_5fold/fold1/1804-10652px/250_model.pth",
}

OUTPUT_DIR = "output/ensemble_agreement_disagreement_spatial"
BATCH_SIZE = 1
THRESHOLD = 0.5
EPS = 1e-8
DEVICE_NAME = "cuda" if torch.cuda.is_available() else "cpu"

# 元スクリプトと同じ患者分割
TEST_SIZE = 0.2
RANDOM_STATE = 42

MODEL_NAMES = ["Small", "Middle", "Large"]
METRICS = ["DICE", "IoU", "PRE", "REC", "ACC"]


# =========================================================
# Checkpoint / metrics
# =========================================================
def load_weights(model, path, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {
        key.replace("module.", "", 1): value
        for key, value in state.items()
    }
    model.load_state_dict(state)


def compute_metrics(pred, target):
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)

    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    tn = np.logical_and(~pred, ~target).sum()

    both_empty = (tp + fp + fn) == 0
    return {
        "DICE": 1.0 if both_empty else float(2 * tp / (2 * tp + fp + fn)),
        "IoU": 1.0 if both_empty else float(tp / (tp + fp + fn)),
        "PRE": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "REC": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "ACC": float((tp + tn) / (tp + fp + fn + tn)),
    }


def binary_dice(a, b):
    """GTではなく、2モデルの予測マスク同士のDice。"""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denom)


# =========================================================
# Method 3: spatial descriptors (no hard removal)
# =========================================================
def spatial_features(mask):
    """
    最終マスクの空間的特徴を記録する。
    これらの特徴で予測領域を自動削除することはしない。
    """
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    area = int(mask.sum())

    if area == 0:
        return {
            "area_px": 0,
            "area_ratio": 0.0,
            "component_count": 0,
            "largest_component_area": 0,
            "centroid_y_norm": np.nan,
            "centroid_x_norm": np.nan,
            "bbox_height_ratio": 0.0,
            "bbox_width_ratio": 0.0,
        }

    labeled, n_components = ndimage.label(mask)
    component_sizes = np.bincount(labeled.ravel())[1:]
    largest = int(component_sizes.max()) if len(component_sizes) else 0

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    return {
        "area_px": area,
        "area_ratio": float(area / (h * w)),
        "component_count": int(n_components),
        "largest_component_area": largest,
        "centroid_y_norm": float(ys.mean() / max(h - 1, 1)),
        "centroid_x_norm": float(xs.mean() / max(w - 1, 1)),
        "bbox_height_ratio": float((y1 - y0) / h),
        "bbox_width_ratio": float((x1 - x0) / w),
    }


# =========================================================
# Visualization
# =========================================================
def save_patient_figure(patient_name, image, gt, probs, masks,
                        final_prob, final_mask, disagreement,
                        weights, out_dir):
    """
    画像は入力3chの中央チャンネルを表示用に使用。
    入力の正規化方法によって見え方は異なるため、必要なら表示だけ調整する。
    """
    display_image = image[image.shape[0] // 2]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    panels = [
        (display_image, "CT input", "gray"),
        (gt, "Ground truth", "gray"),
        (masks["Small"], "Small prediction", "gray"),
        (masks["Middle"], "Middle prediction", "gray"),
        (masks["Large"], "Large prediction", "gray"),
        (disagreement, "Pixel disagreement (variance)", "magma"),
        (final_prob, "Weighted probability", "viridis"),
        (final_mask, "Final ensemble mask", "gray"),
    ]

    for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        f"{patient_name} | weights: "
        f"S={weights[0]:.3f}, M={weights[1]:.3f}, L={weights[2]:.3f}",
        fontsize=12,
    )
    fig.tight_layout()
    safe_name = os.path.basename(patient_name).replace(".nii.gz", "")
    fig.savefig(os.path.join(out_dir, f"{safe_name}_comparison.png"),
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_mask(path, mask):
    plt.imsave(path, np.asarray(mask, dtype=np.uint8), cmap="gray", vmin=0, vmax=1)


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    mask_dir = os.path.join(OUTPUT_DIR, "final_masks")
    prob_dir = os.path.join(OUTPUT_DIR, "final_probabilities")
    disagreement_dir = os.path.join(OUTPUT_DIR, "disagreement_maps")
    figure_dir = os.path.join(OUTPUT_DIR, "patient_comparison")
    for folder in [mask_dir, prob_dir, disagreement_dir, figure_dir]:
        os.makedirs(folder, exist_ok=True)

    device = torch.device(DEVICE_NAME)
    print("Device:", device)

    # Find image-label pairs exactly as in the original evaluation script.
    valid_pairs = []
    for filename in sorted(os.listdir(IMAGES_DIR)):
        if not filename.endswith(".nii.gz"):
            continue
        label_path = os.path.join(LABELS_DIR, filename)
        image_path = os.path.join(IMAGES_DIR, filename)
        if os.path.exists(label_path):
            valid_pairs.append({
                "image": image_path,
                "label": label_path,
                "name": filename,
            })

    if not valid_pairs:
        raise RuntimeError("画像・ラベルのペアが見つかりません。IMAGES_DIR/LABELS_DIRを確認してください。")

    _, test_pairs = train_test_split(
        valid_pairs,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Same dataset class, same max-slice evaluation mode as original script.
    test_ds = NSCLCSliceDataset(
        test_pairs,
        mode="max",
        target_size=TARGET_SIZE,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Load all three models once.
    models = {}
    for name in MODEL_NAMES:
        path = CHECKPOINTS[name]
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} checkpoint not found: {path}\n"
                "CHECKPOINTSのパスを実際の保存場所に合わせてください。"
            )

        model = UNet_Attention_Transformer_Multiscale(
            n_channels=3,
            n_classes=1,
        ).to(device)
        load_weights(model, path, device)
        model.eval()
        models[name] = model
        print(f"Loaded {name}: {path}")

    patient_rows = []
    agreement_rows = []
    spatial_rows = []
    all_scores = {name: [] for name in MODEL_NAMES}
    all_scores["Method3_Ensemble"] = []

    with torch.no_grad():
        for index, batch in enumerate(test_loader):
            images, masks_gt, _, _ = batch
            images = images.to(device)

            # batch_size=1 ensures one record per patient
            metadata = test_ds.meta[index]
            patient_name = metadata.get("name", f"patient_{index:04d}")
            safe_name = os.path.basename(str(patient_name)).replace(".nii.gz", "")

            gt = masks_gt[0].detach().cpu().numpy()
            gt = np.squeeze(gt) > 0.5

            # Same input slice is passed to all three models.
            probs = {}
            pred_masks = {}
            for name in MODEL_NAMES:
                logits = models[name](images)
                prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
                probs[name] = prob
                pred_masks[name] = prob >= THRESHOLD

            # -------------------------
            # Method 1: patient-wise agreement
            # -------------------------
            d_sm = binary_dice(pred_masks["Small"], pred_masks["Middle"])
            d_sl = binary_dice(pred_masks["Small"], pred_masks["Large"])
            d_ml = binary_dice(pred_masks["Middle"], pred_masks["Large"])

            raw_scores = np.array([
                (d_sm + d_sl) / 2.0,
                (d_sm + d_ml) / 2.0,
                (d_sl + d_ml) / 2.0,
            ], dtype=np.float64)

            # Normalize to sum=1. If all scores are zero, use equal weights.
            weights = raw_scores / (raw_scores.sum() + EPS)
            if not np.isfinite(weights).all() or weights.sum() <= EPS:
                weights = np.array([1/3, 1/3, 1/3], dtype=np.float64)

            agreement_rows.append({
                "patient": patient_name,
                "Dice_Small_Middle": d_sm,
                "Dice_Small_Large": d_sl,
                "Dice_Middle_Large": d_ml,
                "Small_agreement_score": raw_scores[0],
                "Middle_agreement_score": raw_scores[1],
                "Large_agreement_score": raw_scores[2],
                "Small_weight": weights[0],
                "Middle_weight": weights[1],
                "Large_weight": weights[2],
            })

            # -------------------------
            # Method 2: pixel-wise disagreement
            # Variance is calculated from the unthresholded probability maps.
            # -------------------------
            prob_stack = np.stack(
                [probs["Small"], probs["Middle"], probs["Large"]],
                axis=0,
            )
            mean_prob = prob_stack.mean(axis=0)
            disagreement = prob_stack.var(axis=0)
            disagreement_mean = float(disagreement.mean())
            disagreement_max = float(disagreement.max())

            np.save(
                os.path.join(disagreement_dir, f"{safe_name}_variance.npy"),
                disagreement.astype(np.float32),
            )
            plt.imsave(
                os.path.join(disagreement_dir, f"{safe_name}_variance.png"),
                disagreement,
                cmap="magma",
            )

            # -------------------------
            # Method 3: agreement-weighted probability ensemble
            # -------------------------
            final_prob = (
                weights[0] * probs["Small"]
                + weights[1] * probs["Middle"]
                + weights[2] * probs["Large"]
            )
            final_mask = final_prob >= THRESHOLD

            np.save(
                os.path.join(prob_dir, f"{safe_name}_probability.npy"),
                final_prob.astype(np.float32),
            )
            save_mask(
                os.path.join(mask_dir, f"{safe_name}_mask.png"),
                final_mask,
            )

            # Spatial features are reported for interpretation; no component
            # is deleted based only on shape/size/location.
            features = spatial_features(final_mask)
            spatial_rows.append({
                "patient": patient_name,
                **features,
                "mean_pixel_disagreement": disagreement_mean,
                "max_pixel_disagreement": disagreement_max,
            })

            # -------------------------
            # Accuracy against GT (test set only)
            # -------------------------
            row = {
                "patient": patient_name,
                "Small_weight": weights[0],
                "Middle_weight": weights[1],
                "Large_weight": weights[2],
                "pairwise_Dice_SM": d_sm,
                "pairwise_Dice_SL": d_sl,
                "pairwise_Dice_ML": d_ml,
                "mean_pixel_disagreement": disagreement_mean,
            }

            for name in MODEL_NAMES:
                score = compute_metrics(pred_masks[name], gt)
                all_scores[name].append(score)
                for metric, value in score.items():
                    row[f"{name}_{metric}"] = value

            ensemble_score = compute_metrics(final_mask, gt)
            all_scores["Method3_Ensemble"].append(ensemble_score)
            for metric, value in ensemble_score.items():
                row[f"Method3_Ensemble_{metric}"] = value

            patient_rows.append(row)

            save_patient_figure(
                patient_name=patient_name,
                image=images[0].detach().cpu().numpy(),
                gt=gt,
                probs=probs,
                masks=pred_masks,
                final_prob=final_prob,
                final_mask=final_mask,
                disagreement=disagreement,
                weights=weights,
                out_dir=figure_dir,
            )

            print(
                f"[{index + 1}/{len(test_ds)}] {patient_name} | "
                f"weights={weights.round(3)} | "
                f"ensemble Dice={ensemble_score['DICE']:.4f}"
            )

    # =====================================================
    # Save CSV files
    # =====================================================
    def write_dict_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_dict_csv(os.path.join(OUTPUT_DIR, "patient_metrics.csv"), patient_rows)
    write_dict_csv(os.path.join(OUTPUT_DIR, "method1_patient_agreement_weights.csv"), agreement_rows)
    write_dict_csv(os.path.join(OUTPUT_DIR, "method3_spatial_features.csv"), spatial_rows)

    # Summary: mean and standard deviation across test patients.
    summary_rows = []
    for method_name, score_list in all_scores.items():
        for metric in METRICS:
            values = np.asarray([s[metric] for s in score_list], dtype=float)
            summary_rows.append({
                "method": method_name,
                "metric": metric,
                "mean": float(values.mean()) if len(values) else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "n_test_patients": int(len(values)),
            })
    write_dict_csv(os.path.join(OUTPUT_DIR, "summary_metrics.csv"), summary_rows)

    # Patient-wise plots: each point is one test patient (no averaging).
    # Keep the same patient order across all methods and metrics.
    patient_labels = [
        os.path.basename(str(row["patient"])).replace(".nii.gz", "")
        for row in patient_rows
    ]
    x = np.arange(len(patient_labels))
    methods = list(all_scores.keys())
    method_markers = ["o", "s", "^", "D"]

    for metric in ["DICE", "IoU", "PRE", "REC"]:
        fig, ax = plt.subplots(figsize=(max(12, len(x) * 0.45), 6))
        for method_idx, method in enumerate(methods):
            values = [score[metric] for score in all_scores[method]]
            ax.plot(
                x, values,
                marker=method_markers[method_idx % len(method_markers)],
                markersize=5,
                linewidth=1.5,
                label=method,
            )
        ax.set_xlabel("Test patient")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Patient-wise {metric}: each point is an individual patient")
        ax.set_xticks(x)
        ax.set_xticklabels(patient_labels, rotation=75, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(OUTPUT_DIR, f"patient_wise_{metric.lower()}.png"),
            dpi=180,
        )
        plt.close(fig)

    # Per-patient Dice heatmap: rows are methods, columns are patients.
    dice_matrix = np.array([
        [score["DICE"] for score in all_scores[method]]
        for method in methods
    ], dtype=float)
    fig_width = max(12, len(patient_labels) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    image = ax.imshow(dice_matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xticks(x)
    ax.set_xticklabels(patient_labels, rotation=75, ha="right", fontsize=8)
    ax.set_xlabel("Test patient")
    ax.set_title("Patient-wise Dice heatmap (no averaging)")
    fig.colorbar(image, ax=ax, label="Dice")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "patient_wise_dice_heatmap.png"), dpi=180)
    plt.close(fig)

    # Per-patient change in Dice: ensemble minus each individual model.
    # Positive values mean Method 3 performed better for that patient.
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))
    ensemble_dice = np.array([s["DICE"] for s in all_scores["Method3_Ensemble"]])
    for name, marker in zip(MODEL_NAMES, ["o", "s", "^"]):
        individual_dice = np.array([s["DICE"] for s in all_scores[name]])
        delta = ensemble_dice - individual_dice
        ax.plot(x, delta, marker=marker, markersize=5, linewidth=1.4,
                label=f"Ensemble - {name}")
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.set_xlabel("Test patient")
    ax.set_ylabel("Dice difference")
    ax.set_title("Per-patient Dice change: positive = ensemble improved")
    ax.set_xticks(x)
    ax.set_xticklabels(patient_labels, rotation=75, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "patient_wise_dice_improvement.png"), dpi=180)
    plt.close(fig)

    print("\nEvaluation finished.")
    print("Output directory:", OUTPUT_DIR)
    print("Saved:")
    print("- patient_metrics.csv")
    print("- method1_patient_agreement_weights.csv")
    print("- method3_spatial_features.csv")
    print("- summary_metrics.csv")
    print("- patient_comparison/*.png")
    print("- final_masks/*.png")
    print("- final_probabilities/*.npy")
    print("- disagreement_maps/*")


if __name__ == "__main__":
    main()
