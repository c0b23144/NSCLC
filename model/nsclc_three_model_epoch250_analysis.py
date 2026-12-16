# -*- coding: utf-8 -*-
"""
3モデル(small/middle/large)を同一Test患者に適用し、精度・確信度・誤予測を比較する。

前提:
- 同じ model ディレクトリにある
  nsclc_iou_analysis_3ch_5fold_test.py を利用する。
- base の Dataset / 前処理 / model loader / split_manifest の定義を流用する。
- 各Foldの test_names (既存コード上のValidation/Test混合) を評価対象にする。
- 各モデルは患者サイズに関係なく、対象患者全員に適用する。
- best_model.pth ではなく epoch_250.pth を使用する。

実行:
    cd <project_root>/model
    python nsclc_three_model_epoch250_analysis.py

必要ライブラリ:
    pip install numpy pandas matplotlib scikit-learn torch
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nsclc_iou_analysis_3ch_5fold_test as base


# ============================================================
# 設定
# ============================================================

FOLDS = [1, 2, 3]
MODEL_NAMES = ["small", "middle", "large"]
CHECKPOINT_NAME = "epoch_250.pth"

PRED_THRESHOLD = float(getattr(base, "THRESHOLD", 0.5))
BATCH_SIZE = int(getattr(base, "BATCH_SIZE", 4))
NUM_WORKERS = int(getattr(base, "NUM_WORKERS", 0))

OUTPUT_ROOT = Path("output") / "three_model_epoch250_analysis"
CONFIDENCE_HIGH_THRESHOLD = 0.90
CALIBRATION_BINS = 10

# 患者ごとの予測画像も保存する。容量を抑えたい場合 False。
SAVE_PATIENT_MAPS = True

# True: 予測確率pを腫瘍クラス確率として評価。
# Binary segmentation logits -> sigmoid を想定。
# ============================================================


def normalize_name(name):
    fn = getattr(base, "_normalize_name", None)
    return fn(name) if fn else str(name)


def find_checkpoint(fold, model_name):
    """モデルサイズに対応するフォルダからepoch 250を読み込む。"""

    folder_names = {
        "small": "35-919px",
        "middle": "919-1804px",
        "large": "1804-10652px",
    }

    folder = (
        Path(base.CV_ROOT)
        / f"fold_{fold:02d}"
        / folder_names[model_name]
    )

    checkpoint = folder / "model_epoch_250.pth"

    if checkpoint.is_file():
        print(f"[Checkpoint] {checkpoint}")
        return checkpoint

    raise FileNotFoundError(
        f"Fold {fold} / {model_name}: not found: {checkpoint}"
    )

def safe_div(a, b):
    return float(a / b) if b else np.nan


def binary_metrics(prob, target):
    pred = prob >= PRED_THRESHOLD
    target = target.astype(bool)

    tp = int(np.logical_and(pred, target).sum())
    tn = int(np.logical_and(~pred, ~target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())

    union = tp + fp + fn
    iou = safe_div(tp, union) if union else 1.0
    dice = safe_div(2 * tp, 2 * tp + fp + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    accuracy = safe_div(tp + tn, tp + tn + fp + fn)

    # 「予測したクラスが正しい確信度」:
    # positive予測ならp、negative予測なら1-p。
    predicted_class_conf = np.where(pred, prob, 1.0 - prob)
    correct = pred == target
    incorrect = ~correct

    fp_conf = prob[~target & pred]
    fn_conf = (1.0 - prob)[target & ~pred]
    tp_conf = prob[target & pred]
    tn_conf = (1.0 - prob)[~target & ~pred]
    incorrect_conf = predicted_class_conf[incorrect]

    brier = float(np.mean((prob - target.astype(np.float32)) ** 2))
    ece = expected_calibration_error(prob, target.astype(np.float32), CALIBRATION_BINS)

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "IoU": iou, "Dice": dice, "Precision": precision,
        "Recall": recall, "Specificity": specificity, "Accuracy": accuracy,
        "mean_probability_all": float(prob.mean()),
        "mean_probability_GT_tumor": float(prob[target].mean()) if target.any() else np.nan,
        "mean_probability_GT_background": float(prob[~target].mean()) if (~target).any() else np.nan,
        "mean_confidence_correct_pixels": float(predicted_class_conf[correct].mean()) if correct.any() else np.nan,
        "mean_confidence_incorrect_pixels": float(incorrect_conf.mean()) if incorrect.any() else np.nan,
        "incorrect_pixel_fraction": float(incorrect.mean()),
        "incorrect_confidence_ge_0_9_fraction": float((incorrect_conf >= CONFIDENCE_HIGH_THRESHOLD).mean()) if incorrect_conf.size else np.nan,
        "FP_mean_tumor_probability": float(fp_conf.mean()) if fp_conf.size else np.nan,
        "FN_mean_background_probability": float(fn_conf.mean()) if fn_conf.size else np.nan,
        "TP_mean_tumor_probability": float(tp_conf.mean()) if tp_conf.size else np.nan,
        "TN_mean_background_confidence": float(tn_conf.mean()) if tn_conf.size else np.nan,
        "Brier_score": brier,
        "ECE": ece,
    }


def expected_calibration_error(prob, target, n_bins=10):
    """二値確率のECE。各binで平均確率と陽性率の差を重み付け。"""
    p = np.asarray(prob).ravel()
    y = np.asarray(target).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        # 最後のbinのみ右端を含む
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def calibration_table(prob, target, n_bins=10):
    p = np.asarray(prob).ravel()
    y = np.asarray(target).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        rows.append({
            "bin": i,
            "bin_left": edges[i],
            "bin_right": edges[i + 1],
            "pixel_count": int(mask.sum()),
            "mean_confidence": float(p[mask].mean()) if mask.any() else np.nan,
            "observed_positive_rate": float(y[mask].mean()) if mask.any() else np.nan,
        })
    return rows


def make_dirs(root):
    (root / "csv").mkdir(parents=True, exist_ok=True)
    (root / "graphs").mkdir(parents=True, exist_ok=True)
    if SAVE_PATIENT_MAPS:
        (root / "patient_maps").mkdir(parents=True, exist_ok=True)


def save_patient_map(image, target, prob, patient_id, model_name, fold, iou, path):
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[0] in (1, 3):
        if img.shape[0] == 3:
            bg = img[1]
        else:
            bg = img[0]
    elif img.ndim == 3 and img.shape[-1] in (1, 3):
        bg = img[..., 1] if img.shape[-1] == 3 else img[..., 0]
    else:
        bg = np.squeeze(img)

    pred = prob >= PRED_THRESHOLD
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    axes[0].imshow(bg, cmap="gray")
    axes[0].set_title("Input")
    axes[1].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")
    im = axes[2].imshow(prob, cmap="turbo", vmin=0, vmax=1)
    axes[2].set_title("Tumor probability")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    axes[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Prediction")
    axes[4].imshow(bg, cmap="gray")
    axes[4].imshow(target, cmap="Greens", alpha=0.35)
    axes[4].imshow(pred, cmap="Reds", alpha=0.35)
    axes[4].set_title("GT green / Pred red")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{patient_id} | Fold {fold} | {model_name} | IoU={iou:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def infer_one_model(ds, indices, fold, model_name, device, out_root):
    checkpoint = find_checkpoint(fold, model_name)
    print(f"  {model_name}: {checkpoint}")

    model = base.load_model(checkpoint, device)
    loader = DataLoader(
        Subset(ds, indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    metric_rows = []
    confidence_rows = []
    calibration_rows = []
    # patient->flat pixel predictions, for model error overlap within fold
    patient_pixel_cache = {}

    model.eval()
    with torch.no_grad():
        for images, masks, names, sizes in loader:
            logits = model(images.to(device))
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            targets = masks.detach().cpu().numpy() > 0.5
            image_np = images.detach().cpu().numpy()

            for j, raw_name in enumerate(names):
                patient_id = normalize_name(raw_name)
                prob = np.squeeze(probs[j]).astype(np.float32)
                target = np.squeeze(targets[j]).astype(bool)

                if prob.shape != target.shape:
                    raise ValueError(
                        f"{patient_id}: probability shape {prob.shape} != target shape {target.shape}"
                    )

                stats = binary_metrics(prob, target)
                metric_rows.append({
                    "fold": fold,
                    "patient_id": patient_id,
                    "model": model_name,
                    "patient_max_size": int(sizes[j]),
                    **stats,
                })

                pred = prob >= PRED_THRESHOLD
                correct = pred == target
                pred_conf = np.where(pred, prob, 1.0 - prob)
                incorrect_conf = pred_conf[~correct]
                fp_mask = (~target) & pred
                fn_mask = target & (~pred)

                confidence_rows.append({
                    "fold": fold,
                    "patient_id": patient_id,
                    "model": model_name,
                    "mean_probability_all": float(prob.mean()),
                    "mean_probability_GT_tumor": float(prob[target].mean()) if target.any() else np.nan,
                    "mean_probability_GT_background": float(prob[~target].mean()) if (~target).any() else np.nan,
                    "mean_confidence_correct": float(pred_conf[correct].mean()) if correct.any() else np.nan,
                    "mean_confidence_incorrect": float(incorrect_conf.mean()) if incorrect_conf.size else np.nan,
                    "FP_count": int(fp_mask.sum()),
                    "FP_mean_confidence": float(prob[fp_mask].mean()) if fp_mask.any() else np.nan,
                    "FN_count": int(fn_mask.sum()),
                    "FN_mean_confidence": float((1.0 - prob[fn_mask]).mean()) if fn_mask.any() else np.nan,
                    "incorrect_high_confidence_count": int((incorrect_conf >= CONFIDENCE_HIGH_THRESHOLD).sum()),
                    "incorrect_high_confidence_fraction": float((incorrect_conf >= CONFIDENCE_HIGH_THRESHOLD).mean()) if incorrect_conf.size else np.nan,
                    "incorrect_pixel_fraction": float((~correct).mean()),
                })

                calibration_rows.extend([
                    {"fold": fold, "patient_id": patient_id, "model": model_name, **r}
                    for r in calibration_table(prob, target)
                ])

                patient_pixel_cache[patient_id] = {
                    "error": (~correct).ravel(),
                    "fp": fp_mask.ravel(),
                    "fn": fn_mask.ravel(),
                }

                if SAVE_PATIENT_MAPS:
                    safe_id = str(patient_id).replace("/", "_").replace("\\", "_")
                    map_path = out_root / "patient_maps" / f"{safe_id}_{model_name}.png"
                    save_patient_map(
                        image_np[j], target, prob, patient_id, model_name,
                        fold, stats["IoU"], map_path
                    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return metric_rows, confidence_rows, calibration_rows, patient_pixel_cache


def save_fold_graphs(metrics, confidence, calibration, out_dir, fold):
    gdir = out_dir / "graphs"
    models = MODEL_NAMES

    # 指標ごとの箱ひげ図
    for col, ylabel in [
        ("IoU", "IoU"), ("Dice", "Dice"), ("Precision", "Precision"),
        ("Recall", "Recall"), ("Accuracy", "Accuracy"),
        ("mean_confidence_correct_pixels", "Correct-pixel confidence"),
        ("mean_confidence_incorrect_pixels", "Incorrect-pixel confidence"),
        ("incorrect_confidence_ge_0_9_fraction", "High-confidence error fraction"),
        ("Brier_score", "Brier score"), ("ECE", "ECE"),
    ]:
        if col not in metrics.columns:
            continue
        data = [metrics.loc[metrics.model == m, col].dropna().values for m in models]
        if not any(len(x) for x in data):
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(data, labels=models, showmeans=True)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Fold {fold}: {ylabel} by model")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(gdir / f"{col}_boxplot.png", dpi=180)
        plt.close(fig)

    # 症例別IoU比較
    if not metrics.empty:
        pivot = metrics.pivot(index="patient_id", columns="model", values="IoU")
        fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 0.25), 6))
        for m in models:
            if m in pivot:
                ax.plot(range(len(pivot)), pivot[m].values, marker="o", linewidth=1, label=m)
        ax.set_xticks(range(len(pivot)))
        ax.set_xticklabels(pivot.index, rotation=90, fontsize=7)
        ax.set_ylabel("IoU")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Fold {fold}: patient-wise IoU")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "patient_iou_comparison.png", dpi=180)
        plt.close(fig)

    # 正解/不正解確信度
    if not confidence.empty:
        cols = ["mean_confidence_correct", "mean_confidence_incorrect"]
        means = confidence.groupby("model")[cols].mean().reindex(models)
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(models))
        width = 0.36
        ax.bar(x - width / 2, means[cols[0]], width, label="Correct")
        ax.bar(x + width / 2, means[cols[1]], width, label="Incorrect")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean predicted-class confidence")
        ax.set_title(f"Fold {fold}: confidence for correct vs incorrect pixels")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "correct_vs_incorrect_confidence.png", dpi=180)
        plt.close(fig)

        # FP / FN確信度
        cols = ["FP_mean_confidence", "FN_mean_confidence"]
        means = confidence.groupby("model")[cols].mean().reindex(models)
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(models))
        width = 0.36
        ax.bar(x - width / 2, means[cols[0]], width, label="FP confidence")
        ax.bar(x + width / 2, means[cols[1]], width, label="FN confidence")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Confidence in predicted class")
        ax.set_title(f"Fold {fold}: FP / FN confidence")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "fp_fn_confidence.png", dpi=180)
        plt.close(fig)

        # 高確信度誤り割合
        vals = confidence.groupby("model")["incorrect_high_confidence_fraction"].mean().reindex(models)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(models, vals.values)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction of errors with confidence >= 0.90")
        ax.set_title(f"Fold {fold}: high-confidence errors")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "high_confidence_error_fraction.png", dpi=180)
        plt.close(fig)

    # Reliability diagram（患者を結合したbin平均）
    if not calibration.empty:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        for m in models:
            sub = calibration[calibration.model == m]
            grouped = sub.groupby("bin").apply(
                lambda d: pd.Series({
                    "conf": np.average(d.mean_confidence.dropna(), weights=d.loc[d.mean_confidence.notna(), "pixel_count"])
                    if d.mean_confidence.notna().any() else np.nan,
                    "acc": np.average(d.observed_positive_rate.dropna(), weights=d.loc[d.observed_positive_rate.notna(), "pixel_count"])
                    if d.observed_positive_rate.notna().any() else np.nan,
                }),
                include_groups=False,
            )
            ax.plot(grouped["conf"], grouped["acc"], marker="o", label=m)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed tumor-positive rate")
        ax.set_title(f"Fold {fold}: reliability diagram")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "reliability_diagram.png", dpi=180)
        plt.close(fig)

    # 確信度ヒストグラム：患者ごとの平均
    if not confidence.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for m in models:
            vals = confidence.loc[confidence.model == m, "mean_confidence_incorrect"].dropna()
            if len(vals):
                ax.hist(vals, bins=np.linspace(0, 1, 21), alpha=0.4, label=m)
        ax.set_xlabel("Mean confidence on incorrect pixels")
        ax.set_ylabel("Number of patients")
        ax.set_title(f"Fold {fold}: incorrect-pixel confidence distribution")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(gdir / "incorrect_confidence_distribution.png", dpi=180)
        plt.close(fig)


def aggregate_error_overlap(cache_by_model, fold):
    """各患者でモデル間の誤りマスク一致率(Jaccard)を計算。"""
    rows = []
    pairs = [("small", "middle"), ("small", "large"), ("middle", "large")]
    common = set.intersection(*(set(cache_by_model[m]) for m in MODEL_NAMES))
    for pid in sorted(common):
        for a, b in pairs:
            ea = cache_by_model[a][pid]["error"]
            eb = cache_by_model[b][pid]["error"]
            inter = np.logical_and(ea, eb).sum()
            union = np.logical_or(ea, eb).sum()
            rows.append({
                "fold": fold,
                "patient_id": pid,
                "model_a": a,
                "model_b": b,
                "error_jaccard": float(inter / union) if union else 1.0,
                "both_error_pixel_fraction": float(np.logical_and(ea, eb).mean()),
                "a_only_error_pixel_fraction": float(np.logical_and(ea, ~eb).mean()),
                "b_only_error_pixel_fraction": float(np.logical_and(~ea, eb).mean()),
            })
    return rows


def run_fold(fold, ds, name_to_indices, device):
    out_dir = OUTPUT_ROOT / f"fold{fold}"
    make_dirs(out_dir)

    # このFoldのTest (既存split定義ではValidation/Test混合) 患者のみ
    test_names = {normalize_name(x) for x in base.get_test_names(MANIFEST, fold)}
    indices = [i for i, meta in enumerate(ds.meta)
               if normalize_name(meta["name"]) in test_names]

    found_names = {normalize_name(ds.meta[i]["name"]) for i in indices}
    missing = sorted(test_names - found_names)
    if missing:
        warnings.warn(f"Fold {fold}: Datasetに存在しないTest患者 {len(missing)}名: {missing[:10]}")
    if not indices:
        raise RuntimeError(f"Fold {fold}: Test患者がDatasetに見つかりません。")

    print(f"\n========== Fold {fold} | patients={len(indices)} ==========")
    all_metrics, all_conf, all_cal = [], [], []
    cache_by_model = {}

    for model_name in MODEL_NAMES:
        result = infer_one_model(ds, indices, fold, model_name, device, out_dir)
        mrows, crows, calrows, cache = result
        all_metrics.extend(mrows)
        all_conf.extend(crows)
        all_cal.extend(calrows)
        cache_by_model[model_name] = cache

    metrics = pd.DataFrame(all_metrics)
    confidence = pd.DataFrame(all_conf)
    calibration = pd.DataFrame(all_cal)
    overlap = pd.DataFrame(aggregate_error_overlap(cache_by_model, fold))

    csv_dir = out_dir / "csv"
    metrics.to_csv(csv_dir / "patient_metrics.csv", index=False, encoding="utf-8-sig")
    confidence.to_csv(csv_dir / "confidence_by_patient.csv", index=False, encoding="utf-8-sig")
    calibration.to_csv(csv_dir / "calibration_by_patient_bin.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(csv_dir / "error_overlap.csv", index=False, encoding="utf-8-sig")

    # Fold×modelの要約。画素指標は患者の各pixelを全症例で連結したmicro値ではなく、
    # patient-level指標の平均/中央値としてまとめる。
    summary = metrics.groupby("model", as_index=False).agg(
        patient_count=("patient_id", "nunique"),
        mean_IoU=("IoU", "mean"),
        median_IoU=("IoU", "median"),
        std_IoU=("IoU", "std"),
        mean_Dice=("Dice", "mean"),
        mean_Precision=("Precision", "mean"),
        mean_Recall=("Recall", "mean"),
        mean_Specificity=("Specificity", "mean"),
        mean_Accuracy=("Accuracy", "mean"),
        mean_Brier=("Brier_score", "mean"),
        mean_ECE=("ECE", "mean"),
        mean_correct_confidence=("mean_confidence_correct_pixels", "mean"),
        mean_incorrect_confidence=("mean_confidence_incorrect_pixels", "mean"),
        mean_high_confidence_error_fraction=("incorrect_confidence_ge_0_9_fraction", "mean"),
    )
    summary.to_csv(csv_dir / "model_summary.csv", index=False, encoding="utf-8-sig")

    conf_summary = confidence.groupby("model", as_index=False).agg(
        mean_probability_all=("mean_probability_all", "mean"),
        mean_probability_GT_tumor=("mean_probability_GT_tumor", "mean"),
        mean_probability_GT_background=("mean_probability_GT_background", "mean"),
        mean_confidence_correct=("mean_confidence_correct", "mean"),
        mean_confidence_incorrect=("mean_confidence_incorrect", "mean"),
        mean_FP_confidence=("FP_mean_confidence", "mean"),
        mean_FN_confidence=("FN_mean_confidence", "mean"),
        mean_incorrect_high_confidence_fraction=("incorrect_high_confidence_fraction", "mean"),
        mean_incorrect_pixel_fraction=("incorrect_pixel_fraction", "mean"),
    )
    conf_summary.to_csv(csv_dir / "confidence_summary.csv", index=False, encoding="utf-8-sig")

    save_fold_graphs(metrics, confidence, calibration, out_dir, fold)

    notes = [
        f"Fold: {fold}",
        f"Checkpoint: {CHECKPOINT_NAME}",
        f"Models: {MODEL_NAMES}",
        f"Prediction threshold: sigmoid >= {PRED_THRESHOLD}",
        f"Test patients evaluated: {len(indices)}",
        "All three models were applied to the same patient list regardless of patient size.",
        "Existing base.get_test_names() split was used. In the current project this represents the combined Validation/Test definition.",
        "Confidence on a predicted pixel class is p for positive predictions and 1-p for negative predictions.",
        "FP confidence is mean tumor probability on false-positive pixels.",
        "FN confidence is mean background confidence (1-p) on false-negative pixels.",
        "High-confidence error fraction is the fraction of incorrect pixels whose predicted-class confidence is >= 0.90.",
        "Patient-level summary values are macro averages across patients.",
    ]
    (out_dir / "analysis_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    return metrics, confidence, calibration, overlap, summary, conf_summary


def save_all_folds(results):
    out_dir = OUTPUT_ROOT / "all_folds"
    make_dirs(out_dir)

    metrics = pd.concat([r[0] for r in results], ignore_index=True)
    confidence = pd.concat([r[1] for r in results], ignore_index=True)
    calibration = pd.concat([r[2] for r in results], ignore_index=True)
    overlap = pd.concat([r[3] for r in results], ignore_index=True)

    metrics.to_csv(out_dir / "csv" / "patient_metrics_all_folds.csv", index=False, encoding="utf-8-sig")
    confidence.to_csv(out_dir / "csv" / "confidence_by_patient_all_folds.csv", index=False, encoding="utf-8-sig")
    calibration.to_csv(out_dir / "csv" / "calibration_all_folds.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(out_dir / "csv" / "error_overlap_all_folds.csv", index=False, encoding="utf-8-sig")

    fold_summary = metrics.groupby(["fold", "model"], as_index=False).agg(
        patient_count=("patient_id", "nunique"),
        mean_IoU=("IoU", "mean"),
        median_IoU=("IoU", "median"),
        std_IoU=("IoU", "std"),
        mean_Dice=("Dice", "mean"),
        mean_Precision=("Precision", "mean"),
        mean_Recall=("Recall", "mean"),
        mean_Accuracy=("Accuracy", "mean"),
        mean_Brier=("Brier_score", "mean"),
        mean_ECE=("ECE", "mean"),
        mean_correct_confidence=("mean_confidence_correct_pixels", "mean"),
        mean_incorrect_confidence=("mean_confidence_incorrect_pixels", "mean"),
        mean_high_confidence_error_fraction=("incorrect_confidence_ge_0_9_fraction", "mean"),
    )
    fold_summary.to_csv(out_dir / "csv" / "fold_model_summary.csv", index=False, encoding="utf-8-sig")

    # Fold別IoU
    fig, ax = plt.subplots(figsize=(9, 5))
    for model in MODEL_NAMES:
        sub = fold_summary[fold_summary.model == model].sort_values("fold")
        ax.plot(sub.fold, sub.mean_IoU, marker="o", linewidth=2, label=model)
    ax.set_xticks(FOLDS)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Mean patient IoU")
    ax.set_ylim(0, 1.02)
    ax.set_title("Mean IoU by fold and model")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "graphs" / "fold_iou_comparison.png", dpi=180)
    plt.close(fig)

    # Fold別誤予測確信度
    fig, ax = plt.subplots(figsize=(9, 5))
    for model in MODEL_NAMES:
        sub = fold_summary[fold_summary.model == model].sort_values("fold")
        ax.plot(sub.fold, sub.mean_incorrect_confidence, marker="o", linewidth=2, label=model)
    ax.set_xticks(FOLDS)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Mean confidence on incorrect pixels")
    ax.set_ylim(0, 1)
    ax.set_title("Incorrect-pixel confidence by fold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "graphs" / "fold_incorrect_confidence.png", dpi=180)
    plt.close(fig)

    # Fold別高確信度誤り
    fig, ax = plt.subplots(figsize=(9, 5))
    for model in MODEL_NAMES:
        sub = fold_summary[fold_summary.model == model].sort_values("fold")
        ax.plot(sub.fold, sub.mean_high_confidence_error_fraction, marker="o", linewidth=2, label=model)
    ax.set_xticks(FOLDS)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Fraction of incorrect pixels with confidence >= 0.90")
    ax.set_ylim(0, 1)
    ax.set_title("High-confidence errors by fold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "graphs" / "fold_high_confidence_errors.png", dpi=180)
    plt.close(fig)

    # Foldごとの箱ひげ図
    for col, title in [
        ("IoU", "IoU"), ("mean_confidence_correct_pixels", "Correct confidence"),
        ("mean_confidence_incorrect_pixels", "Incorrect confidence"),
        ("incorrect_confidence_ge_0_9_fraction", "High-confidence error fraction"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        data, labels = [], []
        for fold in FOLDS:
            for model in MODEL_NAMES:
                vals = metrics.loc[
                    (metrics.fold == fold) & (metrics.model == model), col
                ].dropna().values
                data.append(vals)
                labels.append(f"F{fold}\n{model}")
        ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_ylabel(title)
        ax.set_title(f"{title}: model and fold comparison")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(out_dir / "graphs" / f"{col}_all_folds_boxplot.png", dpi=180)
        plt.close(fig)

    # 全Fold平均をモデル別に集約（Fold平均の単純平均）
    overall = fold_summary.groupby("model", as_index=False).agg(
        fold_count=("fold", "nunique"),
        mean_IoU_across_folds=("mean_IoU", "mean"),
        mean_Dice_across_folds=("mean_Dice", "mean"),
        mean_incorrect_confidence_across_folds=("mean_incorrect_confidence", "mean"),
        mean_high_confidence_error_across_folds=("mean_high_confidence_error_fraction", "mean"),
    )
    overall.to_csv(out_dir / "csv" / "overall_model_summary.csv", index=False, encoding="utf-8-sig")


def main():
    global MANIFEST
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not Path(base.MANIFEST_PATH).is_file():
        raise FileNotFoundError(f"split_manifest.json not found: {base.MANIFEST_PATH}")

    with open(base.MANIFEST_PATH, "r", encoding="utf-8") as f:
        MANIFEST = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Folds: {FOLDS}")
    print(f"Models: {MODEL_NAMES}")
    print(f"Checkpoint: {CHECKPOINT_NAME}")
    print(f"Threshold: {PRED_THRESHOLD}")

    # 元コードと同一の患者Dataset・前処理を利用
    all_pairs = base.get_valid_pairs()
    ds, name_to_idx = base.build_patient_dataset(all_pairs)

    results = []
    for fold in FOLDS:
        results.append(run_fold(fold, ds, name_to_idx, device))

    save_all_folds(results)
    print("\n===== Analysis complete =====")
    print(f"Output: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
