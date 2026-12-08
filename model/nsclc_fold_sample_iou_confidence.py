# -*- coding: utf-8 -*-
"""
Foldごとの同一患者IoU・予測確信度分析
元の nsclc_iou_analysis_3ch_5fold_test_labels.py と同じモデル/Dataset/前処理を使用。
既存の出力ファイルは変更せず、新しい出力フォルダだけに保存する。

実行:
  cd <project_root>/model
  python nsclc_fold_sample_iou_confidence.py

"""
import json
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


# =========================
# Analysis settings
# =========================
FOLDS = list(base.FOLDS_TO_ANALYZE)   # 元コードでは [1, 2, 3]
PRED_THRESHOLD = base.THRESHOLD       # sigmoid二値化閾値: 0.5
LOW_IOU = base.LOW_IOU_THRESHOLD     # Low: IoU < 0.5
HIGH_IOU = base.HIGH_IOU_THRESHOLD   # High: IoU >= 0.7
BATCH_SIZE = base.BATCH_SIZE
NUM_WORKERS = base.NUM_WORKERS

OUTPUT_DIR = Path("output") / "fold_sample_iou_confidence"
HEATMAP_DIR = OUTPUT_DIR / "confidence_heatmaps"

# 全症例×全Foldの画像保存は容量が大きくなるため、
# Fold間IoUの変動が大きい症例を優先して保存する。
SAVE_HEATMAPS = True
MAX_HEATMAP_PATIENTS = 50
MIN_IOU_RANGE_FOR_HEATMAP = 0.15


def iou_score(pred, target):
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, target).sum() / union)


def iou_group(value):
    if value < LOW_IOU:
        return "Low"
    if value < HIGH_IOU:
        return "Middle"
    return "High"


def get_role_maps(manifest):
    """患者ごとに各FoldのTrain/Test所属を記録する。"""
    roles = {}
    for fold in FOLDS:
        train_names = base.get_train_names(manifest, fold)
        test_names = base.get_validation_names(manifest, fold)  # valをTest扱い
        overlap = train_names & test_names
        if overlap:
            raise RuntimeError(f"Fold {fold}: Train/Test重複: {sorted(overlap)[:5]}")
        for name in train_names:
            roles.setdefault(name, {})[fold] = "Train"
        for name in test_names:
            roles.setdefault(name, {})[fold] = "Test"
    return roles


def save_confidence_figure(patient_id, fold, image, target, probability, iou, path):
    """3ch画像・正解・確信度・予測・重ね合わせを保存。"""
    img = np.asarray(image)
    # 表示用背景は3chの平均。学習時の正規化画像をそのまま表示する。
    if img.ndim == 3 and img.shape[0] == 3:
        background = np.moveaxis(img, 0, -1)
        background = np.clip(background, 0, 1)
    else:
        background = np.squeeze(img)

    pred = probability > PRED_THRESHOLD
    fig, axes = plt.subplots(1, 5, figsize=(19, 4))
    axes[0].imshow(background if background.ndim == 2 else background[:, :, 1],
                   cmap="gray" if background.ndim == 2 else None)
    axes[0].set_title("Input image")
    axes[1].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")
    im = axes[2].imshow(probability, cmap="turbo", vmin=0, vmax=1)
    axes[2].set_title("Sigmoid confidence")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title(f"Prediction (>{PRED_THRESHOLD})")
    axes[4].imshow(background if background.ndim == 2 else background[:, :, 1],
                   cmap="gray" if background.ndim == 2 else None)
    axes[4].imshow(target, cmap="Greens", alpha=0.35)
    axes[4].imshow(pred, cmap="Reds", alpha=0.35)
    axes[4].set_title("GT green / Pred red")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{patient_id} | Fold {fold} | IoU={iou:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all_fold_inference(ds, name_to_idx, roles, device):
    """
    全患者を各Foldモデルに入力する。
    そのFoldにおけるTrain/Test所属はrole列で区別する。
    """
    rows = []
    confidence_rows = []
    heatmap_payloads = {}

    all_indices = list(range(len(ds)))
    all_meta_names = [base._normalize_name(m["name"]) for m in ds.meta]

    for fold in FOLDS:
        print(f"\n===== Fold {fold}: 全患者を推論 =====")
        for group_name, (lo, hi) in zip(base.GROUP_NAMES, base.GROUP_BOUNDS):
            model_path = base.CV_ROOT / f"fold_{fold:02d}" / group_name / "best_model.pth"
            if not model_path.is_file():
                warnings.warn(f"モデルが見つかりません: {model_path}")
                continue

            indices = [
                i for i in all_indices
                if lo <= int(ds.meta[i]["patient_max_size"]) < hi
            ]
            if not indices:
                continue

            model = base.load_model(model_path, device)
            loader = DataLoader(
                Subset(ds, indices), batch_size=BATCH_SIZE,
                shuffle=False, num_workers=NUM_WORKERS
            )

            with torch.no_grad():
                for images, masks, names, sizes in loader:
                    logits = model(images.to(device))
                    probs = torch.sigmoid(logits).detach().cpu().numpy()
                    targets = masks.numpy() > 0.5
                    image_np = images.numpy()

                    for j, raw_name in enumerate(names):
                        patient_id = base._normalize_name(raw_name)
                        prob = np.squeeze(probs[j]).astype(np.float32)
                        target = np.squeeze(targets[j]).astype(bool)
                        pred = prob > PRED_THRESHOLD
                        iou = iou_score(pred, target)
                        role = roles.get(patient_id, {}).get(fold, "NotInSplit")

                        rows.append({
                            "patient_id": patient_id,
                            "fold": fold,
                            "role": role,
                            "model_group": group_name,
                            "patient_max_size": int(sizes[j]),
                            "IoU": iou,
                            "iou_group": iou_group(iou),
                        })

                        # 確信度分布: 全画素・GT腫瘍内・GT背景
                        gt_values = prob[target]
                        bg_values = prob[~target]
                        confidence_rows.append({
                            "patient_id": patient_id,
                            "fold": fold,
                            "role": role,
                            "confidence_mean_all": float(prob.mean()),
                            "confidence_std_all": float(prob.std()),
                            "confidence_mean_gt_tumor": float(gt_values.mean()) if gt_values.size else np.nan,
                            "confidence_mean_gt_background": float(bg_values.mean()) if bg_values.size else np.nan,
                            "confidence_fraction_0_1": float((prob < 0.1).mean()),
                            "confidence_fraction_1_3": float(((prob >= 0.1) & (prob < 0.3)).mean()),
                            "confidence_fraction_3_5": float(((prob >= 0.3) & (prob < 0.5)).mean()),
                            "confidence_fraction_5_7": float(((prob >= 0.5) & (prob < 0.7)).mean()),
                            "confidence_fraction_7_9": float(((prob >= 0.7) & (prob < 0.9)).mean()),
                            "confidence_fraction_9_1": float((prob >= 0.9).mean()),
                        })

                        # ヒートマップ用データは後で選定するため保持
                        heatmap_payloads[(patient_id, fold)] = (
                            image_np[j], target, prob, iou
                        )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"Fold {fold} / {group_name}: {len(indices)} patients")

    if not rows:
        raise RuntimeError("推論結果がありません。モデル配置とパスを確認してください。")

    return pd.DataFrame(rows), pd.DataFrame(confidence_rows), heatmap_payloads


def build_patient_fold_wide(metrics):
    """同じ患者をFold列で横持ちにし、最大差・標準偏差・群の変化を計算。"""
    iou_wide = metrics.pivot_table(
        index="patient_id", columns="fold", values="IoU", aggfunc="first"
    )
    iou_wide.columns = [f"Fold{int(c)}_IoU" for c in iou_wide.columns]

    role_wide = metrics.pivot_table(
        index="patient_id", columns="fold", values="role", aggfunc="first"
    )
    role_wide.columns = [f"Fold{int(c)}_role" for c in role_wide.columns]

    out = iou_wide.join(role_wide, how="outer").reset_index()
    iou_cols = [f"Fold{f}_IoU" for f in FOLDS if f"Fold{f}_IoU" in out.columns]
    values = out[iou_cols]
    out["evaluated_fold_count"] = values.count(axis=1)
    out["IoU_mean_across_folds"] = values.mean(axis=1)
    out["IoU_std_across_folds"] = values.std(axis=1, ddof=0)
    out["IoU_min_across_folds"] = values.min(axis=1)
    out["IoU_max_across_folds"] = values.max(axis=1)
    out["IoU_range_across_folds"] = out["IoU_max_across_folds"] - out["IoU_min_across_folds"]

    def group_change(row):
        vals = [iou_group(v) for v in row[iou_cols].dropna().tolist()]
        return len(set(vals)) > 1 if vals else False

    out["IoU_group_changes_across_folds"] = out.apply(group_change, axis=1)
    return out


def make_group_ratio(metrics):
    grouped = metrics[metrics["role"].isin(["Train", "Test"])].copy()
    grouped["n"] = 1
    counts = grouped.groupby(["role", "fold", "iou_group"], observed=False).size()
    totals = grouped.groupby(["role", "fold"]).size()
    out = counts.rename("count").reset_index()
    out["total"] = out.apply(lambda r: int(totals.loc[(r["role"], r["fold"])]), axis=1)
    out["ratio"] = out["count"] / out["total"]
    return out


def save_confidence_distribution(confidence_df):
    """Fold×role別のピクセル確信度ヒストグラムを保存。"""
    for role in ("Train", "Test"):
        sub = confidence_df[confidence_df.role == role]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        # 症例ごとの平均確信度をFold別に比較
        for fold in FOLDS:
            vals = sub.loc[sub.fold == fold, "confidence_mean_all"].dropna()
            if len(vals):
                ax.hist(vals, bins=np.linspace(0, 1, 21), alpha=0.35,
                        label=f"Fold {fold}", density=True)
        ax.set_xlabel("Mean sigmoid output per sample")
        ax.set_ylabel("Density")
        ax.set_title(f"{role}: distribution of sample-wise mean confidence")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{role.lower()}_confidence_distribution.png", dpi=180)
        plt.close(fig)

    # 各患者Foldの全ピクセル確信度要約（平均/GT領域別）はCSVに出力済み。
    # ここでは症例単位の平均値をFold×role別に箱ひげ図化。
    fig, ax = plt.subplots(figsize=(9, 5))
    labels, data = [], []
    for role in ("Train", "Test"):
        for fold in FOLDS:
            vals = confidence_df.loc[
                (confidence_df.role == role) & (confidence_df.fold == fold),
                "confidence_mean_all"
            ].dropna().values
            labels.append(f"{role}\nFold{fold}")
            data.append(vals)
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean sigmoid output per sample")
    ax.set_title("Sample-wise mean confidence by split and fold")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confidence_mean_by_fold_role.png", dpi=180)
    plt.close(fig)


def save_selected_heatmaps(wide, payloads):
    if not SAVE_HEATMAPS:
        return
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    selected = wide.sort_values(
        ["IoU_group_changes_across_folds", "IoU_range_across_folds"],
        ascending=[False, False]
    )
    selected = selected[
        (selected["IoU_range_across_folds"] >= MIN_IOU_RANGE_FOR_HEATMAP)
        | selected["IoU_group_changes_across_folds"]
    ].head(MAX_HEATMAP_PATIENTS)

    saved = 0
    for patient_id in selected["patient_id"]:
        for fold in FOLDS:
            key = (patient_id, fold)
            if key not in payloads:
                continue
            image, target, prob, iou = payloads[key]
            safe_name = str(patient_id).replace("/", "_").replace("\\", "_")
            path = HEATMAP_DIR / f"{safe_name}_fold{fold}.png"
            save_confidence_figure(patient_id, fold, image, target, prob, iou, path)
            saved += 1
    print(f"確信度ヒートマップ保存数: {saved}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not base.MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"split_manifest.json がありません: {base.MANIFEST_PATH}")

    with open(base.MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Fold: {FOLDS}")
    print(f"IoU groups: Low < {LOW_IOU}, Middle < {HIGH_IOU}, High >= {HIGH_IOU}")
    print("valはTestとして集計します。")

    all_pairs = base.get_valid_pairs()
    ds, name_to_idx = base.build_patient_dataset(all_pairs)
    roles = get_role_maps(manifest)

    metrics, confidence, payloads = run_all_fold_inference(
        ds, name_to_idx, roles, device
    )
    wide = build_patient_fold_wide(metrics)
    ratios = make_group_ratio(metrics)

    # 患者×Foldの全結果。各FoldにおけるTrain/Test所属も明示。
    metrics.to_csv(OUTPUT_DIR / "sample_iou_long.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(OUTPUT_DIR / "sample_iou_fold_comparison.csv", index=False, encoding="utf-8-sig")
    ratios.to_csv(OUTPUT_DIR / "high_middle_low_iou_ratio.csv", index=False, encoding="utf-8-sig")
    confidence.to_csv(OUTPUT_DIR / "sample_confidence_statistics.csv", index=False, encoding="utf-8-sig")

    # 各Foldのrole別IoU要約
    summary = metrics[metrics.role.isin(["Train", "Test"])].groupby(
        ["role", "fold"], as_index=False
    ).agg(
        sample_count=("patient_id", "nunique"),
        mean_IoU=("IoU", "mean"),
        median_IoU=("IoU", "median"),
        std_IoU=("IoU", "std"),
        min_IoU=("IoU", "min"),
        max_IoU=("IoU", "max"),
    )
    summary.to_csv(OUTPUT_DIR / "iou_summary_by_fold_role.csv", index=False, encoding="utf-8-sig")

    save_confidence_distribution(confidence)
    save_selected_heatmaps(wide, payloads)

    # 実行条件・注意点
    notes = [
        "val is treated as Test.",
        f"Folds: {FOLDS}",
        f"Prediction threshold: sigmoid > {PRED_THRESHOLD}",
        f"IoU groups: Low < {LOW_IOU}; Middle >= {LOW_IOU} and < {HIGH_IOU}; High >= {HIGH_IOU}",
        "Every available patient is inferred by every available fold model.",
        "role indicates whether that patient belongs to that fold's Train or Test split.",
        "A Test patient evaluated by another fold model may have been used for training that other model; those cross-fold values are descriptive only, not independent Test performance.",
        "Heatmaps are saved for up to the configured number of patients with large fold-to-fold IoU variation or IoU-group changes.",
    ]
    (OUTPUT_DIR / "analysis_notes.txt").write_text("\\n".join(notes) + "\\n", encoding="utf-8")

    print("\\n===== Analysis complete =====")
    print(summary.to_string(index=False))
    print(f"Output: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
