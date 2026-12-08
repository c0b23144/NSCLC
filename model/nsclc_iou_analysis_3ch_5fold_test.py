# -*- coding: utf-8 -*-
"""
NSCLC 3ch / 5-fold IoU analysis
- Uses fold_01..fold_03 best_model.pth
- One maximum-tumor-area slice per validation patient
- IoU is the primary endpoint; Precision/Recall/Accuracy are supplementary
- Feature names and statistical-result columns are Japanese
- Output directory and CSV filenames remain English

Run from the project root:
    python model/nsclc_iou_analysis_3ch.py

Important:
The outer-fold validation patients must not be used to select the best checkpoint
if the resulting metrics are to be interpreted as an unbiased CV estimate.
The existing training routine appears to select best_model.pth using validation
loss on the same fold's validation set; therefore results should be described
as exploratory/optimistic unless checkpoint selection is moved to an inner split.
"""

import os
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
from matplotlib import font_manager

from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import mannwhitneyu, kruskal, spearmanr

from TransAttUnet import UNet_Attention_Transformer_Multiscale
from nsclc_train_by_size3_3ch import (
    NSCLCSliceDataset,
    IMAGES_DIR,
    LABELS_DIR,
    TARGET_SIZE,
)

# =========================================================
# Settings
# =========================================================
PROJECT_ROOT = Path("/workspace")
CV_ROOT = PROJECT_ROOT / "checkpoints_by_all_size_3ch" / "cv_5fold"
MANIFEST_PATH = CV_ROOT / "split_manifest.json"
OUTPUT_DIR = Path("output") / "size_weight_iou_analysis2_5fold"

FOLDS_TO_ANALYZE = [1, 2, 3]  # Add 4, 5 after those folds finish training
GROUP_NAMES = ["35-919px", "919-1804px", "1804-10652px"]
GROUP_BOUNDS = [(0, 919), (919, 1804), (1804, float("inf"))]
SIZE_LABELS = ["Small", "Middle", "Large"]
BATCH_SIZE = 8
NUM_WORKERS = 0
THRESHOLD = 0.5
LOW_IOU_THRESHOLD = 0.5    # unchanged from the existing code
HIGH_IOU_THRESHOLD = 0.7   # unchanged from the existing code
FDR_ALPHA = 0.05
RING_ITERATIONS = 5

# The old code silently dropped the 'tumor_size' feature (merge produced
# tumor_size_x / tumor_size_y). False: tumor_size is included (53 features,
# as intended). True: reproduce the old Validation q-values exactly (52 features).
LEGACY_TEST_COMPAT = False

SIZE_STRATA = ["All", "Small", "Middle", "Large"]
MIN_N_PER_GROUP_REPRO = 3   # Low and High each need >= this many to count a fold
REPRO_MIN_SIG_FOLDS = 2     # >= this many folds q<alpha in the majority direction

FEATURE_JA = {
    "tumor_size": "最大スライス腫瘍面積（元画像px）",
    "mask_area_512": "腫瘍面積（512px画像）",
    "perimeter": "周囲長",
    "equivalent_diameter": "等価直径",
    "major_axis_length": "長軸長",
    "minor_axis_length": "短軸長",
    "bbox_width": "外接矩形幅",
    "bbox_height": "外接矩形高さ",
    "bbox_area": "外接矩形面積",
    "aspect_ratio": "アスペクト比",
    "circularity": "円形度",
    "eccentricity": "偏心率",
    "solidity": "充実度（Solidity）",
    "extent": "領域占有率（Extent）",
    "tumor_occupancy": "画像内腫瘍占有率",
    "component_count": "連結成分数",
    "largest_component_ratio": "最大連結成分面積比",
    "perimeter_area_ratio": "周囲長／面積比",
    "convexity": "凸包面積比",
    "boundary_complexity": "境界複雑度",
    "ch1_tumor_mean": "縦隔条件・腫瘍内平均",
    "ch1_tumor_std": "縦隔条件・腫瘍内標準偏差",
    "ch1_tumor_median": "縦隔条件・腫瘍内中央値",
    "ch1_tumor_q25": "縦隔条件・腫瘍内25％点",
    "ch1_tumor_q75": "縦隔条件・腫瘍内75％点",
    "ch1_tumor_min": "縦隔条件・腫瘍内最小値",
    "ch1_tumor_max": "縦隔条件・腫瘍内最大値",
    "ch1_tumor_cv": "縦隔条件・腫瘍内変動係数",
    "ch1_ring_mean": "縦隔条件・周囲領域平均",
    "ch1_ring_std": "縦隔条件・周囲領域標準偏差",
    "ch1_tumor_ring_diff": "縦隔条件・腫瘍内外平均差",
    "ch2_tumor_mean": "肺野条件・腫瘍内平均",
    "ch2_tumor_std": "肺野条件・腫瘍内標準偏差",
    "ch2_tumor_median": "肺野条件・腫瘍内中央値",
    "ch2_tumor_q25": "肺野条件・腫瘍内25％点",
    "ch2_tumor_q75": "肺野条件・腫瘍内75％点",
    "ch2_tumor_min": "肺野条件・腫瘍内最小値",
    "ch2_tumor_max": "肺野条件・腫瘍内最大値",
    "ch2_tumor_cv": "肺野条件・腫瘍内変動係数",
    "ch2_ring_mean": "肺野条件・周囲領域平均",
    "ch2_ring_std": "肺野条件・周囲領域標準偏差",
    "ch2_tumor_ring_diff": "肺野条件・腫瘍内外平均差",
    "ch3_tumor_mean": "全範囲条件・腫瘍内平均",
    "ch3_tumor_std": "全範囲条件・腫瘍内標準偏差",
    "ch3_tumor_median": "全範囲条件・腫瘍内中央値",
    "ch3_tumor_q25": "全範囲条件・腫瘍内25％点",
    "ch3_tumor_q75": "全範囲条件・腫瘍内75％点",
    "ch3_tumor_min": "全範囲条件・腫瘍内最小値",
    "ch3_tumor_max": "全範囲条件・腫瘍内最大値",
    "ch3_tumor_cv": "全範囲条件・腫瘍内変動係数",
    "ch3_ring_mean": "全範囲条件・周囲領域平均",
    "ch3_ring_std": "全範囲条件・周囲領域標準偏差",
    "ch3_tumor_ring_diff": "全範囲条件・腫瘍内外平均差",
}
FEATURE_COLUMNS = list(FEATURE_JA.keys())
METRIC_COLUMNS = ["IoU", "Precision", "Recall", "Accuracy"]

# Statistical-result column names (Japanese, as in the existing output)
C_FEAT = "特徴量"
C_NLOW, C_NMID, C_NHIGH = "Low IoU群_人数", "Middle IoU群_人数", "High IoU群_人数"
C_MW_P = "Low対High_MannWhitney_p値"
C_MW_Q = "Low対High_FDR補正p値"
C_MW_SIG = "Low対High_有意差"
C_RB = "Low対High_効果量r(rank-biserial, +はLow>High)"
C_DIR = "Low対High_大小方向"
C_DIR_SIG = "Low対High_有意な方向"
C_KW_P = "3群_KruskalWallis_p値"
C_KW_Q = "3群_FDR補正p値"
C_KW_SIG = "3群_有意差"
C_EPS = "3群_効果量ε二乗"


# =========================================================
# Plot font handling (Japanese labels if a CJK font exists)
# =========================================================
def setup_japanese_font():
    candidates = ["Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "IPAGothic",
                  "TakaoGothic", "VL Gothic", "Yu Gothic", "Meiryo", "Hiragino Sans"]
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["axes.unicode_minus"] = False
    for c in candidates:
        if c in names:
            plt.rcParams["font.family"] = c
            return True
    try:
        import japanize_matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


JP_FONT_OK = setup_japanese_font()


def plot_label(key):
    return FEATURE_JA.get(key, key) if JP_FONT_OK else key


# =========================================================
# Manifest / pairs
# =========================================================
def get_valid_pairs():
    pairs = []
    for filename in sorted(os.listdir(IMAGES_DIR)):
        if not filename.endswith(".nii.gz"):
            continue
        image_path = os.path.join(IMAGES_DIR, filename)
        label_path = os.path.join(LABELS_DIR, filename)
        if os.path.isfile(label_path):
            pairs.append({"image": image_path, "label": label_path, "name": filename})
    return pairs


def _normalize_name(value):
    return os.path.basename(str(value))


def _find_fold_node(manifest, fold_number):
    fold_keys = [f"fold_{fold_number:02d}", str(fold_number), f"fold{fold_number}"]
    folds = manifest.get("folds", manifest) if isinstance(manifest, dict) else manifest
    if isinstance(folds, list):
        for item in folds:
            if not isinstance(item, dict):
                continue
            fnum = item.get("fold", item.get("fold_id", item.get("fold_number")))
            if str(fnum).replace("fold_", "").replace("fold", "").zfill(2) == f"{fold_number:02d}":
                return item
    elif isinstance(folds, dict):
        for key in fold_keys:
            if key in folds:
                return folds[key]
    raise ValueError(f"Fold {fold_number} が {MANIFEST_PATH} から見つかりません。")


def _names_from_node(node, keys, fold_number, what):
    val = None
    for key in keys:
        if key in node:
            val = node[key]
            break
    if val is None:
        raise ValueError(f"Fold {fold_number} の{what}患者リストが見つかりません。")
    names = set()
    for item in val:
        if isinstance(item, dict):
            item = item.get("name", item.get("patient", item.get("case", item.get("filename"))))
        if item is not None:
            names.add(_normalize_name(item))
    return names


def get_test_names(manifest, fold_number):
    node = _find_fold_node(manifest, fold_number)
    return _names_from_node(
        node, ("validation_patients", "val", "valid", "validation", "val_patients",
               "validation_patients", "test"), fold_number, "検証")


def get_train_names(manifest, fold_number):
    node = _find_fold_node(manifest, fold_number)
    return _names_from_node(node, ("train_patients", "train"), fold_number, "学習")


# =========================================================
# Features / metrics
# =========================================================
def mask_features(mask, image_3ch, tumor_size):
    mask = np.asarray(mask, dtype=bool)
    image_3ch = np.asarray(image_3ch, dtype=np.float32)
    h, w = mask.shape
    area = int(mask.sum())
    result = {"tumor_size": int(tumor_size), "mask_area_512": area}
    if area == 0:
        return {k: np.nan for k in FEATURE_COLUMNS}
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    perimeter_mask = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3)))
    perimeter = float(perimeter_mask.sum())
    coords = np.column_stack([xs.astype(float), ys.astype(float)])
    if len(coords) >= 2:
        cov = np.cov(coords, rowvar=False)
        eig = np.maximum(np.linalg.eigvalsh(cov), 0)
        major = float(4 * np.sqrt(eig[-1]))
        minor = float(4 * np.sqrt(eig[0]))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - eig[0] / eig[-1]))) if eig[-1] > 0 else 0.0
    else:
        major = minor = eccentricity = 0.0
    try:
        hull = ConvexHull(coords) if len(coords) >= 3 else None
        hull_area = float(hull.volume) if hull is not None else np.nan
    except (QhullError, ValueError):
        hull_area = np.nan
    solidity = area / hull_area if np.isfinite(hull_area) and hull_area > 0 else np.nan
    labels, n_components = ndimage.label(mask)
    component_sizes = np.bincount(labels.ravel())[1:]
    largest_ratio = float(component_sizes.max() / area) if len(component_sizes) else np.nan
    dilated = ndimage.binary_dilation(mask, iterations=RING_ITERATIONS)
    ring = dilated & ~mask
    circularity = 4.0 * np.pi * area / (perimeter ** 2) if perimeter > 0 else np.nan
    result.update({
        "perimeter": perimeter,
        "equivalent_diameter": float(np.sqrt(4 * area / np.pi)),
        "major_axis_length": major,
        "minor_axis_length": minor,
        "bbox_width": int(bw),
        "bbox_height": int(bh),
        "bbox_area": int(bw * bh),
        "aspect_ratio": float(max(bw, bh) / max(1, min(bw, bh))),
        "circularity": circularity,
        "eccentricity": eccentricity,
        "solidity": solidity,
        "extent": float(area / (bw * bh)),
        "tumor_occupancy": float(area / (h * w)),
        "component_count": int(n_components),
        "largest_component_ratio": largest_ratio,
        "perimeter_area_ratio": float(perimeter / area),
        "convexity": float(area / hull_area) if np.isfinite(hull_area) and hull_area > 0 else np.nan,
        "boundary_complexity": float(perimeter / np.sqrt(area)) if area > 0 else np.nan,
    })
    for ch in range(3):
        vals = image_3ch[ch][mask]
        ring_vals = image_3ch[ch][ring] if ring.any() else np.array([])
        mean = float(vals.mean())
        std = float(vals.std())
        result.update({
            f"ch{ch+1}_tumor_mean": mean,
            f"ch{ch+1}_tumor_std": std,
            f"ch{ch+1}_tumor_median": float(np.median(vals)),
            f"ch{ch+1}_tumor_q25": float(np.percentile(vals, 25)),
            f"ch{ch+1}_tumor_q75": float(np.percentile(vals, 75)),
            f"ch{ch+1}_tumor_min": float(vals.min()),
            f"ch{ch+1}_tumor_max": float(vals.max()),
            f"ch{ch+1}_tumor_cv": float(std / abs(mean)) if abs(mean) > 1e-8 else np.nan,
            f"ch{ch+1}_ring_mean": float(ring_vals.mean()) if ring_vals.size else np.nan,
            f"ch{ch+1}_ring_std": float(ring_vals.std()) if ring_vals.size else np.nan,
            f"ch{ch+1}_tumor_ring_diff": float(mean - ring_vals.mean()) if ring_vals.size else np.nan,
        })
    return result


def compute_metrics(pred, target):
    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    tn = int(np.logical_and(~pred, ~target).sum())
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {"IoU": iou, "Precision": precision, "Recall": recall, "Accuracy": accuracy}


def assign_size_group(series):
    return pd.cut(series, bins=[-np.inf, GROUP_BOUNDS[0][1], GROUP_BOUNDS[1][1], np.inf],
                  labels=SIZE_LABELS, right=False).astype(str)


# =========================================================
# Dataset / inference (shared for Train and Validation)
# =========================================================
def build_patient_dataset(all_pairs):
    """One max-area slice per patient (mode='max') for ALL patients, once.

    Features and images are per-patient and deterministic, so building one
    dataset for everybody is identical to building one per fold/split."""
    ds = NSCLCSliceDataset(all_pairs, mode="max", target_size=TARGET_SIZE)
    names = [_normalize_name(m["name"]) for m in ds.meta]
    if len(set(names)) != len(names):
        raise RuntimeError("mode='max' Dataset内で患者名が重複しています。")
    for m in ds.meta:  # model assignment invariant to GROUP_BY (see docstring)
        assert int(m["tumor_size"]) == int(m["patient_max_size"]), \
            f"max slice で tumor_size != patient_max_size: {m['name']}"
    return ds, {n: i for i, n in enumerate(names)}


def compute_all_features(ds):
    rows = []
    for i, meta in enumerate(ds.meta):
        image = ds.images[i].float().numpy()
        mask = ds.masks[i].squeeze().numpy() > 0
        rows.append({
            "patient_id": _normalize_name(meta["name"]),
            "patient_max_size": int(meta["patient_max_size"]),
            **mask_features(mask, image, meta["tumor_size"]),
        })
    return pd.DataFrame(rows)


def load_model(model_path, device):
    model = UNet_Attention_Transformer_Multiscale(n_channels=3, n_classes=1).to(device)
    state = torch.load(str(model_path), map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def infer_indices(model, ds, indices, device):
    out = []
    loader = DataLoader(Subset(ds, indices), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS)
    with torch.no_grad():
        for images, masks, names, sizes in loader:
            logits = model(images.to(device))
            preds = (torch.sigmoid(logits) > THRESHOLD).cpu().numpy()
            targets = masks.numpy() > 0.5
            for j, name in enumerate(names):
                out.append({
                    "patient_id": _normalize_name(name),
                    "tumor_size": int(sizes[j]),
                    **compute_metrics(preds[j].squeeze(), targets[j].squeeze()),
                })
    return out


def run_inference(ds, name_to_idx, manifest, device):
    """Returns metrics for both splits. Each (fold, group) model is loaded once
    and applied to that fold's validation AND training patients of that group."""
    rows = []
    expected = {}
    for fold in FOLDS_TO_ANALYZE:
        splits = {"test": get_test_names(manifest, fold),
                  "train": get_train_names(manifest, fold)}
        if splits["test"] & splits["train"]:
            raise RuntimeError(f"Fold {fold}: train と validation の患者が重複しています。")
        for split, names in splits.items():
            missing = sorted(n for n in names if n not in name_to_idx)
            if missing:
                warnings.warn(f"Fold {fold} {split}: Datasetに無い患者(腫瘍スライスなし等): {missing[:10]}")
            expected[(split, fold)] = sum(n in name_to_idx for n in names)

        for group_name, (lo, hi) in zip(GROUP_NAMES, GROUP_BOUNDS):
            model_path = CV_ROOT / f"fold_{fold:02d}" / group_name / "best_model.pth"
            if not model_path.is_file():
                print(f"[SKIP] 重みが見つかりません: {model_path}")
                continue
            idx_by_split = {}
            for split, names in splits.items():
                idx_by_split[split] = [
                    name_to_idx[n] for n in sorted(names)
                    if n in name_to_idx and lo <= int(ds.meta[name_to_idx[n]]["patient_max_size"]) < hi
                ]
            if not any(idx_by_split.values()):
                continue
            model = load_model(model_path, device)
            for split, idx in idx_by_split.items():
                if not idx:
                    continue
                for r in infer_indices(model, ds, idx, device):
                    rows.append({"split": split, "fold": fold, "model_group": group_name, **r})
                print(f"Fold {fold} / {group_name} / {split}: {len(idx)} patients")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("評価できるモデルがありません。best_model.pth の配置を確認してください。")
    metrics = pd.DataFrame(rows)
    for (split, fold), n_exp in expected.items():
        n_got = int(((metrics.split == split) & (metrics.fold == fold)).sum())
        if n_got != n_exp:
            warnings.warn(f"Fold {fold} {split}: 期待 {n_exp} 人 / 評価 {n_got} 人 (モデル欠落の可能性)")
    return metrics


def merge_features(metrics_df, features_df):
    """tumor_size is dropped from the metrics side before the merge so that the
    feature column 'tumor_size' survives (old code produced tumor_size_x/_y)."""
    m = metrics_df.drop(columns=["tumor_size"])
    out = m.merge(features_df, on="patient_id", how="left", validate="many_to_one")
    out["size_group"] = assign_size_group(out["patient_max_size"])
    expected_group = out["size_group"].map(dict(zip(SIZE_LABELS, GROUP_NAMES)))
    if (expected_group != out["model_group"]).any():
        raise RuntimeError("model_group と patient_max_size による size_group が一致しません。")
    return out


def pool_train_patients(train_df):
    """Each Train patient once: metrics averaged over folds where the patient
    was a training patient. Features / model group are fold-invariant."""
    if train_df.groupby("patient_id")["model_group"].nunique().max() != 1:
        raise RuntimeError("同一患者でモデル群がFold間で異なります。")
    agg = train_df.groupby("patient_id")[METRIC_COLUMNS].mean()
    n_f = train_df.groupby("patient_id")["fold"].nunique().rename("n_train_folds")
    base = (train_df.drop(columns=METRIC_COLUMNS + ["fold"])
            .drop_duplicates("patient_id").set_index("patient_id"))
    out = base.join(agg).join(n_f).reset_index()
    out.insert(0, "fold", "pooled")
    return out


# =========================================================
# Legacy statistics helpers (unchanged logic)
# =========================================================
def add_iou_group(df):
    out = df.copy()
    out["iou_group"] = np.select(
        [out["IoU"] < LOW_IOU_THRESHOLD, out["IoU"] < HIGH_IOU_THRESHOLD],
        ["Low", "Middle"],
        default="High",
    )
    return out


def safe_test(groups, test_func):
    valid = [np.asarray(x, dtype=float) for x in groups if len(x) >= 2]
    if len(valid) < 2:
        return np.nan
    try:
        return float(test_func(*valid))
    except (ValueError, TypeError):
        return np.nan


def fdr_bh(p_values, alpha=FDR_ALPHA):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    q = np.empty(n, dtype=float)
    q[order] = adjusted
    return q <= alpha, q


def significance_label(p):
    if pd.isna(p):
        return "判定不可"
    elif p < 0.001:
        return "有意差***"
    elif p < 0.01:
        return "有意差**"
    elif p < 0.05:
        return "有意差*"
    else:
        return "有意差なし"


def stat_frame(df):
    return df.drop(columns=["tumor_size"], errors="ignore") if LEGACY_TEST_COMPAT else df


def _apply_fdr(result, p_col, q_col, decision_col):
    valid = result[p_col].notna()
    result[q_col] = np.nan
    result[decision_col] = "判定不可"
    if valid.any():
        _, qvals = fdr_bh(result.loc[valid, p_col].values, alpha=FDR_ALPHA)
        result.loc[valid, q_col] = qvals
        result.loc[valid, decision_col] = [significance_label(q) for q in qvals]


def feature_statistics(df):
    """Legacy Low/Middle/High table (kept as-is; used for the existing Test output)."""
    rows = []
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        g = {name: df.loc[df.iou_group == name, col].dropna().astype(float).values
             for name in ["Low", "Middle", "High"]}
        low, mid, high = g["Low"], g["Middle"], g["High"]
        p_mw = np.nan
        if len(low) >= 2 and len(high) >= 2:
            try:
                p_mw = float(mannwhitneyu(low, high, alternative="two-sided").pvalue)
            except ValueError:
                pass
        p_kw = safe_test([low, mid, high], lambda *x: kruskal(*x).pvalue)
        rows.append({
            "特徴量": FEATURE_JA.get(col, col),
            "Low IoU群_人数": len(low),
            "Low IoU群_平均": np.mean(low) if len(low) else np.nan,
            "Low IoU群_中央値": np.median(low) if len(low) else np.nan,
            "Middle IoU群_人数": len(mid),
            "Middle IoU群_平均": np.mean(mid) if len(mid) else np.nan,
            "Middle IoU群_中央値": np.median(mid) if len(mid) else np.nan,
            "High IoU群_人数": len(high),
            "High IoU群_平均": np.mean(high) if len(high) else np.nan,
            "High IoU群_中央値": np.median(high) if len(high) else np.nan,
            "Low対High_MannWhitney_p値": p_mw,
            "3群_KruskalWallis_p値": p_kw,
        })
    result = pd.DataFrame(rows)
    _apply_fdr(result, "Low対High_MannWhitney_p値", "Low対High_FDR補正p値", "Low対High_有意差")
    _apply_fdr(result, "3群_KruskalWallis_p値", "3群_FDR補正p値", "3群_有意差")
    return result


def size_group_iou_statistics(df):
    rows = []
    groups = ["Small", "Middle", "Large"]
    vals = [df.loc[df.size_group == g, "IoU"].dropna().values for g in groups]
    try:
        p = float(kruskal(*[v for v in vals if len(v) >= 2]).pvalue) if sum(len(v) >= 2 for v in vals) >= 2 else np.nan
    except ValueError:
        p = np.nan
    rows.append({
        "比較": "腫瘍サイズ3群間のIoU",
        "Small_人数": len(vals[0]), "Small_IoU平均": np.mean(vals[0]) if len(vals[0]) else np.nan,
        "Middle_人数": len(vals[1]), "Middle_IoU平均": np.mean(vals[1]) if len(vals[1]) else np.nan,
        "Large_人数": len(vals[2]), "Large_IoU平均": np.mean(vals[2]) if len(vals[2]) else np.nan,
        "検定": "Kruskal-Wallis検定", "p値": p,
    })
    out = pd.DataFrame(rows)
    valid = out["p値"].notna()
    out["FDR補正p値"] = np.nan
    out["有意差"] = "判定不能"
    if valid.any():
        reject, qvals = fdr_bh(out.loc[valid, "p値"].values, alpha=FDR_ALPHA)
        out.loc[valid, "FDR補正p値"] = qvals
        out.loc[valid, "有意差"] = out.loc[valid, "FDR補正p値"].apply(significance_label)
    return out


def feature_iou_correlations(df):
    rows = []
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        sub = df[["IoU", col]].dropna()
        if len(sub) < 3 or sub[col].nunique() < 2:
            rho = p = np.nan
        else:
            rho, p = spearmanr(sub[col], sub["IoU"])
        rows.append({"特徴量": FEATURE_JA.get(col, col), "人数": len(sub),
                     "Spearman相関係数": rho, "p値": p})
    out = pd.DataFrame(rows)
    valid = out["p値"].notna()
    out["FDR補正p値"] = np.nan
    out["相関の有意性"] = "判定不能"
    out["相関方向"] = "判定不能"
    if valid.any():
        reject, qvals = fdr_bh(out.loc[valid, "p値"].values, alpha=FDR_ALPHA)
        out.loc[valid, "FDR補正p値"] = qvals
        for idx in out.index[valid]:
            if not reject[list(out.index[valid]).index(idx)]:
                out.loc[idx, "相関の有意性"] = "有意な相関なし"
            else:
                out.loc[idx, "相関の有意性"] = "有意な相関あり"
            rho = out.loc[idx, "Spearman相関係数"]
            out.loc[idx, "相関方向"] = "正の相関" if rho > 0 else ("負の相関" if rho < 0 else "相関なし")
    return out


def summarize(df, keys):
    if not keys:
        return pd.DataFrame([{
            "症例数": int(df["IoU"].count()), "IoU平均": df["IoU"].mean(),
            "IoU標準偏差": df["IoU"].std(), "IoU中央値": df["IoU"].median(),
            "IoU最小値": df["IoU"].min(), "IoU最大値": df["IoU"].max(),
            "適合率平均": df["Precision"].mean(), "再現率平均": df["Recall"].mean(),
            "正解率平均": df["Accuracy"].mean(),
        }])
    return df.groupby(keys, observed=False).agg(
        症例数=("IoU", "count"), IoU平均=("IoU", "mean"), IoU標準偏差=("IoU", "std"),
        IoU中央値=("IoU", "median"), IoU最小値=("IoU", "min"), IoU最大値=("IoU", "max"),
        適合率平均=("Precision", "mean"), 再現率平均=("Recall", "mean"),
        正解率平均=("Accuracy", "mean"),
    ).reset_index()


# =========================================================
# Extended statistics (effect sizes, direction, strata)
# =========================================================
def direction_label(r):
    if pd.isna(r):
        return "判定不可"
    if r > 0:
        return "Low群 > High群"
    if r < 0:
        return "High群 > Low群"
    return "差なし"


def feature_statistics_ext(df):
    """Same p-values / BH-q as feature_statistics, plus rank-biserial r
    (Low vs High) and epsilon-squared (Kruskal-Wallis) and direction."""
    rows = []
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        g = {name: df.loc[df.iou_group == name, col].dropna().astype(float).values
             for name in ["Low", "Middle", "High"]}
        low, mid, high = g["Low"], g["Middle"], g["High"]
        p_mw = r_rb = np.nan
        if len(low) >= 2 and len(high) >= 2:
            try:
                res = mannwhitneyu(low, high, alternative="two-sided")
                p_mw = float(res.pvalue)
                r_rb = float(2.0 * res.statistic / (len(low) * len(high)) - 1.0)
            except ValueError:
                pass
        p_kw = eps = np.nan
        valid = [x for x in (low, mid, high) if len(x) >= 2]
        if len(valid) >= 2:
            try:
                res = kruskal(*valid)
                p_kw = float(res.pvalue)
                n_tot = sum(len(x) for x in valid)
                eps = float(res.statistic / (n_tot - 1)) if n_tot > 1 else np.nan
            except (ValueError, TypeError):
                pass
        rows.append({
            "feature_key": col,
            C_FEAT: FEATURE_JA.get(col, col),
            C_NLOW: len(low),
            "Low IoU群_平均": np.mean(low) if len(low) else np.nan,
            "Low IoU群_中央値": np.median(low) if len(low) else np.nan,
            C_NMID: len(mid),
            "Middle IoU群_平均": np.mean(mid) if len(mid) else np.nan,
            "Middle IoU群_中央値": np.median(mid) if len(mid) else np.nan,
            C_NHIGH: len(high),
            "High IoU群_平均": np.mean(high) if len(high) else np.nan,
            "High IoU群_中央値": np.median(high) if len(high) else np.nan,
            C_MW_P: p_mw,
            C_RB: r_rb,
            C_DIR: direction_label(r_rb),
            C_KW_P: p_kw,
            C_EPS: eps,
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    _apply_fdr(result, C_MW_P, C_MW_Q, C_MW_SIG)
    _apply_fdr(result, C_KW_P, C_KW_Q, C_KW_SIG)
    result[C_DIR_SIG] = np.where(result[C_MW_Q] < FDR_ALPHA, result[C_DIR], "有意差なし")
    return result


def build_stats_long(frames):
    """frames: {fold_label(str): case dataframe}. One BH family per
    (fold, size stratum, test)."""
    out = []
    for fold_label, df in frames.items():
        for stratum in SIZE_STRATA:
            sub = df if stratum == "All" else df[df["size_group"] == stratum]
            if sub.empty:
                continue
            st = feature_statistics_ext(add_iou_group(stat_frame(sub)))
            if st.empty:
                continue
            st.insert(0, "size_stratum", stratum)
            st.insert(0, "fold", str(fold_label))
            out.append(st)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# =========================================================
# Train vs Test comparison and fold reproducibility
# =========================================================
def _slim(st, prefix):
    keep = [C_NLOW, C_NHIGH, C_RB, C_DIR, C_MW_P, C_MW_Q, C_MW_SIG, C_KW_Q, C_EPS]
    s = st[["fold", "size_stratum", "feature_key"] + keep].copy()
    return s.rename(columns={c: f"{prefix}_{c}" for c in keep})


def build_train_test_comparison(train_st, test_st):
    comp = _slim(train_st, "Train").merge(
        _slim(test_st, "Test"), on=["fold", "size_stratum", "feature_key"], how="outer")
    comp.insert(3, C_FEAT, comp["feature_key"].map(FEATURE_JA))
    tq, vq = comp[f"Train_{C_MW_Q}"], comp[f"Test_{C_MW_Q}"]
    tr, vr = comp[f"Train_{C_RB}"], comp[f"Test_{C_RB}"]
    comp["Train有意(q<0.05)"] = tq < FDR_ALPHA
    comp["Test有意(q<0.05)"] = vq < FDR_ALPHA
    same = tr.notna() & vr.notna() & (tr != 0) & (vr != 0) & (np.sign(tr) == np.sign(vr))
    comp["効果の方向一致"] = same
    comp["効果量差(Train-Test)"] = tr - vr
    ts, vs = comp["Train有意(q<0.05)"], comp["Test有意(q<0.05)"]
    conds = [tq.isna() & vq.isna(),
             ts & vs & same,
             ts & vs & ~same,
             ts & ~vs,
             ~ts & vs]
    labels = ["判定不可", "Train・Test共通で有意(同方向)", "Train・Test共通で有意(逆方向)",
              "Trainのみ有意", "Testのみ有意"]
    comp["判定"] = np.select(conds, labels, default="どちらも有意差なし")
    return comp


def reproducibility_one(st, prefix):
    folds = [str(f) for f in FOLDS_TO_ANALYZE]
    st = st[st["fold"].isin(folds)]
    rows = []
    for (stratum, key), g in st.groupby(["size_stratum", "feature_key"], sort=False):
        rec = {"size_stratum": stratum, "feature_key": key}
        r_ok, sig_sign = [], []
        for f in folds:
            row = g[g["fold"] == f]
            if row.empty:
                r = q = np.nan
                ok = False
            else:
                r, q = row[C_RB].iloc[0], row[C_MW_Q].iloc[0]
                ok = (row[C_NLOW].iloc[0] >= MIN_N_PER_GROUP_REPRO
                      and row[C_NHIGH].iloc[0] >= MIN_N_PER_GROUP_REPRO and pd.notna(r))
            rec[f"{prefix}_Fold{f}_効果量r"] = r
            rec[f"{prefix}_Fold{f}_q値"] = q
            if ok:
                r_ok.append(r)
                sig_sign.append(np.sign(r) if (pd.notna(q) and q < FDR_ALPHA) else 0)
        signs = np.sign(r_ok) if r_ok else np.array([])
        n_pos, n_neg = int((signs > 0).sum()), int((signs < 0).sum())
        maj = 1 if n_pos >= n_neg else -1
        n_eval = len(r_ok)
        n_sig_maj = int(sum(1 for s in sig_sign if s == maj and n_eval))
        all_same = n_eval >= 2 and (n_pos == 0 or n_neg == 0) and (n_pos + n_neg) == n_eval
        rec.update({
            f"{prefix}_評価可能Fold数": n_eval,
            f"{prefix}_Low>High方向のFold数": n_pos,
            f"{prefix}_High>Low方向のFold数": n_neg,
            f"{prefix}_有意(q<0.05)Fold数": int(sum(1 for s in sig_sign if s != 0)),
            f"{prefix}_多数方向で有意なFold数": n_sig_maj,
            f"{prefix}_効果量r平均": float(np.mean(r_ok)) if r_ok else np.nan,
            f"{prefix}_効果量r標準偏差": float(np.std(r_ok, ddof=1)) if len(r_ok) > 1 else np.nan,
            f"{prefix}_全Foldで同方向": bool(all_same),
            f"{prefix}_再現": bool(n_eval == len(folds) and all_same and n_sig_maj >= REPRO_MIN_SIG_FOLDS),
            f"{prefix}_多数方向": ("Low>High" if maj > 0 else "High>Low") if n_eval else "判定不可",
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def build_reproducibility(train_st, test_st):
    t = reproducibility_one(train_st, "Train")
    v = reproducibility_one(test_st, "Test")
    out = t.merge(v, on=["size_stratum", "feature_key"], how="outer")
    out.insert(2, C_FEAT, out["feature_key"].map(FEATURE_JA))
    both = out["Train_再現"].fillna(False).astype(bool) & out["Test_再現"].fillna(False).astype(bool)
    same_dir = out["Train_多数方向"] == out["Test_多数方向"]
    out["TrainTest両方で再現(同方向)"] = both & same_dir
    return out

def classify_test_only(comp, ratio=0.5, min_abs=0.1):
    """Testのみ有意の特徴量を、Trainの効果量で仕分ける。
    ratio / min_abs は目安の閾値(恣意的なので結果を見て調整)。"""
    c = comp.copy()
    tr, te = c[f"Train_{C_RB}"], c[f"Test_{C_RB}"]
    only = c["判定"] == "Testのみ有意"
    small_n = ((c[f"Train_{C_NLOW}"] < MIN_N_PER_GROUP_REPRO)
               | (c[f"Train_{C_NHIGH}"] < MIN_N_PER_GROUP_REPRO))
    opposite = tr.notna() & te.notna() & (np.sign(tr) != np.sign(te)) & (tr != 0)
    near_zero = tr.abs() < min_abs
    similar = (np.sign(tr) == np.sign(te)) & (tr.abs() >= ratio * te.abs()) & ~near_zero
    c["Testのみ_詳細"] = np.select(
        [~only, small_n, opposite, near_zero, similar],
        ["", "Train人数不足(判定不能)", "Test固有の疑い(Trainで逆方向)",
         "Test固有の疑い(Trainで効果ほぼ0)", "Trainでも同傾向(検出力の問題)"],
        default="Trainでは弱い(要確認)")
    return c

def bootstrap_delta_r(comp, train_frames, test_frames, n_boot=2000, seed=0, wide=0.8):
    """Testのみ有意の特徴量について Δr=r_train-r_test をブートストラップ(患者リサンプル)。
    Train/Testは同一Fold内で患者が独立なので別々にリサンプルする。pooledは対象外。"""
    rng = np.random.default_rng(seed)

    def r_of(df, key):
        g = add_iou_group(df)
        lo = g.loc[g.iou_group == "Low", key].dropna().values.astype(float)
        hi = g.loc[g.iou_group == "High", key].dropna().values.astype(float)
        if len(lo) < 2 or len(hi) < 2:
            return np.nan
        u = mannwhitneyu(lo, hi, alternative="two-sided").statistic
        return 2.0 * u / (len(lo) * len(hi)) - 1.0

    def boot(df, key):
        n = len(df)
        out = np.full(n_boot, np.nan)
        for b in range(n_boot):
            out[b] = r_of(df.iloc[rng.integers(0, n, n)], key)
        return out

    rows = []
    target = comp[(comp["判定"] == "Testのみ有意") & (comp["fold"] != "pooled")]
    for _, r in target.iterrows():
        f, stratum, key = r["fold"], r["size_stratum"], r["feature_key"]
        tr = stat_frame(train_frames[f])
        te = stat_frame(test_frames[f])
        if stratum != "All":
            tr, te = tr[tr.size_group == stratum], te[te.size_group == stratum]
        r_tr, r_te = r_of(tr, key), r_of(te, key)
        d = boot(tr, key) - boot(te, key)
        valid = np.isfinite(d)
        if valid.sum() < n_boot * 0.5 or not np.isfinite(r_tr):
            rows.append({"fold": f, "size_stratum": stratum, "feature_key": key,
                         C_FEAT: FEATURE_JA.get(key, key), "r_Train": r_tr, "r_Test": r_te,
                         "判定_Δr": "判定不能(Low/High人数不足)"})
            continue
        lo_ci, hi_ci = np.percentile(d[valid], [2.5, 97.5])
        if lo_ci > 0 or hi_ci < 0:
            lab = "TrainとTestで効果が異なる(Test固有の根拠あり)"
        elif hi_ci - lo_ci > wide:
            lab = "区間が広く判定不能(検出力不足の可能性)"
        else:
            lab = "差なし(同程度)"
        rows.append({"fold": f, "size_stratum": stratum, "feature_key": key,
                     C_FEAT: FEATURE_JA.get(key, key), "r_Train": r_tr, "r_Test": r_te,
                     "Δr(Train-Test)": r_tr - r_te, "Δr_CI下限": lo_ci, "Δr_CI上限": hi_ci,
                     "有効bootstrap率": valid.mean(), "判定_Δr": lab})
    return pd.DataFrame(rows)

def group_counts(frames_by_split):
    rows = []
    for split, frames in frames_by_split.items():
        for fold_label, df in frames.items():
            for stratum in SIZE_STRATA:
                sub = df if stratum == "All" else df[df["size_group"] == stratum]
                if sub.empty:
                    continue
                g = add_iou_group(sub)
                rows.append({"データ": split, "fold": fold_label, "size_stratum": stratum,
                             "患者数": len(g),
                             "Low人数": int((g.iou_group == "Low").sum()),
                             "Middle人数": int((g.iou_group == "Middle").sum()),
                             "High人数": int((g.iou_group == "High").sum()),
                             "IoU平均": g["IoU"].mean(), "IoU中央値": g["IoU"].median()})
    return pd.DataFrame(rows)


# =========================================================
# Plots
# =========================================================
def plot_group_boxes(df, path, title):
    grouped = add_iou_group(stat_frame(df))
    features = [c for c in FEATURE_COLUMNS if c in grouped.columns]
    ncols = 4
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), features):
        vals = [grouped.loc[grouped.iou_group == g, col].dropna().values for g in ["Low", "Middle", "High"]]
        if any(len(v) for v in vals):
            ax.boxplot(vals, showmeans=True)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels([f"Low\n(n={len(vals[0])})", f"Mid\n(n={len(vals[1])})",
                                f"High\n(n={len(vals[2])})"], fontsize=7)
        ax.set_title(plot_label(col), fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_train_test_comparison(comp, path):
    keys = ["1", "2", "3", "pooled"]
    keys = [k for k in keys if k in set(comp["fold"])]
    colors = {"Train・Test共通で有意(同方向)": "tab:red", "Train・Test共通で有意(逆方向)": "tab:purple",
              "Trainのみ有意": "tab:blue", "Testのみ有意": "tab:orange",
              "どちらも有意差なし": "lightgray", "判定不可": "white"}
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 5.4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        sub = comp[(comp["fold"] == k) & (comp["size_stratum"] == "All")]
        for lab, c in colors.items():
            s = sub[sub["判定"] == lab]
            ax.scatter(s[f"Test_{C_RB}"], s[f"Train_{C_RB}"], c=c, s=28, edgecolor="k",
                       linewidth=0.3, label=lab)
        for _, r in sub[sub["判定"] == "Train・Test共通で有意(同方向)"].iterrows():
            ax.annotate(plot_label(r["feature_key"]), (r[f"Test_{C_RB}"], r[f"Train_{C_RB}"]),
                        fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.plot([-1, 1], [-1, 1], "k:", lw=0.6)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Test: effect size r (+ = Low > High)")
        ax.set_ylabel("Train: effect size r")
        ax.set_title("Fold " + k if k != "pooled" else "Pooled (Train: patient mean)")
    axes[0][0].legend(fontsize=6, loc="lower right")
    fig.suptitle("Train vs Test: Low-vs-High IoU effect size (All sizes; colour = BH q<0.05)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_reproducibility(train_st, test_st, stratum, path):
    folds = [str(f) for f in FOLDS_TO_ANALYZE]
    cols, mats, stars = [], [], []
    for label, st in (("Train", train_st), ("Test", test_st)):
        for f in folds:
            sub = st[(st["fold"] == f) & (st["size_stratum"] == stratum)].set_index("feature_key")
            cols.append(f"{label}\nFold{f}")
            mats.append(sub[C_RB].reindex(FEATURE_COLUMNS))
            stars.append((sub[C_MW_Q] < FDR_ALPHA).reindex(FEATURE_COLUMNS).fillna(False))
    M = pd.concat(mats, axis=1)
    M.columns = cols
    S = pd.concat(stars, axis=1)
    S.columns = cols
    M = M.loc[[k for k in FEATURE_COLUMNS if k in M.index]]
    if M.notna().sum().sum() == 0:
        return False
    order = M.abs().mean(axis=1).sort_values(ascending=False).index
    M, S = M.loc[order], S.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(M) + 2))
    im = ax.imshow(M.values.astype(float), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels([plot_label(k) for k in M.index], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if S.iloc[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=11)
    ax.axvline(len(folds) - 0.5, color="k", lw=1.5)
    fig.colorbar(im, ax=ax, label="effect size r (+ = Low > High)", shrink=0.5)
    ax.set_title(f"Fold reproducibility ({stratum}); * = BH q<0.05", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


# =========================================================
# Output
# =========================================================
def to_csv(df, name):
    df.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig")


def save_legacy_test_outputs(df):
    """Existing Test outputs (names unchanged)."""
    df = stat_frame(df)
    to_csv(df, "test_case_metrics_oof.csv")
    to_csv(summarize(df, ["fold"]), "test_summary_by_fold.csv")
    to_csv(summarize(df, ["size_group"]), "test_summary_by_size.csv")
    to_csv(summarize(df, []), "test_summary_overall.csv")
    to_csv(df.copy().rename(columns=FEATURE_JA), "test_case_features_oof.csv")
    grouped = add_iou_group(df)
    to_csv(feature_statistics(grouped), "test_low_high_iou_feature_statistics_legacy.csv")
    to_csv(size_group_iou_statistics(df), "test_iou_significance_by_tumor_size.csv")
    to_csv(feature_iou_correlations(df), "test_feature_iou_correlations.csv")

    plt.figure(figsize=(8, 5))
    data = [df.loc[df.size_group == g, "IoU"].dropna().values for g in SIZE_LABELS]
    plt.boxplot(data, showmeans=True)
    plt.xticks([1, 2, 3], SIZE_LABELS)
    plt.ylabel("IoU")
    plt.title("IoU by tumor-size group (OOF patients)")
    plt.ylim(-0.05, 1.05)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_iou_by_size_group.png", dpi=200)
    plt.close()
    plot_group_boxes(df, OUTPUT_DIR / "test_feature_comparison_by_iou_group_legacy.png",
                     "Test (OOF) - feature comparison by IoU group")


def case_table(df, rename=False):
    out = df.copy()
    return out.rename(columns=FEATURE_JA) if rename else out


def write_limitations(train_df, test_df, extra_notes):
    lines = [
        "NSCLC 5-fold Train/Test IoU feature analysis - run configuration and limitations",
        "=" * 80,
        f"Folds analysed        : {FOLDS_TO_ANALYZE}",
        f"CV_ROOT               : {CV_ROOT}",
        f"Manifest              : {MANIFEST_PATH}",
        f"Checkpoint            : best_model.pth of each fold / size group",
        f"Model assignment      : patient_max_size -> {dict(zip(GROUP_NAMES, GROUP_BOUNDS))}",
        f"Evaluated slice       : one max-tumor-area slice per patient (mode='max')",
        f"Preprocessing         : identical deterministic Dataset preprocessing as training "
        f"(3ch windowing, resize {TARGET_SIZE}); the Dataset has no random augmentation",
        f"Threshold             : sigmoid > {THRESHOLD}",
        f"IoU groups            : Low < {LOW_IOU_THRESHOLD} <= Middle < {HIGH_IOU_THRESHOLD} <= High (unchanged)",
        f"Tests                 : Mann-Whitney U (Low vs High), Kruskal-Wallis (3 groups)",
        f"Multiple testing      : Benjamini-Hochberg within each (dataset, fold, size stratum, test) family",
        f"Effect sizes          : rank-biserial r = 2U/(n1*n2)-1 (+ means Low > High); epsilon^2 = H/(n-1)",
        f"Reproduced feature    : evaluable in all folds, same direction in all folds, "
        f"q<{FDR_ALPHA} in >= {REPRO_MIN_SIG_FOLDS} folds (Low/High n >= {MIN_N_PER_GROUP_REPRO} per fold)",
        f"LEGACY_TEST_COMPAT     : {LEGACY_TEST_COMPAT} "
        f"({'52 features: old Validation q-values reproduced' if LEGACY_TEST_COMPAT else '53 features: tumor_size now included; old code silently dropped it'})",
        "",
        f"Test patients   : {test_df['patient_id'].nunique()} (unique; {len(test_df)} rows)",
        f"Train patient-folds   : {len(train_df)} rows over {train_df['patient_id'].nunique()} unique patients",
        "",
        "LIMITATIONS",
        "1. best_model.pth is selected by the lowest validation loss on the same fold's",
        "   validation patients. Test-labelled IoU is optimistic; treat all Test",
        "   results as exploratory, not as an unbiased CV estimate.",
        "2. Train patients were used for gradient updates (their max slice is among the",
        "   training slices). Train IoU is optimistic and may be saturated, leaving few",
        "   Low-IoU patients. Train-Test differences mix the generalisation gap",
        "   and genuine feature effects.",
        "3. Train sets overlap strongly across folds; per-fold Train results are not",
        "   independent replicates. Only Test (disjoint across folds) gives",
        "   are disjoint across folds. Pooled Train uses each patient once (metrics averaged",
        "   over folds where the patient was a training patient).",
        "4. Per-size-stratum samples (especially Low-IoU groups) are small; read the",
        "   n columns before interpreting p-values or effect sizes.",
        "5. Features are mutually correlated (e.g. shape/size measures); BH q-values do not",
        "   make the 53 tests independent.",
        "6. Size-defining variable tumor_size equals patient_max_size, which also determines",
        "   the model; interpret it (and size-derived features) with care.",
    ] + extra_notes
    (OUTPUT_DIR / "run_config_and_limitations.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"split manifest が見つかりません: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_pairs = get_valid_pairs()
    print(f"画像・ラベルの有効ペア: {len(all_pairs)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("全患者の最大スライスDataset作成中 (Train/Test共通・決定論的前処理)...")
    ds, name_to_idx = build_patient_dataset(all_pairs)
    features_df = compute_all_features(ds)

    metrics = run_inference(ds, name_to_idx, manifest, device)
    full = merge_features(metrics, features_df)

    test_df = full[full["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    train_df = full[full["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)

    if test_df["patient_id"].duplicated().any():
        raise RuntimeError(f"Validation患者がFold間で重複: "
                           f"{test_df.loc[test_df.patient_id.duplicated(), 'patient_id'].tolist()[:10]}")
    if train_df.duplicated(["fold", "patient_id"]).any():
        raise RuntimeError("Train: 同一Fold内で患者が重複しています。")
    train_pooled = pool_train_patients(train_df)

    # ---- frames used for statistics ----
    test_frames = {str(f): test_df[test_df.fold == f] for f in FOLDS_TO_ANALYZE}
    test_frames["pooled"] = test_df
    train_frames = {str(f): train_df[train_df.fold == f] for f in FOLDS_TO_ANALYZE}
    train_frames["pooled"] = train_pooled

    # ---- existing Test outputs ----
    save_legacy_test_outputs(test_df)

    # ---- case tables ----
    test_g, train_g, pooled_g = add_iou_group(test_df), add_iou_group(train_df), add_iou_group(train_pooled)
    to_csv(test_g[["fold", "patient_id", "model_group", "size_group", "patient_max_size"]
                 + METRIC_COLUMNS + ["iou_group"]], "test_case_metrics.csv")
    to_csv(train_g[["fold", "patient_id", "model_group", "size_group", "patient_max_size"]
                   + METRIC_COLUMNS + ["iou_group"]], "train_case_metrics.csv")
    to_csv(pooled_g[["patient_id", "n_train_folds", "model_group", "size_group", "patient_max_size"]
                    + METRIC_COLUMNS + ["iou_group"]], "train_case_metrics_pooled_patient.csv")
    to_csv(case_table(stat_frame(test_g), True), "test_case_features.csv")
    to_csv(case_table(stat_frame(train_g), True), "train_case_features.csv")
    to_csv(case_table(stat_frame(pooled_g), True), "train_case_features_pooled_patient.csv")

    # ---- statistics ----
    test_st = build_stats_long(test_frames)
    train_st = build_stats_long(train_frames)
    to_csv(test_st, "test_low_high_iou_feature_statistics.csv")
    to_csv(train_st, "train_low_high_iou_feature_statistics.csv")
    to_csv(group_counts({"Train": train_frames, "Test": test_frames}), "iou_group_counts.csv")

    comp = build_train_test_comparison(train_st, test_st)
    comp = classify_test_only(comp)
    to_csv(comp, "train_test_feature_comparison.csv")
    to_csv(comp[comp["判定"].str.startswith("Train・Test共通")], "train_test_common_significant_features.csv")
    repro = build_reproducibility(train_st, test_st)
    to_csv(repro, "feature_reproducibility_by_fold.csv")
    delta = bootstrap_delta_r(comp, train_frames, test_frames)   # ← 追加2
    to_csv(delta, "test_only_delta_r_bootstrap.csv")

    # ---- plots ----
    plot_group_boxes(train_pooled, OUTPUT_DIR / "train_feature_comparison_by_iou_group.png",
                     "Train (pooled, patient-mean IoU over training folds) - feature comparison by IoU group")
    plot_group_boxes(test_df, OUTPUT_DIR / "test_feature_comparison_by_iou_group.png",
                     "Test (OOF) - feature comparison by IoU group")
    plot_train_test_comparison(comp, OUTPUT_DIR / "train_test_feature_comparison.png")
    for stratum in SIZE_STRATA:
        name = "feature_reproducibility_by_fold.png" if stratum == "All" \
            else f"feature_reproducibility_by_fold_{stratum}.png"
        plot_reproducibility(train_st, test_st, stratum, OUTPUT_DIR / name)

    # ---- console summary + limitations ----
    allp = comp[(comp.fold == "pooled") & (comp.size_stratum == "All")]
    notes = ["", "SUMMARY (pooled, All sizes)",
             f"Train significant features         : {int(allp['Train有意(q<0.05)'].sum())}",
             f"Test significant features    : {int(allp['Test有意(q<0.05)'].sum())}",
             f"Common significant (same direction): {int((allp['判定'] == 'Train・Test共通で有意(同方向)').sum())}",
             f"Common significant (opposite)      : {int((allp['判定'] == 'Train・Test共通で有意(逆方向)').sum())}"]
    ra = repro[repro.size_stratum == "All"]
    notes += [f"Reproduced across folds (Train)    : {int(ra['Train_再現'].fillna(False).sum())}",
              f"Reproduced across folds (Val)      : {int(ra['Test_再現'].fillna(False).sum())}",
              f"Reproduced in both, same direction : {int(ra['TrainTest両方で再現(同方向)'].fillna(False).sum())}"]
    write_limitations(train_df, test_df, notes)
    print("\n".join(notes))
    print(f"\n解析完了。出力先: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()