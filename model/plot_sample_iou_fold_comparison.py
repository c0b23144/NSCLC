# -*- coding: utf-8 -*-
"""
wide-format sample_iou_fold_comparison.csv から棒グラフを作成する。

対応CSV列の例:
patient_id, Fold1_IoU, Fold2_IoU, Fold3_IoU,
Fold1_role, Fold2_role, Fold3_role, ...

出力:
output/fold_sample_iou_confidence/bar_charts/
  00_all_samples_fold_iou.png
  samples/<patient_id>.png

実行:
python plot_sample_iou_fold_comparison_wide.py
"""

from pathlib import Path
import re
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path("output") / "fold_sample_iou_confidence"
CSV_PATH = OUTPUT_DIR / "sample_iou_fold_comparison.csv"
PLOT_DIR = OUTPUT_DIR / "bar_charts"

LOW_IOU_THRESHOLD = 0.5
HIGH_IOU_THRESHOLD = 0.7
SAMPLE_COL = "patient_id"


def setup_plot_style():
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Yu Gothic", "Meiryo"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False


def safe_filename(value):
    text = re.sub(r'[\\/:*?"<>|]+', "_", str(value).strip())
    text = re.sub(r"\s+", "_", text)
    return (text[:120] or "unknown_patient") + ".png"


def normalize_role(value):
    if pd.isna(value):
        return "Unknown"
    value = str(value).strip().lower()
    if value in ("train", "training", "tr"):
        return "Train"
    if value in ("test", "testing", "val", "valid", "validation", "te"):
        # この解析ではvalもtestとして扱う
        return "Test"
    return "Unknown"


def discover_fold_columns(df):
    """FoldN_IoU列と対応するFoldN_role列を検出する。"""
    iou_cols = []
    for col in df.columns:
        match = re.fullmatch(r"Fold(\d+)_IoU", str(col), flags=re.IGNORECASE)
        if match:
            iou_cols.append((int(match.group(1)), col))
    iou_cols.sort(key=lambda x: x[0])
    if not iou_cols:
        raise ValueError(
            "Fold別IoU列（例: Fold1_IoU, Fold2_IoU）が見つかりません。\n"
            f"CSV列名: {list(df.columns)}"
        )

    role_cols = {}
    for col in df.columns:
        match = re.fullmatch(r"Fold(\d+)_role", str(col), flags=re.IGNORECASE)
        if match:
            role_cols[int(match.group(1))] = col

    return iou_cols, role_cols


def add_reference_lines(ax):
    ax.axhline(LOW_IOU_THRESHOLD, color="#D97706", linestyle="--",
               linewidth=1.2, label=f"Low threshold ({LOW_IOU_THRESHOLD})")
    ax.axhline(HIGH_IOU_THRESHOLD, color="#15803D", linestyle="--",
               linewidth=1.2, label=f"High threshold ({HIGH_IOU_THRESHOLD})")


def role_color(role):
    return {"Train": "#3984C6", "Test": "#E59A42"}.get(role, "#888888")


def plot_patient(row, patient, iou_cols, role_cols, out_path):
    folds, values, roles = [], [], []
    for fold_num, iou_col in iou_cols:
        value = pd.to_numeric(pd.Series([row[iou_col]]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        value = float(value)
        if not 0 <= value <= 1:
            continue
        role_col = role_cols.get(fold_num)
        role = normalize_role(row[role_col]) if role_col else "Unknown"
        folds.append(f"Fold {fold_num}")
        values.append(value)
        roles.append(role)

    if not values:
        return

    fig, ax = plt.subplots(figsize=(max(7, len(folds) * 1.5), 5.5))
    x = np.arange(len(folds))
    bars = ax.bar(
        x, values, width=0.62,
        color=[role_color(r) for r in roles],
        edgecolor="black", linewidth=0.4
    )
    for bar, value, role in zip(bars, values, roles):
        ax.text(bar.get_x() + bar.get_width()/2, value + 0.018,
                f"{value:.2f}\n{role}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("IoU")
    ax.set_xlabel("Fold")
    ax.set_title(f"患者 {patient}：Fold別IoU比較")
    add_reference_lines(ax)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all_patients(df, iou_cols, role_cols, out_path):
    # 全患者を1枚に表示。各患者の中でFoldごとの棒を並べる。
    fold_nums = [n for n, _ in iou_cols]
    patient_count = len(df)
    fig_height = max(6, min(patient_count * 0.42 + 2.5, 55))
    fig, ax = plt.subplots(figsize=(max(10, len(fold_nums) * 2.0 + 4), fig_height))

    group_width = 0.82
    n_folds = len(iou_cols)
    bar_width = group_width / max(n_folds, 1) * 0.86

    for patient_index, (_, row) in enumerate(df.iterrows()):
        for fold_index, (fold_num, iou_col) in enumerate(iou_cols):
            value = pd.to_numeric(pd.Series([row[iou_col]]), errors="coerce").iloc[0]
            if pd.isna(value):
                continue
            value = float(value)
            if not 0 <= value <= 1:
                continue
            role_col = role_cols.get(fold_num)
            role = normalize_role(row[role_col]) if role_col else "Unknown"
            x = patient_index - group_width/2 + (fold_index + 0.5) * group_width/n_folds
            ax.bar(x, value, width=bar_width, color=role_color(role),
                   edgecolor="white", linewidth=0.25)

    ax.set_xticks(np.arange(patient_count))
    ax.set_xticklabels(df[SAMPLE_COL].astype(str), rotation=90, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU")
    ax.set_xlabel("Patient")
    ax.set_title("全患者のFold別IoU比較（青: Train、橙: Test）")
    add_reference_lines(ax)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color="#3984C6", label="Train"),
        plt.Rectangle((0, 0), 1, 1, color="#E59A42", label="Test"),
    ] + [
        plt.Line2D([0], [0], color="#D97706", linestyle="--",
                   label=f"Low threshold ({LOW_IOU_THRESHOLD})"),
        plt.Line2D([0], [0], color="#15803D", linestyle="--",
                   label=f"High threshold ({HIGH_IOU_THRESHOLD})"),
    ], loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_plot_style()
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSVが見つかりません: {CSV_PATH.resolve()}\n"
            "指定した場所に sample_iou_fold_comparison.csv を置いてください。"
        )

    df = pd.read_csv(CSV_PATH)
    if SAMPLE_COL not in df.columns:
        raise ValueError(
            f"患者ID列 '{SAMPLE_COL}' がありません。CSV列名: {list(df.columns)}"
        )

    iou_cols, role_cols = discover_fold_columns(df)
    df = df.dropna(subset=[SAMPLE_COL]).copy()
    if df.empty:
        raise ValueError("患者データがありません。")

    sample_dir = PLOT_DIR / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        patient = row[SAMPLE_COL]
        plot_patient(
            row, patient, iou_cols, role_cols,
            sample_dir / safe_filename(patient)
        )

    plot_all_patients(
        df, iou_cols, role_cols,
        PLOT_DIR / "00_all_samples_fold_iou.png"
    )

    print("棒グラフを作成しました。")
    print(f"検出したFold: {[n for n, _ in iou_cols]}")
    print(f"患者数: {len(df)}")
    print(f"PNG保存先: {PLOT_DIR.resolve()}")
    if not role_cols:
        print("[注意] FoldN_role列がないためTrain/Testの色分けはUnknownになります。")
    else:
        print(f"Train/Test区分列: {list(role_cols.values())}")


if __name__ == "__main__":
    main()

