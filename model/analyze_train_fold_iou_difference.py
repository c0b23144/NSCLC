# -*- coding: utf-8 -*-
"""
同じ患者が複数FoldでTrainになったときの、Train IoUの差を調べる。

入力:
  output/fold_sample_iou_confidence/sample_iou_fold_comparison.csv

出力:
  output/fold_sample_iou_confidence/train_fold_iou_consistency.csv
  output/fold_sample_iou_confidence/train_fold_iou_difference.png
  output/fold_sample_iou_confidence/train_fold_iou_patient_plots/<patient>.png

判定:
  同じ患者について、TrainになっているFoldだけを抽出してIoUを比較。
  Train IoUの最大値 - 最小値 (range) が 0.20 以上なら「要確認」。
  0.20未満なら「差は小さい」。
  この0.20は初期設定です。必要に応じて DIFFERENCE_THRESHOLD を変更してください。

実行:
  pip install pandas matplotlib
  python analyze_train_fold_iou_difference.py
"""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = Path("output") / "fold_sample_iou_confidence"
INPUT_CSV = OUTPUT_DIR / "sample_iou_fold_comparison.csv"

# 「IoUが結構違う」とみなす差（最大Train IoU - 最小Train IoU）
# 例: 0.20なら、0.85と0.65の差は0.20で「要確認」
DIFFERENCE_THRESHOLD = 0.20

PATIENT_COL = "patient_id"


def setup_plot_style():
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Yu Gothic", "Meiryo"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False


def safe_filename(value):
    s = re.sub(r'[\\/:*?"<>|]+', "_", str(value).strip())
    s = re.sub(r"\s+", "_", s)
    return (s[:120] or "unknown_patient") + ".png"


def normalize_role(value):
    if pd.isna(value):
        return "Unknown"
    s = str(value).strip().lower()
    if s in {"train", "training", "tr"}:
        return "Train"
    if s in {"test", "testing", "val", "valid", "validation", "te"}:
        # この解析ではvalもtestとして扱う
        return "Test"
    return "Unknown"


def discover_columns(df):
    if PATIENT_COL not in df.columns:
        raise ValueError(
            f"患者ID列 '{PATIENT_COL}' がありません。CSV列: {list(df.columns)}"
        )

    fold_iou = {}
    fold_role = {}
    for col in df.columns:
        m = re.fullmatch(r"Fold(\d+)_IoU", str(col), flags=re.IGNORECASE)
        if m:
            fold_iou[int(m.group(1))] = col
        m = re.fullmatch(r"Fold(\d+)_role", str(col), flags=re.IGNORECASE)
        if m:
            fold_role[int(m.group(1))] = col

    if not fold_iou:
        raise ValueError("Fold1_IoU, Fold2_IoU のような列が見つかりません。")
    missing_role = sorted(set(fold_iou) - set(fold_role))
    if missing_role:
        raise ValueError(
            f"Fold{missing_role[0]}_role のようなTrain/Test区分列がありません。"
            "Trainだけを抽出するため、各Foldの_role列が必要です。"
        )
    return sorted(fold_iou), fold_iou, fold_role


def analyze(df, fold_numbers, fold_iou, fold_role):
    rows = []
    patient_plot_data = {}

    for _, patient_row in df.iterrows():
        patient = patient_row[PATIENT_COL]
        train_values = []

        for fold in fold_numbers:
            role = normalize_role(patient_row[fold_role[fold]])
            value = pd.to_numeric(
                pd.Series([patient_row[fold_iou[fold]]]), errors="coerce"
            ).iloc[0]

            if role == "Train" and pd.notna(value) and 0 <= float(value) <= 1:
                train_values.append((fold, float(value)))

        # Trainとして評価されたFoldが2つ未満なら、Fold間比較はできない
        if len(train_values) >= 2:
            vals = [v for _, v in train_values]
            mean_v = float(np.mean(vals))
            min_v = float(np.min(vals))
            max_v = float(np.max(vals))
            range_v = max_v - min_v
            std_v = float(np.std(vals, ddof=1))
            status = "要確認" if range_v >= DIFFERENCE_THRESHOLD else "差は小さい"
        elif len(train_values) == 1:
            vals = [train_values[0][1]]
            mean_v = min_v = max_v = vals[0]
            range_v = 0.0
            std_v = np.nan
            status = "比較対象不足（Train Foldが1つ）"
        else:
            mean_v = min_v = max_v = range_v = std_v = np.nan
            status = "Trainデータなし"

        row = {
            "patient_id": patient,
            "train_fold_count": len(train_values),
            "train_folds": ", ".join(f"Fold{f}" for f, _ in train_values),
            "train_iou_values": ", ".join(f"Fold{f}: {v:.4f}" for f, v in train_values),
            "train_iou_mean": mean_v,
            "train_iou_std": std_v,
            "train_iou_min": min_v,
            "train_iou_max": max_v,
            "train_iou_range": range_v,
            "difference_threshold": DIFFERENCE_THRESHOLD,
            "判定": status,
        }
        rows.append(row)
        patient_plot_data[patient] = train_values

    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["train_iou_range", "train_fold_count"],
        ascending=[False, False],
        na_position="last"
    ).reset_index(drop=True)
    return result, patient_plot_data


def plot_overview(result, out_path):
    # Train Foldが2つ以上ある患者だけを表示。IoU rangeの大きい順。
    data = result[result["train_fold_count"] >= 2].copy()
    if data.empty:
        print("[注意] 2つ以上のTrain Foldを持つ患者がいないため、全体図は作成しません。")
        return

    data = data.sort_values("train_iou_range", ascending=True)
    height = max(6, min(len(data) * 0.34 + 2.0, 45))
    fig, ax = plt.subplots(figsize=(11, height))

    colors = [
        "#D9534F" if x >= DIFFERENCE_THRESHOLD else "#4C9A6A"
        for x in data["train_iou_range"]
    ]
    y = np.arange(len(data))
    ax.barh(y, data["train_iou_range"], color=colors, edgecolor="white")
    ax.axvline(
        DIFFERENCE_THRESHOLD, color="#333333", linestyle="--", linewidth=1.3,
        label=f"要確認ライン ({DIFFERENCE_THRESHOLD:.2f})"
    )
    ax.set_yticks(y)
    ax.set_yticklabels(data["patient_id"].astype(str), fontsize=7)
    ax.set_xlabel("Train IoUの最大値 - 最小値")
    ax.set_ylabel("患者ID")
    ax.set_title("患者ごとのTrain Fold間IoU差（差が大きい順）")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_patient(patient, values, out_path):
    if len(values) < 2:
        return

    folds = [f"Fold {f}" for f, _ in values]
    ious = [v for _, v in values]
    value_range = max(ious) - min(ious)
    color = "#D9534F" if value_range >= DIFFERENCE_THRESHOLD else "#4C9A6A"

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(folds, ious, color=color, edgecolor="black", linewidth=0.4)
    for bar, val in zip(bars, ious):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.018,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Train IoU")
    ax.set_xlabel("Fold（Trainとして評価されたFoldのみ）")
    ax.set_title(
        f"{patient}: Train Fold間IoU比較\n"
        f"最大−最小 = {value_range:.3f} / 判定: "
        f"{'要確認' if value_range >= DIFFERENCE_THRESHOLD else '差は小さい'}"
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_plot_style()

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"入力CSVがありません: {INPUT_CSV.resolve()}"
        )

    df = pd.read_csv(INPUT_CSV)
    folds, fold_iou, fold_role = discover_columns(df)
    result, patient_data = analyze(df, folds, fold_iou, fold_role)

    # CSVには全患者を記録。要確認患者だけに限定しない。
    output_csv = OUTPUT_DIR / "train_fold_iou_consistency.csv"
    result.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # 全体の差のランキング図
    overview_png = OUTPUT_DIR / "train_fold_iou_difference.png"
    plot_overview(result, overview_png)

    # 患者ごとの詳細図（Train Foldが2つ以上ある患者）
    patient_plot_dir = OUTPUT_DIR / "train_fold_iou_patient_plots"
    for patient, values in patient_data.items():
        if len(values) >= 2:
            plot_patient(
                patient, values,
                patient_plot_dir / safe_filename(patient)
            )

    flagged = result[result["判定"] == "要確認"]
    comparable = result[result["train_fold_count"] >= 2]

    print("\n解析完了")
    print(f"比較したFold: {folds}")
    print(f"Train Foldが2つ以上ある患者: {len(comparable)}")
    print(f"要確認患者: {len(flagged)}")
    print(f"判定基準: Train IoUの最大−最小 >= {DIFFERENCE_THRESHOLD:.2f}")
    print(f"CSV: {output_csv.resolve()}")
    print(f"全体図: {overview_png.resolve()}")
    print(f"患者別図: {patient_plot_dir.resolve()}")
    print("\n※この解析ではTest IoUを比較に含めていません。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        raise
