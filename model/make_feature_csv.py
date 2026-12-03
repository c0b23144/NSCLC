import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# CSVの場所
INPUT = Path(
    "output/size_weight_iou_analysis/"
    "low_high_iou_feature_statistics.csv"
)

# 出力先
OUT = INPUT.parent / "analysis_jap"
OUT.mkdir(exist_ok=True)

# 特徴量名
FEATURES = {
    "tumor_size": "Tumor Area",
    "mask_area_512": "Tumor Area (512x512)",
    "perimeter": "Perimeter",
    "circularity": "Circularity",
    "aspect_ratio": "Aspect Ratio",
    "eccentricity": "Eccentricity",
    "solidity": "Solidity",
    "bbox_area": "Bounding Box Area",
    "tumor_occupancy": "Tumor Occupancy",
    "component_count": "Component Count",
    "largest_component_ratio": "Largest Component Ratio",
    "ch1_tumor_mean": "CH1 Tumor Mean",
    "ch1_tumor_std": "CH1 Tumor Std",
    "ch2_tumor_mean": "CH2 Tumor Mean",
    "ch2_tumor_std": "CH2 Tumor Std",
    "ch3_tumor_mean": "CH3 Tumor Mean",
    "ch3_tumor_std": "CH3 Tumor Std",
    "ch1_ring_mean": "CH1 Ring Mean",
    "ch2_ring_mean": "CH2 Ring Mean",
    "ch3_ring_mean": "CH3 Ring Mean",
}

# ここに追加
JAPANESE_NAMES = {
    "tumor_size": "腫瘍面積",
    "mask_area_512": "腫瘍面積_512",
    "perimeter": "周囲長",
    "circularity": "円形度",
    "aspect_ratio": "縦横比",
    "eccentricity": "偏心率",
    "solidity": "凸性",
    "bbox_area": "外接矩形面積",
    "tumor_occupancy": "腫瘍占有率",
    "component_count": "連結成分数",
    "largest_component_ratio": "最大連結成分割合",
    "ch1_tumor_mean": "チャンネル1_腫瘍内部平均",
    "ch1_tumor_std": "チャンネル1_腫瘍内部標準偏差",
    "ch2_tumor_mean": "チャンネル2_腫瘍内部平均",
    "ch2_tumor_std": "チャンネル2_腫瘍内部標準偏差",
    "ch3_tumor_mean": "チャンネル3_腫瘍内部平均",
    "ch3_tumor_std": "チャンネル3_腫瘍内部標準偏差",
    "ch1_ring_mean": "チャンネル1_腫瘍周囲平均",
    "ch2_ring_mean": "チャンネル2_腫瘍周囲平均",
    "ch3_ring_mean": "チャンネル3_腫瘍周囲平均",
}

# CSV読み込み
if not INPUT.exists():
    raise FileNotFoundError(f"CSVが見つかりません: {INPUT}")

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# p値を数値に変換
if "Low_vs_High_MannWhitney_p" not in df.columns:
    raise ValueError("Low_vs_High_MannWhitney_p列がありません。")

df["Low_vs_High_MannWhitney_p"] = pd.to_numeric(
    df["Low_vs_High_MannWhitney_p"],
    errors="coerce"
)

# 有意差の判定
def significance(p):
    if pd.isna(p):
        return "判定不可"
    elif p < 0.001:
        return "有意差あり ***"
    elif p < 0.01:
        return "有意差あり **"
    elif p < 0.05:
        return "有意差あり *"
    else:
        return "有意差なし"

df["有意差（Low vs High）"] = (
    df["Low_vs_High_MannWhitney_p"].apply(significance)
)

print("CSVの列名:")
print(df.columns.tolist())

# 特徴量列を探す
feature_col = next(
    (c for c in df.columns
     if str(c).lower() in ["feature", "feature_name"]),
    None
)

if feature_col is None:
    raise ValueError(
        "特徴量名の列が見つかりません。"
        "CSVの列名を確認してください。"
    )

# 日本語CSV
japanese_df = df.copy()
japanese_df[feature_col] = (
    japanese_df[feature_col]
    .map(lambda x: JAPANESE_NAMES.get(str(x), str(x)))
)

japanese_df.to_csv(
    OUT / "特徴量統計_日本語.csv",
    index=False,
    encoding="utf-8-sig"
)

print("日本語CSVを保存しました。")

# Low / Middle / High の平均値列を探す
group_columns = {}

for col in df.columns:
    name = str(col).lower()

    if not any(x in name for x in ["mean", "avg", "average"]):
        continue

    if "low" in name:
        group_columns["Low IoU群"] = col
    elif any(x in name for x in ["middle", "mid", "medium"]):
        group_columns["Middle IoU群"] = col
    elif "high" in name:
        group_columns["High IoU群"] = col

if not group_columns:
    print("群別平均値の列が見つからないため、グラフ作成をスキップします。")
else:
    for feature in FEATURES:
        rows = df[df[feature_col].astype(str) == feature]

        if rows.empty:
            continue

        row = rows.iloc[0]
        labels = []
        values = []

        for group in ["Low IoU群", "Middle IoU群", "High IoU群"]:
            if group not in group_columns:
                continue

            value = pd.to_numeric(
                row[group_columns[group]], errors="coerce"
            )

            if pd.notna(value):
                labels.append(group)
                values.append(value)

        if not values:
            continue

        plt.figure(figsize=(7, 5))
        plt.bar(labels, values)
        plt.title(FEATURES[feature], fontsize=14)
        plt.xlabel("IoU Group", fontsize=12)
        plt.ylabel("Mean Value", fontsize=12)

        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11)

        plt.tight_layout()

        japanese_filename = JAPANESE_NAMES.get(
            feature, feature
        )

        plt.savefig(
            OUT / f"{japanese_filename}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

print("グラフ作成が終了しました。")
print("保存先:", OUT)