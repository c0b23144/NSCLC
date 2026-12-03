"""
患者単位の 5-fold cross-validation / Leave-One-Out

実行例:
    python model/nsclc_train_by_size3_3ch_cv.py

初回実行時に患者分割を保存し、2回目以降は保存済み分割を再利用する。
"""

import json
import os

import torch
from sklearn.model_selection import KFold, LeaveOneOut

import nsclc_train_by_size3_3ch as base


CV_MODE = "5fold"  # "5fold" または "loo"
N_FOLDS = 5
RANDOM_STATE = 42

# True: 保存済みの分割を使う。ファイルがなければ作成して保存する。
# False: 分割を作り直して、既存のmanifestを上書きする。
REUSE_SAVED_SPLITS = True


def collect_pairs():
    pairs = []

    for name in sorted(os.listdir(base.IMAGES_DIR)):
        if not name.endswith(".nii.gz"):
            continue

        image_path = os.path.join(base.IMAGES_DIR, name)
        label_path = os.path.join(base.LABELS_DIR, name)

        if os.path.exists(label_path):
            pairs.append({
                "image": image_path,
                "label": label_path,
                "name": name,
            })

    return pairs


def get_output_root():
    if CV_MODE == "5fold":
        return os.path.join(base.SAVE_ROOT, "cv_5fold")
    if CV_MODE == "loo":
        return os.path.join(base.SAVE_ROOT, "cv_loo")
    raise ValueError('CV_MODEは "5fold" または "loo" にしてください')


def create_manifest(pairs):
    if len(pairs) < 2:
        raise ValueError(
            f"CVには最低2件の画像・ラベルペアが必要です: {len(pairs)}件"
        )

    if CV_MODE == "5fold":
        if len(pairs) < N_FOLDS:
            raise ValueError(
                f"5-foldには最低{N_FOLDS}件必要です。現在{len(pairs)}件"
            )

        splitter = KFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
    elif CV_MODE == "loo":
        splitter = LeaveOneOut()
    else:
        raise ValueError('CV_MODEは "5fold" または "loo" にしてください')

    folds = []
    for fold_number, (train_indices, val_indices) in enumerate(
        splitter.split(pairs),
        start=1,
    ):
        folds.append({
            "fold": fold_number,
            "train_patients": [pairs[i]["name"] for i in train_indices],
            "validation_patients": [pairs[i]["name"] for i in val_indices],
        })

    return {
        "cv_mode": CV_MODE,
        "n_folds": N_FOLDS if CV_MODE == "5fold" else None,
        "random_state": RANDOM_STATE if CV_MODE == "5fold" else None,
        "patients": sorted(pair["name"] for pair in pairs),
        "folds": folds,
    }


def validate_manifest(manifest, pairs):
    current_patients = sorted(pair["name"] for pair in pairs)

    if manifest.get("cv_mode") != CV_MODE:
        raise ValueError(
            f"保存済み分割のCV_MODEは {manifest.get('cv_mode')!r} ですが、"
            f"現在の設定は {CV_MODE!r} です。"
            "分割を作り直すにはREUSE_SAVED_SPLITS = Falseにしてください。"
        )

    if CV_MODE == "5fold" and manifest.get("n_folds") != N_FOLDS:
        raise ValueError(
            f"保存済み分割数は {manifest.get('n_folds')} ですが、"
            f"現在のN_FOLDSは {N_FOLDS} です。"
        )

    saved_patients = sorted(manifest.get("patients", []))
    if saved_patients != current_patients:
        raise ValueError(
            "保存済み分割を作成したときと患者ファイル一覧が異なります。"
            "画像・ラベルの追加や削除がないか確認してください。"
            "分割を作り直すにはREUSE_SAVED_SPLITS = Falseにしてください。"
        )

    patient_set = set(current_patients)
    validation_counts = {name: 0 for name in current_patients}

    for fold in manifest.get("folds", []):
        train_names = fold.get("train_patients", [])
        val_names = fold.get("validation_patients", [])

        if len(train_names) != len(set(train_names)):
            raise ValueError(f"fold {fold.get('fold')} のtrain患者名が重複しています")
        if len(val_names) != len(set(val_names)):
            raise ValueError(f"fold {fold.get('fold')} のvalidation患者名が重複しています")

        train_set = set(train_names)
        val_set = set(val_names)

        if train_set & val_set:
            raise ValueError(
                f"fold {fold.get('fold')} でtrainとvalidationの患者が重複しています"
            )

        if train_set | val_set != patient_set:
            raise ValueError(
                f"fold {fold.get('fold')} の患者一覧が現在のデータと一致しません"
            )

        for name in val_names:
            validation_counts[name] += 1

    if not manifest.get("folds"):
        raise ValueError("保存済み分割にfoldがありません")

    if any(count != 1 for count in validation_counts.values()):
        raise ValueError(
            "保存済み分割では、患者がvalidationにちょうど1回ずつ"
            "含まれていません。分割を作り直してください。"
        )


def load_or_create_manifest(pairs, output_root):
    manifest_path = os.path.join(output_root, "split_manifest.json")

    if REUSE_SAVED_SPLITS and os.path.exists(manifest_path):
        print(f"保存済み分割を読み込みます: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest = json.load(file)

        validate_manifest(manifest, pairs)
        return manifest

    manifest = create_manifest(pairs)

    # 一時ファイルに書いてから置き換え、途中終了時の破損を避ける。
    temp_path = manifest_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, manifest_path)

    print(f"患者分割を保存しました: {manifest_path}")
    return manifest


def save_fold_patient_lists(fold_root, fold):
    """各foldにも人が確認しやすいテキスト一覧を保存する。"""
    files = {
        "train_patients.txt": fold["train_patients"],
        "validation_patients.txt": fold["validation_patients"],
    }

    for filename, names in files.items():
        path = os.path.join(fold_root, filename)
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(names) + "\n")


def main():
    pairs = collect_pairs()
    if len(pairs) < 2:
        raise ValueError(
            f"CVには最低2件の画像・ラベルペアが必要です: {len(pairs)}件"
        )

    output_root = get_output_root()
    os.makedirs(output_root, exist_ok=True)

    manifest = load_or_create_manifest(pairs, output_root)
    pair_by_name = {pair["name"]: pair for pair in pairs}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"有効な患者ペア数: {len(pairs)} "
        f"/ モード: {CV_MODE} "
        f"/ device: {device}"
    )

    # split_manifest.jsonに保存された分割を使って学習する。
    for fold in manifest["folds"]:
        fold_number = fold["fold"]
        fold_name = f"fold_{fold_number:02d}"
        fold_root = os.path.join(output_root, fold_name)
        os.makedirs(fold_root, exist_ok=True)

        save_fold_patient_lists(fold_root, fold)

        train_pairs = [
            pair_by_name[name] for name in fold["train_patients"]
        ]
        val_pairs = [
            pair_by_name[name] for name in fold["validation_patients"]
        ]

        # 元スクリプトの保存先をfoldごとに切り替える。
        base.SAVE_ROOT = fold_root

        print("\n" + "=" * 72)
        print(
            f"[{fold_name}] "
            f"train patients: {len(train_pairs)} / "
            f"validation patients: {len(val_pairs)}"
        )
        print(
            "Validation patients:",
            ", ".join(pair["name"] for pair in val_pairs),
        )

        train_ds = base.NSCLCSliceDataset(
            train_pairs,
            mode="all",
            target_size=base.TARGET_SIZE,
        )
        val_ds = base.NSCLCSliceDataset(
            val_pairs,
            mode="max",
            target_size=base.TARGET_SIZE,
        )

        print(
            f"[{fold_name}] "
            f"train tumor slices: {len(train_ds)} / "
            f"validation max slices: {len(val_ds)}"
        )

        if len(train_ds) == 0:
            print(f"[{fold_name}] 学習スライスがないためスキップ")
            continue

        if len(val_ds) == 0:
            print(f"[{fold_name}] 検証スライスがないためスキップ")
            continue

        base.plot_distribution(train_ds, val_ds)

        train_key = (
            "patient_max_size"
            if base.GROUP_BY == "patient"
            else "tumor_size"
        )
        val_key = "patient_max_size"

        for group_name, lower, upper in base.GROUPS:
            train_indices_in_group = base.select_indices(
                train_ds,
                lower,
                upper,
                train_key,
            )
            val_indices_in_group = base.select_indices(
                val_ds,
                lower,
                upper,
                val_key,
            )

            train_subset = base.Subset(
                train_ds,
                train_indices_in_group,
            )
            val_subset = base.Subset(
                val_ds,
                val_indices_in_group,
            )

            print(
                f"[{fold_name}/{group_name}] "
                f"train: {len(train_subset)} slices / "
                f"validation: {len(val_subset)} slices"
            )

            if group_name not in base.TRAIN_GROUPS:
                print(
                    f"[{group_name}] "
                    "TRAIN_GROUPSに含まれないためスキップ"
                )
                continue

            if len(train_subset) == 0:
                print(f"[{group_name}] 学習データが0枚")
                continue

            if len(val_subset) == 0:
                print(f"[{group_name}] 検証データが0枚")
                continue

            base.train_one_group(
                group_name,
                train_subset,
                val_subset,
                device,
            )

    print(f"CV完了。結果保存先: {output_root}")


if __name__ == "__main__":
    main()