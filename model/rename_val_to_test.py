#!/usr/bin/env python3
# Rename user-facing Validation/Val output labels to Test in the analysis script.
# Usage: python rename_val_to_test.py nsclc_iou_analysis_3ch_5fold.py
# iou_analysisのvalをtestになおす
from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit('使い方: python rename_val_to_test.py nsclc_iou_analysis_3ch_5fold.py')

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f'ファイルが見つかりません: {path}')

src = path.read_text(encoding='utf-8')
replacements = [
    # Comparison labels / columns / report text
    ('Val_', 'Test_'),
    ('Val有意(q<0.05)', 'Test有意(q<0.05)'),
    ('Train・Val共通', 'Train・Test共通'),
    ('Valのみ有意', 'Testのみ有意'),
    ('Train-Val', 'Train-Test'),
    ('TrainVal両方', 'TrainTest両方'),
    ('多数方向で有意なFold数', '多数方向で有意なFold数'),
    ('Validation: effect size r', 'Test: effect size r'),
    ('Validation (OOF)', 'Test (OOF)'),
    ('Validation (OOF) - feature comparison', 'Test (OOF) - feature comparison'),
    ('Train/Validation', 'Train/Test'),
    ('Train vs Validation', 'Train vs Test'),
    ('Validation significant features', 'Test significant features'),
    ('Validation patients', 'Test patients'),
    ('Validation IoU', 'Test IoU'),
    ('Validation results', 'Test results'),
    ('Validation', 'Test'),
    # Main output files
    ('val_case_metrics.csv', 'test_case_metrics.csv'),
    ('val_case_features.csv', 'test_case_features.csv'),
    ('val_low_high_iou_feature_statistics.csv', 'test_low_high_iou_feature_statistics.csv'),
    ('train_val_feature_comparison.csv', 'train_test_feature_comparison.csv'),
    ('train_val_common_significant_features.csv', 'train_test_common_significant_features.csv'),
    ('val_feature_comparison_by_iou_group.png', 'test_feature_comparison_by_iou_group.png'),
    ('train_val_feature_comparison.png', 'train_test_feature_comparison.png'),
    # Legacy validation-only outputs (give them explicit Test names)
    ('case_metrics_oof.csv', 'test_case_metrics_oof.csv'),
    ('case_features_oof.csv', 'test_case_features_oof.csv'),
    ('low_high_iou_feature_statistics.csv', 'test_low_high_iou_feature_statistics_legacy.csv'),
    ('summary_by_fold.csv', 'test_summary_by_fold.csv'),
    ('summary_by_size.csv', 'test_summary_by_size.csv'),
    ('summary_overall.csv', 'test_summary_overall.csv'),
    ('iou_significance_by_tumor_size.csv', 'test_iou_significance_by_tumor_size.csv'),
    ('feature_iou_correlations.csv', 'test_feature_iou_correlations.csv'),
    ('iou_by_size_group.png', 'test_iou_by_size_group.png'),
    ('feature_comparison_by_iou_group.png', 'test_feature_comparison_by_iou_group_legacy.png'),
    # Labels in summary/reproducibility output
    ('"Val"', '"Test"'),
    ('"Valのみ有意"', '"Testのみ有意"'),
    ('"Train・Val共通で有意(同方向)"', '"Train・Test共通で有意(同方向)"'),
    ('"Train・Val共通で有意(逆方向)"', '"Train・Test共通で有意(逆方向)"'),
    ('"Val有意(q<0.05)"', '"Test有意(q<0.05)"'),
    ('"TrainVal両方で再現(同方向)"', '"TrainTest両方で再現(同方向)"'),
]

# Apply longer phrases before shorter phrases, while preserving source logic.
for old, new in replacements:
    src = src.replace(old, new)

# Correct names that contain a legacy filename as a suffix after the broad renames.
src = src.replace('test_test_low_high_iou_feature_statistics_legacy.csv',
                  'test_low_high_iou_feature_statistics.csv')
src = src.replace('test_test_feature_comparison_by_iou_group_legacy.png',
                  'test_feature_comparison_by_iou_group.png')

# Explicitly change split label used in group-count CSV; internal manifest keys and
# validation split mechanics remain untouched.
src = src.replace('group_counts({"Train": train_frames, "Val": val_frames})',
                  'group_counts({"Train": train_frames, "Test": val_frames})')

# Write a sibling file so the original is retained as a backup.
out = path.with_name(path.stem + '_test_labels' + path.suffix)
out.write_text(src, encoding='utf-8')
print(f'変更後ファイル: {out}')
print('元ファイルは変更せず残しています。')
