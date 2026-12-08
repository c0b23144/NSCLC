# -*- coding: utf-8 -*-
"""Patch the original NSCLC 5-fold analysis script to use Test labels.

Run:
    python patch_nsclc_original_to_test.py

Downloads the original GitHub script and writes:
    nsclc_iou_analysis_3ch_5fold_test.py

The source file and split_manifest.json are not modified.
"""
from pathlib import Path
from urllib.request import Request, urlopen
import ast
import re

URL = (
    "https://raw.githubusercontent.com/c0b23144/NSCLC/"
    "refs/heads/main/model/nsclc_iou_analysis_3ch_5fold.py"
)
OUT = Path("nsclc_iou_analysis_3ch_5fold_test.py")

req = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urlopen(req, timeout=60) as r:
    code = r.read().decode("utf-8")

original = code

# Rename Python identifiers without changing unrelated words such as the
# local variable "val" used while reading a manifest node.
identifier_map = {
    "LEGACY_VAL_COMPAT": "LEGACY_TEST_COMPAT",
    "get_validation_names": "get_test_names",
    "build_train_val_comparison": "build_train_test_comparison",
    "plot_train_val_comparison": "plot_train_test_comparison",
    "save_legacy_validation_outputs": "save_legacy_test_outputs",
    "val_df": "test_df",
    "val_frames": "test_frames",
    "val_st": "test_st",
    "val_g": "test_g",
}
for old, new in identifier_map.items():
    code = re.sub(rf"\b{re.escape(old)}\b", new, code)

# Rename the internal split label only. The manifest lookup aliases are kept
# unchanged so the existing split_manifest.json continues to work.
exact = {
    'splits = {"val": get_test_names(manifest, fold),':
        'splits = {"test": get_test_names(manifest, fold),',
    'splits["val"] & splits["train"]':
        'splits["test"] & splits["train"]',
    'full["split"] == "val"':
        'full["split"] == "test"',
    '("Train", train_frames, "Val", val_frames)':
        '("Train", train_frames, "Test", test_frames)',
    '("Train", train_frames, "Val": val_frames)':
        '("Train", train_frames, "Test": test_frames)',
}
for old, new in exact.items():
    code = code.replace(old, new)

# Main()'s frame dictionary is assembled from the split column; variable
# names above have been renamed, and this changes its split selector to Test.
# The source has no hard-coded "val" in the manifest key tuple to alter.
# Verify split creation and selection are consistently Test.
if 'splits = {"test": get_test_names(manifest, fold),' not in code:
    raise RuntimeError("Expected split dictionary was not found; source may have changed.")
if 'full["split"] == "test"' not in code:
    raise RuntimeError("Expected Test split filter was not found; source may have changed.")

# User-facing descriptions, labels, chart text and output filenames.
text_map = {
    "Train/Validation": "Train/Test",
    "Train vs Validation": "Train vs Test",
    "Train-Validation": "Train-Test",
    "TrainVal": "TrainTest",
    "Validation patients": "Test patients",
    "Validation patient": "Test patient",
    "Validation (OOF)": "Test (OOF)",
    "Validation significant features": "Test significant features",
    "Validation: effect size r": "Test: effect size r",
    "Train・Val": "Train・Test",
    "Valのみ有意": "Testのみ有意",
    "Val有意(q<0.05)": "Test有意(q<0.05)",
    "Val_": "Test_",
    "(\"Val\",": "(\"Test\",",
    '"Val"': '"Test"',
    '"Val\n': '"Test\n',
    "Train-Val": "Train-Test",
    "TrainVal両方": "TrainTest両方",
    "Train/Val": "Train/Test",
    "Val output": "Test output",
    "Validation outputs": "Test outputs",
    "Validation output": "Test output",
    "Validation (OOF) -": "Test (OOF) -",
    "Validation IoU": "Test-labelled IoU",
    "all Validation": "all Test",
    "Validation (disjoint": "Test (disjoint",
    "validation patients. Validation IoU": "patients in the original validation split. Test-labelled IoU",
    "Train-Validation differences": "Train-Test differences",
}
for old, new in text_map.items():
    code = code.replace(old, new)

# Explicitly rename validation-derived legacy output filenames so their
# provenance is visible in the filenames. Generic summary names also receive
# a test_ prefix because these outputs are generated from the Test split.
filename_map = {
    '"case_metrics_oof.csv"': '"test_case_metrics_oof.csv"',
    '"summary_by_fold.csv"': '"test_summary_by_fold.csv"',
    '"summary_by_size.csv"': '"test_summary_by_size.csv"',
    '"summary_overall.csv"': '"test_summary_overall.csv"',
    '"case_features_oof.csv"': '"test_case_features_oof.csv"',
    '"low_high_iou_feature_statistics.csv"': '"test_low_high_iou_feature_statistics_legacy.csv"',
    '"iou_significance_by_tumor_size.csv"': '"test_iou_significance_by_tumor_size.csv"',
    '"feature_iou_correlations.csv"': '"test_feature_iou_correlations.csv"',
    '"iou_by_size_group.png"': '"test_iou_by_size_group.png"',
    '"feature_comparison_by_iou_group.png"': '"test_feature_comparison_by_iou_group_legacy.png"',
    '"val_case_metrics.csv"': '"test_case_metrics.csv"',
    '"val_case_features.csv"': '"test_case_features.csv"',
    '"val_low_high_iou_feature_statistics.csv"': '"test_low_high_iou_feature_statistics.csv"',
    '"train_val_feature_comparison.csv"': '"train_test_feature_comparison.csv"',
    '"train_val_common_significant_features.csv"': '"train_test_common_significant_features.csv"',
    '"val_feature_comparison_by_iou_group.png"': '"test_feature_comparison_by_iou_group.png"',
    '"train_val_feature_comparison.png"': '"train_test_feature_comparison.png"',
}
for old, new in filename_map.items():
    code = code.replace(old, new)

# Ensure comparison/reproducibility field prefixes are Test, including dynamic
# prefix use in plotting and the fold-level reproducibility table.
code = code.replace('_slim(val_st, "Val")', '_slim(test_st, "Test")')
code = code.replace('reproducibility_one(val_st, "Val")',
                    'reproducibility_one(test_st, "Test")')
code = code.replace('out["Val_再現"]', 'out["Test_再現"]')
code = code.replace('out["Val_多数方向"]', 'out["Test_多数方向"]')
code = code.replace('f"Val_{C_MW_Q}"', 'f"Test_{C_MW_Q}"')
code = code.replace('f"Val_{C_RB}"', 'f"Test_{C_RB}"')
code = code.replace('f"Val_{C_RB}"', 'f"Test_{C_RB}"')
code = code.replace('("Train", train_st), ("Val", val_st)',
                    '("Train", train_st), ("Test", test_st)')

# Update function calls and all remaining renamed variables.
code = code.replace('build_train_test_comparison(train_st, val_st)',
                    'build_train_test_comparison(train_st, test_st)')
code = code.replace('build_reproducibility(train_st, val_st)',
                    'build_reproducibility(train_st, test_st)')
code = code.replace('plot_reproducibility(train_st, val_st,',
                    'plot_reproducibility(train_st, test_st,')
code = code.replace('plot_train_test_comparison(comp,',
                    'plot_train_test_comparison(comp,')
code = code.replace('write_limitations(train_df, val_df, notes)',
                    'write_limitations(train_df, test_df, notes)')

# Function parameter names, documentation and labels.
code = re.sub(r'\bval_st\b', 'test_st', code)
code = re.sub(r'\bval_df\b', 'test_df', code)
code = re.sub(r'\bval_frames\b', 'test_frames', code)
code = re.sub(r'\bval_g\b', 'test_g', code)
code = code.replace('def write_limitations(train_df, val_df, extra_notes):',
                    'def write_limitations(train_df, test_df, extra_notes):')
code = code.replace("val_df['patient_id']", "test_df['patient_id']")
code = code.replace("len(val_df)", "len(test_df)")
code = code.replace("val_df[", "test_df[")

# Replace specific Val-prefixed field references left in plot/summary logic.
code = code.replace('comp[f"Val_{C_MW_Q}"]', 'comp[f"Test_{C_MW_Q}"]')
code = code.replace('comp[f"Val_{C_RB}"]', 'comp[f"Test_{C_RB}"]')
code = code.replace('comp["Val有意(q<0.05)"]', 'comp["Test有意(q<0.05)"]')
code = code.replace('comp["効果量差(Train-Val)"]', 'comp["効果量差(Train-Test)"]')
code = code.replace('allp["Val有意(q<0.05)"]', 'allp["Test有意(q<0.05)"]')
code = code.replace("'Val_再現'", "'Test_再現'")
code = code.replace("'TrainVal両方で再現(同方向)'",
                    "'TrainTest両方で再現(同方向)'")
code = code.replace('"TrainVal両方で再現(同方向)"',
                    '"TrainTest両方で再現(同方向)"')

# Ensure the report uses Test labels while honestly documenting provenance.
code = code.replace(
    '"NSCLC 5-fold Train/Validation IoU feature analysis - run configuration and limitations",',
    '"NSCLC 5-fold Train/Test-labelled IoU feature analysis - run configuration and limitations",'
)
code = code.replace(
    'f"Validation patients   : {test_df[\'patient_id\'].nunique()} (unique; {len(test_df)} rows)",',
    'f"Test-labelled patients: {test_df[\'patient_id\'].nunique()} (unique; {len(test_df)} rows)",'
)
code = code.replace(
    '"   validation patients. Validation IoU is optimistic; treat all Validation",\n'
    '        "   results as exploratory, not as an unbiased CV estimate.",',
    '"   patients in the original validation split. Test-labelled IoU is optimistic;",\n'
    '        "   treat these results as exploratory, not as an unbiased CV estimate.",'
)
code = code.replace(
    '"   Low-IoU patients. Train-Validation differences mix the generalisation gap",',
    '"   Low-IoU patients. Train-Test differences mix the generalisation gap",'
)
code = code.replace(
    '"   independent replicates. Only Validation (disjoint across folds) gives",',
    '"   independent replicates. Only the original validation/Test-labelled patients",'
)
code = code.replace(
    '"   independent replication. Pooled Train uses each patient once (metrics averaged",',
    '"   are disjoint across folds. Pooled Train uses each patient once (metrics averaged",'
)
code = code.replace(
    '"NOTE: Test labels refer to the original CV validation split, not an independent held-out test set.",',
    '"NOTE: Test labels refer to the original CV validation split, not an independent held-out test set.",'
)

# Some exact string references are deliberately required after transformation.
required = [
    "def get_test_names(",
    "def build_train_test_comparison(",
    "def plot_train_test_comparison(",
    "def save_legacy_test_outputs(",
    'splits = {"test": get_test_names(manifest, fold),',
    'full["split"] == "test"',
    '"test_case_metrics.csv"',
    '"test_low_high_iou_feature_statistics.csv"',
    '"train_test_feature_comparison.csv"',
    '"Test_再現"',
]
for item in required:
    if item not in code:
        raise RuntimeError(f"Verification failed; missing expected Test item: {item}")

# Manifest schema aliases remain as in the original source.
for item in ('"validation_patients"', '"val"', '"valid"', '"validation"', '"val_patients"'):
    if item not in code:
        raise RuntimeError(f"Manifest compatibility alias was removed: {item}")

ast.parse(code)
OUT.write_text(code, encoding="utf-8")
print(f"Created: {OUT.resolve()}")
print("Syntax check: OK")
print("Manifest compatibility aliases: preserved")
print("Original source file: unchanged")

