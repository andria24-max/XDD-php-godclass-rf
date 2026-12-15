"""
train_godclass_v3.py - God Class Detection using Random Forest (Leakage- & Circularity-Free)
XDD Research - Stage 4: Machine Learning (Aligned with v3.3.1 Owner-Disjoint Dataset)

================================================================================
METHODOLOGY ALIGNMENT (thesis s3.2 - s3.5)
================================================================================

  STEP 1  - Data loading, strict schema join, circularity & leakage checks  s3.2
  STEP 2  - EDA + Mann-Whitney U + effect sizes + Bonferroni correction     s3.3
             (rank-biserial r, Cliff's delta, Bonferroni alpha)
  STEP 3  - Pre-assigned owner-disjoint Split verification (train/val/test) s3.4
  STEP 4  - Pipeline: StandardScaler -> SMOTE -> RF + OOB                   s3.3, s3.4
  STEP 5  - Group-aware GridSearchCV hyperparameter tuning (macro-F1)       s3.4
             Grid: n_estimators in {100, 200, 500},
                   max_depth in {None, 10, 20},
                   min_samples_leaf in {1, 2, 5},
                   class_weight in {balanced, None}
  STEP 6  - Group-aware learning curve analysis                             s3.4, s5.5
  STEP 7  - Probability calibration (Isotonic + reliability diagram)        s3.5
  STEP 8  - Group-aware Stratified CV on train + validation-split check     s3.5
  STEP 9  - Held-out test-set evaluation + bootstrap 95% CIs                s3.5
             (threshold selected strictly on val; test evaluated once)
  STEP 10 - McNemar's test vs PHPMD rule baseline + Cohen's g + FP/FN       s3.5
  STEP 11 - Feature importance: MDI + permutation cross-check               s3.4, s4.5
  STEP 12 - SHAP TreeExplainer (global, beeswarm, dependence, interaction,  s3.4, s4.5
             waterfall plots)
  STEP 13 - Sensitivity analysis: label source & feature-set ablation       s3.2.2
  STEP 14 - Per-project generalization analysis on held-out test repos      s3.5, s4.7
  STEP 15 - Model persistence + reproducibility manifest
  STEP 16 - Final summary

================================================================================
ANTI-CIRCULARITY & ANTI-LEAKAGE GUARANTEES (v3.3.1)
================================================================================
1. NO LABEL CIRCULARITY:
   - Primary ground truth comes exclusively from blinded manual annotations in
     `ck_labels.csv` (`gold_review_queue_{train,val,test}.csv`), where source
     code was inspected without exposure to PHPMD or PhpMetrics scores.
   - PHPMD multi-rule flags from `ck_audit_all.csv` are never used as training
     targets in primary mode; they serve solely as an external rule-based
     comparator in Step 10 (McNemar's test) and an optional `--label-mode
     rule-ablation` sensitivity check.
2. NO REPOSITORY / OWNER LEAKAGE:
   - Uses the pre-assigned owner-disjoint `Split` column (`train`, `val`, `test`)
     and asserts zero overlap of `Project` (and `Owner`) across splits.
   - All inner CV folds (GridSearchCV, learning curve, calibration, outer CV)
     use `StratifiedGroupKFold` grouped by `Project` so classes from the same
     repository never appear in both training and validation folds.
3. NO TEST-SET PEEKING:
   - Feature scaling, SMOTE oversampling, hyperparameter selection, probability
     calibration, and classification threshold tuning are fit/selected strictly
     using `train` and `val`. The held-out `test` split is evaluated once.
================================================================================
"""

# ==============================================================================
# 0. IMPORTS AND SETUP
# ==============================================================================

import argparse
import json
import logging
import os
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    learning_curve,
)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("WARNING: shap not installed - SHAP outputs (Step 12) will be skipped.")
    print("         Install with: pip install shap\n")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ==============================================================================
# 1. CONFIGURATION & FEATURE SETS (s3.2 - s3.4)
# ==============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "output_merged_85"

# Thesis core CK + size metrics available in v3.3.1 (7 metrics after RFC/TCC exclusion)
CORE7_FEATURES = [
    "WMC_PDepend",      # Weighted Method Count        - complexity signal
    "LCOM_PhpMetrics",  # Lack of Cohesion of Methods  - cohesion signal
    "CBO_PDepend",      # Coupling Between Objects     - coupling signal
    "DIT_PDepend",      # Depth of Inheritance Tree    - inheritance depth
    "NOC_PDepend",      # Number of Children           - hierarchy root signal
    "NOM_PDepend",      # Number of Methods            - size signal
    "LOC_PDepend",      # Lines of Code                - size signal
]

# Full 21-metric suite extracted in ck_features.csv (PDepend + PhpMetrics)
FULL21_FEATURES = [
    "WMC_PDepend", "CBO_PDepend", "Ca_PDepend", "Ce_PDepend",
    "DIT_PDepend", "NOC_PDepend", "NOM_PDepend", "LOC_PDepend",
    "WMC", "LCOM_PhpMetrics", "Ca", "Ce", "TotalCoupling",
    "Instability", "DIT_Observed", "NOC_Observed",
    "NOM", "LOC", "LLOC", "Halstead_Volume", "MI",
]

# 18-metric rule-ablation set (excludes WMC_PDepend, WMC, NOM to test threshold-decoupled features)
ABLATION18_FEATURES = [
    "CBO_PDepend", "Ca_PDepend", "Ce_PDepend", "DIT_PDepend",
    "NOC_PDepend", "NOM_PDepend", "LOC_PDepend",
    "LCOM_PhpMetrics", "Ca", "Ce", "TotalCoupling",
    "Instability", "DIT_Observed", "NOC_Observed",
    "LOC", "LLOC", "Halstead_Volume", "MI",
]

FEATURE_SETS = {
    "core7": CORE7_FEATURES,
    "full21": FULL21_FEATURES,
    "ablation18": ABLATION18_FEATURES,
}

JOIN_KEYS = ["Project", "Class", "CommitSHA", "Split"]
TARGET = "Label"
PHPMD_RULE_COLS = [
    "CouplingBetweenObjects",
    "ExcessiveClassComplexity",
    "ExcessiveClassLength",
    "ExcessivePublicCount",
    "TooManyFields",
    "TooManyMethods",
]

RANDOM_STATE = 42
MAX_CV_FOLDS = 10
N_BOOTSTRAP = 1000
ALPHA_RAW = 0.05
MAX_WATERFALL_PLOTS = 50

# Hyperparameter grid - thesis s3.4 / s4.2.2
PARAM_GRID = {
    "rf__n_estimators": [100, 200, 500],
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_leaf": [1, 2, 5],
    "rf__class_weight": ["balanced", None],
}


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize join-key casing and strip surrounding whitespace."""
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low == "project" and col != "Project":
            rename_map[col] = "Project"
        elif low == "class" and col != "Class":
            rename_map[col] = "Class"
        elif low == "commitsha" and col != "CommitSHA":
            rename_map[col] = "CommitSHA"
        elif low == "split" and col != "Split":
            rename_map[col] = "Split"
        elif low == "owner" and col != "Owner":
            rename_map[col] = "Owner"
    if rename_map:
        df = df.rename(columns=rename_map)
    for k in JOIN_KEYS:
        if k in df.columns:
            df[k] = df[k].astype(str).str.strip()
    if "Split" in df.columns:
        df["Split"] = df["Split"].str.lower()
    return df


def bootstrap_ci(y_true, y_pred, y_prob, metric_fn, n_boot=N_BOOTSTRAP,
                 alpha=0.05, random_state=RANDOM_STATE, **kwargs):
    """
    Bootstrap 95% CI for any sklearn metric (percentile method).
    Returns (point_estimate, lower_ci, upper_ci).
    """
    rng = np.random.RandomState(random_state)
    arr_pred = y_pred if y_prob is None else y_prob
    point = metric_fn(y_true, arr_pred, **kwargs)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt_b = y_true[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        try:
            s = metric_fn(yt_b, arr_pred[idx], **kwargs)
            if not np.isnan(s):
                scores.append(s)
        except Exception:
            pass
    if not scores:
        return float(point), float("nan"), float("nan")
    lo = np.percentile(scores, 100 * alpha / 2)
    hi = np.percentile(scores, 100 * (1 - alpha / 2))
    return float(point), float(lo), float(hi)


def cluster_bootstrap_ci(y_true, y_pred, y_prob, groups, metric_fn,
                         n_boot=N_BOOTSTRAP, alpha=0.05,
                         random_state=RANDOM_STATE, **kwargs):
    """
    Project-level cluster bootstrap 95% CI to account for intra-repository
    correlation on held-out test projects.
    """
    rng = np.random.RandomState(random_state)
    arr_pred = y_pred if y_prob is None else y_prob
    point = metric_fn(y_true, arr_pred, **kwargs)
    unique_groups = np.unique(groups)
    group_indices = {g: np.where(groups == g)[0] for g in unique_groups}
    scores = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_indices[g] for g in sampled_groups])
        yt_b = y_true[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        try:
            s = metric_fn(yt_b, arr_pred[idx], **kwargs)
            if not np.isnan(s):
                scores.append(s)
        except Exception:
            pass
    if not scores:
        return float(point), float("nan"), float("nan")
    lo = np.percentile(scores, 100 * alpha / 2)
    hi = np.percentile(scores, 100 * (1 - alpha / 2))
    return float(point), float(lo), float(hi)


def rank_biserial(u_stat, n1, n2):
    """Rank-biserial correlation from Mann-Whitney U: r = 1 - (2*U / (n1*n2))."""
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def cliffs_delta(group_a, group_b):
    """
    Exact Cliff's Delta non-parametric effect size, vectorized in chunks.
    Thresholds (Romano et al., 2006): |delta| < 0.147 negligible, < 0.33 small,
    < 0.474 medium, >= 0.474 large.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    chunk_size = max(1, 2_000_000 // max(1, len(b)))
    dom = 0.0
    for start in range(0, len(a), chunk_size):
        sub_a = a[start:start + chunk_size]
        dom += np.sign(sub_a[:, None] - b[None, :]).sum()
    return float(dom / (len(a) * len(b)))


def ece_score(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (lower = better calibrated)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        frac_pos = y_true[mask].mean()
        mean_prob = y_prob[mask].mean()
        ece += (mask.sum() / n) * abs(mean_prob - frac_pos)
    return float(ece)


def make_group_cv(y: np.ndarray, groups: np.ndarray, desired_splits: int,
                  random_state: int = RANDOM_STATE):
    """
    Construct a leak-free StratifiedGroupKFold splitter grouped by repository,
    automatically bounding n_splits to the available positive/negative groups.
    """
    pos_groups = len(np.unique(groups[y == 1]))
    neg_groups = len(np.unique(groups[y == 0]))
    usable = min(desired_splits, pos_groups, neg_groups)
    if usable >= 2:
        return StratifiedGroupKFold(n_splits=usable, shuffle=True, random_state=random_state), usable, "StratifiedGroupKFold"
    fallback_splits = max(2, min(desired_splits, int(y.sum()), int((1 - y).sum())))
    return StratifiedKFold(n_splits=fallback_splits, shuffle=True, random_state=random_state), fallback_splits, "StratifiedKFold(fallback)"


def determine_safe_smote_k(y: np.ndarray, cv_splitter, groups: np.ndarray, default_k: int = 5) -> int:
    """Ensure SMOTE k_neighbors never exceeds (min_train_fold_positives - 1)."""
    min_pos = int(y.sum())
    for tr_idx, _ in cv_splitter.split(np.zeros((len(y), 1)), y, groups):
        fold_pos = int(y[tr_idx].sum())
        if fold_pos < min_pos:
            min_pos = fold_pos
    return max(1, min(default_k, min_pos - 1))


def build_phpmd_flag(audit_df: pd.DataFrame) -> pd.Series:
    """
    Build deterministic PHPMD rule baseline flag from ck_audit_all.csv:
    - Uses PHPMD_GodClass == 1 if present and non-zero, OR
    - Composite multi-smell trigger (>= 3 of the 6 granular design/size rules).
    """
    god_col = pd.to_numeric(audit_df.get("PHPMD_GodClass", 0), errors="coerce").fillna(0)
    avail_rules = [c for c in PHPMD_RULE_COLS if c in audit_df.columns]
    if avail_rules:
        smell_sum = audit_df[avail_rules].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    elif "PHPMD_SmellCount" in audit_df.columns:
        smell_sum = pd.to_numeric(audit_df["PHPMD_SmellCount"], errors="coerce").fillna(0)
    else:
        smell_sum = pd.Series(0, index=audit_df.index)
    return ((god_col >= 1) | (smell_sum >= 3)).astype(int)


# ==============================================================================
# MAIN EXPERIMENT PIPELINE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Leakage- and Circularity-Free God Class Detection (Thesis v3.3.1)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to v3.3.1 output directory (default: output_merged_85)",
    )
    parser.add_argument(
        "--feature-set",
        choices=["core7", "full21", "ablation18"],
        default="core7",
        help="Feature subset to evaluate (default: core7 thesis metrics)",
    )
    parser.add_argument(
        "--label-mode",
        choices=["manual", "rule-ablation"],
        default="manual",
        help="Ground-truth source: 'manual' (ck_labels.csv, primary) or 'rule-ablation' (PHPMD composite smoke-test)",
    )
    parser.add_argument(
        "--min-project-classes",
        type=int,
        default=1,
        help="Minimum retained classes per project (default: 1; set e.g. 5 to drop 1-class repos)",
    )
    args = parser.parse_args()

    run_start = time.time()
    data_dir = args.data_dir.resolve()
    features_path = data_dir / "ck_features.csv"
    labels_path = data_dir / "ck_labels.csv"
    audit_path = data_dir / "ck_audit_all.csv"

    run_tag = f"{args.label_mode}_{args.feature_set}"
    output_dir = data_dir / f"ml_{run_tag}"
    shap_dir = output_dir / "shap"
    output_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(output_dir / "experiment.log"),
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info("Experiment started (%s)", run_tag)

    features = FEATURE_SETS[args.feature_set]
    n_tests = len(features)
    alpha_bonferroni = ALPHA_RAW / n_tests

    print("=" * 74)
    print("THESIS EXPERIMENT RE-RUN (v3.3.1 - ANTI-CIRCULARITY & ANTI-LEAKAGE)")
    print("=" * 74)
    print(f"  Data directory   : {data_dir}")
    print(f"  Output directory : {output_dir}")
    print(f"  Label mode       : {args.label_mode}")
    print(f"  Feature set      : {args.feature_set} ({len(features)} features)")
    print(f"  Features         : {features}")
    print(f"  Random state     : {RANDOM_STATE}")
    print(f"  Bootstrap N      : {N_BOOTSTRAP}")
    print(f"  alpha raw / Bonf.: {ALPHA_RAW} / {alpha_bonferroni:.4f}")
    print(f"  SHAP available   : {SHAP_AVAILABLE}\n")

    # ==========================================================================
    # STEP 1 - DATA LOADING, STRICT JOIN & CIRCULARITY/LEAKAGE CHECKS (s3.2)
    # ==========================================================================
    print("=" * 74)
    print("STEP 1 - Data Loading, Strict Schema Join & Leakage Verification (s3.2)")
    print("=" * 74)

    if not features_path.exists():
        raise FileNotFoundError(f"Missing features file: {features_path}")

    feat_df = normalize_columns(pd.read_csv(features_path, encoding="utf-8-sig"))
    print(f"Loaded ck_features.csv : {feat_df.shape[0]:,} rows across {feat_df['Project'].nunique()} projects")

    # Left-join PHPMD audit flags for external baseline comparison in Step 10
    if audit_path.exists():
        audit_df = normalize_columns(pd.read_csv(audit_path, encoding="utf-8-sig"))
        audit_df["PHPMD_Flag"] = build_phpmd_flag(audit_df)
        keep_audit = [c for c in JOIN_KEYS + ["PHPMD_Flag", "PHPMD_SmellCount"] if c in audit_df.columns]
        audit_sub = audit_df[keep_audit].drop_duplicates(subset=JOIN_KEYS)
        feat_df = feat_df.merge(audit_sub, on=JOIN_KEYS, how="left")
        feat_df["PHPMD_Flag"] = feat_df["PHPMD_Flag"].fillna(0).astype(int)
    else:
        print("WARNING: ck_audit_all.csv not found; McNemar comparison will be skipped.")

    # Attach ground-truth labels without circularity
    if args.label_mode == "manual":
        if not labels_path.exists():
            raise FileNotFoundError(f"Missing labels file: {labels_path}")
        lbl_df = normalize_columns(pd.read_csv(labels_path, encoding="utf-8-sig"))
        lbl_df[TARGET] = pd.to_numeric(lbl_df[TARGET], errors="coerce")
        lbl_df = lbl_df[lbl_df[TARGET].isin([0, 1])].copy()

        if len(lbl_df) == 0:
            print("\n[HALT] ck_labels.csv has 0 independent manual labels.")
            print("       Complete manual annotation in gold_review_queue_{train,val,test}.csv,")
            print("       run Run-PhpMetrics-PHPMD-v3.3.2.ps1 -RebuildCSV -ManualLabels ...,")
            print("       or run with '--label-mode rule-ablation' for a non-primary pipeline test.")
            sys.exit(1)

        df = feat_df.merge(
            lbl_df[JOIN_KEYS + [TARGET] + (["LabelSource"] if "LabelSource" in lbl_df.columns else [])],
            on=JOIN_KEYS,
            how="inner",
        )
        print(f"Inner-joined with ck_labels.csv : {len(df):,} manually labeled classes")
    else:
        print("\n[NOTE] Running in 'rule-ablation' mode (composite PHPMD rule target).")
        print("       Use ONLY for pipeline verification or sensitivity analysis, NOT primary thesis results.")
        if "PHPMD_Flag" not in feat_df.columns:
            raise RuntimeError("PHPMD_Flag unavailable for rule-ablation mode.")
        df = feat_df.copy()
        df[TARGET] = df["PHPMD_Flag"].astype(int)
        df["LabelSource"] = "PHPMD-composite-rule-ablation"

    # Drop repositories below minimum class threshold if requested
    if args.min_project_classes > 1:
        proj_counts = df["Project"].value_counts()
        valid_projs = proj_counts[proj_counts >= args.min_project_classes].index
        before = len(df)
        df = df[df["Project"].isin(valid_projs)].copy()
        print(f"Filtered projects with < {args.min_project_classes} classes: {before - len(df)} rows removed")

    # Coerce features & drop rows missing PDepend metrics (no silent zero-imputation)
    for col in features + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing = df[features + [TARGET]].isnull().sum()
    if missing.any():
        print(f"\nIncomplete feature rows excluded (no zero-imputation):\n{missing[missing > 0].to_string()}")
        df = df.dropna(subset=features + [TARGET]).copy()

    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)

    has_label_source = "LabelSource" in df.columns
    if has_label_source:
        print(f"\nLabel source distribution:\n{df['LabelSource'].value_counts().to_string()}")

    print(f"\nFinal modeling dataset : {len(df):,} classes across {df['Project'].nunique()} projects")
    lc = df[TARGET].value_counts()
    print(f"  God Class     (1) : {lc.get(1, 0):>6,} ({lc.get(1, 0) / len(df) * 100:.2f}%)")
    print(f"  Non-God Class (0) : {lc.get(0, 0):>6,} ({lc.get(0, 0) / len(df) * 100:.2f}%)")

    # ==========================================================================
    # STEP 2 - EDA + MANN-WHITNEY U + EFFECT SIZES + BONFERRONI (s3.3)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 2 - EDA + Mann-Whitney U + Effect Sizes + Bonferroni (s3.3)")
    print("=" * 74)

    # Compute EDA statistics on the training partition to prevent test-set leakage
    eda_df = df[df["Split"] == "train"].copy()
    if len(eda_df) == 0 or eda_df[TARGET].nunique() < 2:
        eda_df = df.copy()
        print("  (Using full labeled set for EDA summary because train split lacks both classes)")
    else:
        print(f"  (Computed strictly on train partition: n={len(eda_df):,} classes)")

    god_mask = eda_df[TARGET] == 1
    nongod_mask = eda_df[TARGET] == 0

    print("\nFeature means by label (Train Set):")
    print(eda_df.groupby(TARGET)[features].mean().round(2).to_string())

    print(f"\nMann-Whitney U tests (alpha_raw={ALPHA_RAW}, alpha_Bonferroni={alpha_bonferroni:.4f}):")
    header = (
        f"\n  {'Metric':<16} {'U-stat':>12}  {'p-value':>12}  "
        f"{'Sig(raw)':>9}  {'Sig(Bonf)':>10}  "
        f"{'r_rb':>7}  {'Cliffs_d':>9}  {'Effect':>10}"
    )
    print(header)
    print("  " + "-" * 93)

    mwu_rows = []
    for feat in features:
        god_vals = eda_df.loc[god_mask, feat].dropna().values
        nongod_vals = eda_df.loc[nongod_mask, feat].dropna().values
        u_stat, p_val = stats.mannwhitneyu(god_vals, nongod_vals, alternative="two-sided")
        sig_raw = p_val < ALPHA_RAW
        sig_bonf = p_val < alpha_bonferroni
        r_rb = rank_biserial(u_stat, len(god_vals), len(nongod_vals))
        d_cliff = cliffs_delta(god_vals, nongod_vals)
        abs_d = abs(d_cliff)
        mag = (
            "large" if abs_d >= 0.474 else
            "medium" if abs_d >= 0.330 else
            "small" if abs_d >= 0.147 else "negligible"
        )
        print(
            f"  {feat:<16} {u_stat:>12.1f}  {p_val:>12.4e}  "
            f"{'Yes' if sig_raw else 'No':>9}  "
            f"{'Yes' if sig_bonf else 'No':>10}  "
            f"{r_rb:>7.4f}  {d_cliff:>9.4f}  {mag:>10}"
        )
        mwu_rows.append({
            "Feature": feat,
            "U_stat": u_stat,
            "p_value": p_val,
            "significant_raw": sig_raw,
            "significant_bonferroni": sig_bonf,
            "rank_biserial_r": round(r_rb, 4),
            "cliffs_delta": round(d_cliff, 4),
            "effect_magnitude": mag,
        })

    mwu_df = pd.DataFrame(mwu_rows)
    mwu_df.to_csv(output_dir / "mannwhitney_discriminability.csv", index=False)

    discriminative_raw = mwu_df[mwu_df["significant_raw"]]["Feature"].tolist()
    discriminative_bonf = mwu_df[mwu_df["significant_bonferroni"]]["Feature"].tolist()
    print(f"\n  Discriminative (p < {ALPHA_RAW})         : {discriminative_raw}")
    print(f"  Discriminative (Bonferroni-corrected) : {discriminative_bonf}")

    # Feature distributions grid
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.asarray(axes).flatten()
    for i, feat in enumerate(features):
        god_v = eda_df.loc[god_mask, feat]
        nongod_v = eda_df.loc[nongod_mask, feat]
        axes[i].hist(
            nongod_v.clip(upper=nongod_v.quantile(0.99)),
            bins=35, alpha=0.6, label="Non-God", color="#4C9BE8", density=True,
        )
        axes[i].hist(
            god_v.clip(upper=god_v.quantile(0.99)),
            bins=35, alpha=0.6, label="God Class", color="#E8504C", density=True,
        )
        r_info = mwu_df.set_index("Feature").loc[feat]
        axes[i].set_title(
            f"{feat}\n(p={r_info['p_value']:.2e}, d={r_info['cliffs_delta']:.3f} {r_info['effect_magnitude']})",
            fontsize=9.5,
        )
        axes[i].legend(fontsize=8)
        axes[i].set_xlabel("Value (clipped at P99)", fontsize=8)
    for j in range(len(features), len(axes)):
        axes[j].axis("off")
    fig.suptitle(
        "Feature Distributions (Train Split): God Class vs Non-God Class\n"
        "(Mann-Whitney U p-values; d = Cliff's delta)",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Correlation matrix
    fig, ax = plt.subplots(figsize=(max(8, len(features)), max(6, int(len(features) * 0.8))))
    sns.heatmap(
        eda_df[features].corr(), annot=True, fmt=".2f",
        cmap="coolwarm", center=0, square=True, ax=ax, annot_kws={"size": 8},
    )
    ax.set_title("CK Metrics Feature Correlation Matrix (Train Split)", fontsize=12, pad=12)
    plt.tight_layout()
    fig.savefig(output_dir / "feature_correlation.png", dpi=150)
    plt.close()
    print(f"  Saved: mannwhitney_discriminability.csv, feature_distributions.png, feature_correlation.png")

    # ==========================================================================
    # STEP 3 - OWNER-DISJOINT TRAIN / VAL / TEST SPLIT VERIFICATION (s3.4)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 3 - Owner-Disjoint Train / Val / Test Split Verification (s3.4)")
    print("=" * 74)

    train_mask = df["Split"] == "train"
    val_mask = df["Split"] == "val"
    test_mask = df["Split"] == "test"

    train_projs = set(df.loc[train_mask, "Project"])
    val_projs = set(df.loc[val_mask, "Project"])
    test_projs = set(df.loc[test_mask, "Project"])

    assert len(train_projs & val_projs) == 0, "LEAKAGE DETECTED: train and val share projects!"
    assert len(train_projs & test_projs) == 0, "LEAKAGE DETECTED: train and test share projects!"
    assert len(val_projs & test_projs) == 0, "LEAKAGE DETECTED: val and test share projects!"

    if "Owner" in df.columns:
        train_owners = set(df.loc[train_mask, "Owner"].dropna())
        val_owners = set(df.loc[val_mask, "Owner"].dropna())
        test_owners = set(df.loc[test_mask, "Owner"].dropna())
        assert len(train_owners & val_owners) == 0, "LEAKAGE DETECTED: train and val share owners!"
        assert len(train_owners & test_owners) == 0, "LEAKAGE DETECTED: train and test share owners!"
        assert len(val_owners & test_owners) == 0, "LEAKAGE DETECTED: val and test share owners!"
        print("  [VERIFIED] Zero repository AND zero GitHub owner overlap across train/val/test.")
    else:
        print("  [VERIFIED] Zero repository overlap across train/val/test.")

    idx_train = np.where(train_mask)[0]
    idx_val = np.where(val_mask)[0]
    idx_test = np.where(test_mask)[0]

    X_train, y_train = df.loc[idx_train, features].values, df.loc[idx_train, TARGET].values
    X_val, y_val = df.loc[idx_val, features].values, df.loc[idx_val, TARGET].values
    X_test, y_test = df.loc[idx_test, features].values, df.loc[idx_test, TARGET].values

    groups_train = df.loc[idx_train, "Project"].values
    groups_val = df.loc[idx_val, "Project"].values
    groups_test = df.loc[idx_test, "Project"].values

    for s_name, xs, ys, ps in [
        ("Train", X_train, y_train, train_projs),
        ("Val", X_val, y_val, val_projs),
        ("Test", X_test, y_test, test_projs),
    ]:
        prev = (ys.mean() * 100) if len(ys) > 0 else 0.0
        print(f"  {s_name:<6} : {len(xs):>6,} classes | {len(ps):>2} projects | God Class: {int(ys.sum()):>5,} ({prev:.1f}%)")

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise RuntimeError("All three splits (train, val, test) must contain labeled instances.")
    if y_train.sum() < 2 or y_val.sum() < 1 or y_test.sum() < 1:
        raise RuntimeError("Each split must contain at least 1 positive God Class (and >= 2 in train).")

    # ==========================================================================
    # STEP 4 - PIPELINE: StandardScaler -> SMOTE -> RF + OOB (s3.3, s3.4)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 4 - Leak-Free Pipeline: StandardScaler -> SMOTE -> RF + OOB (s3.3, s3.4)")
    print("=" * 74)

    inner_cv, n_inner_splits, inner_cv_name = make_group_cv(y_train, groups_train, desired_splits=5)
    safe_k = determine_safe_smote_k(y_train, inner_cv, groups_train, default_k=5)

    pipeline = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=safe_k)),
        ("rf", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            oob_score=True,
        )),
    ])

    print(f"  1. StandardScaler   - Z-score normalization (fit inside training folds only)")
    print(f"  2. SMOTE            - minority oversampling in training folds only (k_neighbors={safe_k})")
    print(f"  3. RandomForest     - classifier with OOB scoring")
    print(f"  4. Group Splitter   - {inner_cv_name} (n_splits={n_inner_splits}, grouped by Project)")

    # ==========================================================================
    # STEP 5 - GROUP-AWARE GRIDSEARCHCV HYPERPARAMETER TUNING (s3.4)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 5 - Group-Aware Hyperparameter Tuning (GridSearchCV, macro-F1, s3.4)")
    print("=" * 74)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        cv=inner_cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    total_combos = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(f"Grid: {total_combos} combinations x {n_inner_splits} repository-disjoint folds\n")
    grid_search.fit(X_train, y_train, groups=groups_train)

    print(f"\nBest parameters found:")
    for k, v in grid_search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Best group-CV macro-F1: {grid_search.best_score_:.4f}")

    best_pipeline = grid_search.best_estimator_
    rf_best = best_pipeline.named_steps["rf"]
    if hasattr(rf_best, "oob_score_"):
        print(f"  OOB Score: {rf_best.oob_score_:.4f} (sanity check vs group-CV)")

    pd.DataFrame(grid_search.cv_results_).to_csv(output_dir / "gridsearch_results.csv", index=False)
    print(f"  Saved: gridsearch_results.csv")

    # ==========================================================================
    # STEP 6 - GROUP-AWARE LEARNING CURVE ANALYSIS (s3.4, s5.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 6 - Group-Aware Learning Curve Analysis (s3.4, s5.5)")
    print("=" * 74)

    lc_cv, n_lc_splits, _ = make_group_cv(y_train, groups_train, desired_splits=5)
    train_sizes_rel = np.linspace(0.20, 1.00, 9)

    try:
        train_sizes_abs, train_scores, val_scores = learning_curve(
            best_pipeline,
            X_train,
            y_train,
            groups=groups_train,
            train_sizes=train_sizes_rel,
            cv=lc_cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        valid_cols = ~np.isnan(val_scores).all(axis=1)
        train_sizes_abs = train_sizes_abs[valid_cols]
        train_mean = np.nanmean(train_scores[valid_cols], axis=1)
        train_std = np.nanstd(train_scores[valid_cols], axis=1)
        val_mean = np.nanmean(val_scores[valid_cols], axis=1)
        val_std = np.nanstd(val_scores[valid_cols], axis=1)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(train_sizes_abs, train_mean, "o-", color="#E8504C", label="Training F1")
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#E8504C")
        ax.plot(train_sizes_abs, val_mean, "s-", color="#4C9BE8", label=f"Group-CV Val F1 ({n_lc_splits}-fold)")
        ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#4C9BE8")
        ax.set_xlabel("Training Set Size (Classes)", fontsize=11)
        ax.set_ylabel("Macro F1-Score", fontsize=11)
        ax.set_title("Group-Aware Learning Curve - Random Forest God Class Detection", fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        fig.savefig(output_dir / "learning_curve.png", dpi=150)
        plt.close()

        plateau_delta = abs(val_mean[-1] - val_mean[-2]) if len(val_mean) >= 2 else 0.0
        plateau_msg = "PLATEAU" if plateau_delta < 0.005 else "STILL RISING"
        print(f"  Final group-CV F1: {val_mean[-1]:.4f} +/- {val_std[-1]:.4f}")
        print(f"  Delta last two points: {plateau_delta:.4f} -> {plateau_msg}")

        pd.DataFrame({
            "train_size": train_sizes_abs,
            "train_f1_mean": train_mean,
            "train_f1_std": train_std,
            "val_f1_mean": val_mean,
            "val_f1_std": val_std,
        }).to_csv(output_dir / "learning_curve.csv", index=False)
        print(f"  Saved: learning_curve.csv, learning_curve.png")
    except Exception as e:
        val_mean = np.array([float("nan")])
        val_std = np.array([float("nan")])
        plateau_msg = "SKIPPED"
        print(f"  WARNING: Learning curve skipped on small sample subset ({e})")

    # ==========================================================================
    # STEP 7 - PROBABILITY CALIBRATION & VALIDATION THRESHOLD SELECTION (s3.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 7 - Probability Calibration (Isotonic) & Val Threshold Selection (s3.5)")
    print("=" * 74)

    cal_method = "isotonic" if len(X_train) >= 1000 else "sigmoid"
    cal_cv, n_cal_splits, _ = make_group_cv(y_train, groups_train, desired_splits=5)
    cal_splits = list(cal_cv.split(X_train, y_train, groups_train))

    calibrated_pipeline = CalibratedClassifierCV(
        estimator=best_pipeline,
        method=cal_method,
        cv=cal_splits,
    )
    calibrated_pipeline.fit(X_train, y_train)

    # Evaluate calibration and select optimal probability threshold strictly on VAL
    y_val_prob_uncal = best_pipeline.predict_proba(X_val)[:, 1]
    y_val_prob_cal = calibrated_pipeline.predict_proba(X_val)[:, 1]

    ece_val_uncal = ece_score(y_val, y_val_prob_uncal)
    ece_val_cal = ece_score(y_val, y_val_prob_cal)
    brier_val_uncal = brier_score_loss(y_val, y_val_prob_uncal)
    brier_val_cal = brier_score_loss(y_val, y_val_prob_cal)

    print(f"  Calibration method : {cal_method} ({n_cal_splits}-fold group CV on train)")
    print(f"  Val Uncalibrated   - ECE: {ece_val_uncal:.4f}  Brier: {brier_val_uncal:.4f}")
    print(f"  Val Calibrated     - ECE: {ece_val_cal:.4f}  Brier: {brier_val_cal:.4f}")

    # Select decision threshold on VAL (prevents test-set threshold leakage!)
    thresh_rows = []
    for t in np.arange(0.10, 0.91, 0.05):
        t_val = round(float(t), 2)
        y_t = (y_val_prob_uncal >= t_val).astype(int)
        if y_t.sum() == 0 or y_t.sum() == len(y_t):
            continue
        thresh_rows.append({
            "threshold": t_val,
            "val_F1_macro": round(f1_score(y_val, y_t, average="macro", zero_division=0), 4),
            "val_Precision": round(precision_score(y_val, y_t, zero_division=0), 4),
            "val_Recall": round(recall_score(y_val, y_t, zero_division=0), 4),
            "val_MCC": round(matthews_corrcoef(y_val, y_t), 4),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    if len(thresh_df) > 0:
        best_thresh = float(thresh_df.loc[thresh_df["val_F1_macro"].idxmax(), "threshold"])
        best_val_f1 = float(thresh_df["val_F1_macro"].max())
    else:
        best_thresh = 0.50
        best_val_f1 = f1_score(y_val, (y_val_prob_uncal >= 0.50).astype(int), average="macro", zero_division=0)
    thresh_df.to_csv(output_dir / "threshold_analysis_val.csv", index=False)
    print(f"  Val-selected optimal threshold : {best_thresh:.2f} (Val F1_macro = {best_val_f1:.4f})")

    # Reliability diagram on held-out Test set
    y_prob_uncal = best_pipeline.predict_proba(X_test)[:, 1]
    y_prob_cal = calibrated_pipeline.predict_proba(X_test)[:, 1]
    ece_uncal = ece_score(y_test, y_prob_uncal)
    ece_cal = ece_score(y_test, y_prob_cal)
    brier_uncal = brier_score_loss(y_test, y_prob_uncal)
    brier_cal = brier_score_loss(y_test, y_prob_cal)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, probs, title in [
        (axes[0], y_prob_uncal, "Uncalibrated RF"),
        (axes[1], y_prob_cal, f"Calibrated RF ({cal_method.capitalize()})"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=min(10, max(3, len(y_test) // 15)), strategy="uniform")
        ax.plot(mean_pred, frac_pos, "s-", color="#E8504C", label="Model")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"Reliability Diagram (Test Split)\n{title}")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_dir / "calibration_reliability.png", dpi=150)
    plt.close()
    print(f"  Saved: calibration_reliability.png, threshold_analysis_val.csv")

    # ==========================================================================
    # STEP 8 - GROUP-AWARE STRATIFIED CV ON TRAIN + VAL SPLIT METRICS (s3.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 8 - Group-Aware Stratified CV (Train) + Val Split Metrics (s3.5)")
    print("=" * 74)

    outer_cv, n_outer_splits, outer_cv_name = make_group_cv(y_train, groups_train, desired_splits=MAX_CV_FOLDS)

    cv_results = cross_validate(
        best_pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=outer_cv,
        scoring={
            "precision": "precision_macro",
            "recall": "recall_macro",
            "f1": "f1_macro",
            "roc_auc": "roc_auc",
            "mcc": "matthews_corrcoef",
            "pr_auc": "average_precision",
        },
        return_train_score=False,
        n_jobs=-1,
    )

    print(f"\n{n_outer_splits}-Fold {outer_cv_name} Results on Train (mean +/- std):")
    print(f"  {'Metric':<12}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print("  " + "-" * 55)
    cv_metric_keys = ["f1", "precision", "recall", "roc_auc", "mcc", "pr_auc"]
    for metric in cv_metric_keys:
        vals = cv_results[f"test_{metric}"]
        print(
            f"  {metric:<12}  {np.nanmean(vals):>8.4f}  {np.nanstd(vals):>8.4f}  "
            f"{np.nanmin(vals):>8.4f}  {np.nanmax(vals):>8.4f}"
        )

    cv_df = pd.DataFrame({
        k.replace("test_", ""): v
        for k, v in cv_results.items() if k.startswith("test_")
    })
    cv_df.index = [f"Fold_{i+1}" for i in range(n_outer_splits)]
    cv_df.index.name = "fold"
    cv_df.to_csv(output_dir / "cv_results.csv")

    # Also record dedicated Val split metrics
    y_val_pred_default = (y_val_prob_uncal >= 0.50).astype(int)
    y_val_pred_tuned = (y_val_prob_uncal >= best_thresh).astype(int)
    val_metrics_df = pd.DataFrame([{
        "Val_F1_macro_default050": round(f1_score(y_val, y_val_pred_default, average="macro", zero_division=0), 4),
        "Val_F1_macro_tuned": round(f1_score(y_val, y_val_pred_tuned, average="macro", zero_division=0), 4),
        "Val_Selected_Threshold": best_thresh,
        "Val_ROC_AUC": round(roc_auc_score(y_val, y_val_prob_uncal), 4),
        "Val_PR_AUC": round(average_precision_score(y_val, y_val_prob_uncal), 4),
        "Val_MCC_default050": round(matthews_corrcoef(y_val, y_val_pred_default), 4),
        "Val_MCC_tuned": round(matthews_corrcoef(y_val, y_val_pred_tuned), 4),
    }])
    val_metrics_df.to_csv(output_dir / "val_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 6, figsize=(20, 5))
    metric_labels = ["F1 (macro)", "Precision", "Recall", "ROC-AUC", "MCC", "PR-AUC"]
    colors_plot = ["#50C878", "#4C9BE8", "#E8504C", "#FF9500", "#9B59B6", "#1ABC9C"]
    for ax, metric, label, color in zip(axes, cv_metric_keys, metric_labels, colors_plot):
        vals = cv_results[f"test_{metric}"]
        vals = vals[~np.isnan(vals)]
        ax.boxplot(
            vals, patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.6),
            medianprops=dict(color="black", linewidth=2),
        )
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.axhline(vals.mean(), color="black", linestyle="--", alpha=0.5, linewidth=1)
        ax.text(1.15, vals.mean(), f"{vals.mean():.3f}", va="center", fontsize=8)
        ax.set_xticks([])
    fig.suptitle(f"{n_outer_splits}-Fold Group-Aware Cross-Validation Results (Train Split)", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_dir / "cv_boxplots.png", dpi=150)
    plt.close()
    print(f"  Saved: cv_results.csv, val_metrics.csv, cv_boxplots.png")

    # ==========================================================================
    # STEP 9 - FINAL HELD-OUT TEST EVALUATION + BOOTSTRAP 95% CIs (s3.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 9 - Final Evaluation on Held-Out Test Set + Bootstrap 95% CIs (s3.5)")
    print("=" * 74)

    y_pred_prob = y_prob_uncal
    y_pred_default = (y_pred_prob >= 0.50).astype(int)
    y_pred = (y_pred_prob >= best_thresh).astype(int)

    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_def = f1_score(y_test, y_pred_default, average="macro", zero_division=0)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    pr_auc = average_precision_score(y_test, y_pred_prob)
    mcc = matthews_corrcoef(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)

    print(f"\nUsing Val-selected threshold = {best_thresh:.2f} (default 0.50 F1_macro = {f1_def:.4f})")
    print("Computing instance & project-cluster bootstrap 95% CIs (1,000 resamples)...")

    ci_f1 = bootstrap_ci(y_test, y_pred, None, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0))
    ci_prec = bootstrap_ci(y_test, y_pred, None, lambda yt, yp: precision_score(yt, yp, average="macro", zero_division=0))
    ci_rec = bootstrap_ci(y_test, y_pred, None, lambda yt, yp: recall_score(yt, yp, average="macro", zero_division=0))
    ci_auc = bootstrap_ci(y_test, None, y_pred_prob, lambda yt, yp: roc_auc_score(yt, yp))
    ci_pr = bootstrap_ci(y_test, None, y_pred_prob, lambda yt, yp: average_precision_score(yt, yp))
    ci_mcc = bootstrap_ci(y_test, y_pred, None, lambda yt, yp: matthews_corrcoef(yt, yp))

    # Project-cluster bootstrap CI for F1_macro & ROC-AUC
    cci_f1 = cluster_bootstrap_ci(
        y_test, y_pred, None, groups_test,
        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
    )
    cci_auc = cluster_bootstrap_ci(
        y_test, None, y_pred_prob, groups_test,
        lambda yt, yp: roc_auc_score(yt, yp),
    )

    print(f"\nHeld-Out Test Set Metrics (19 Owner-Disjoint Projects):")
    print(f"  {'Metric':<18} {'Point':>8}  {'Instance 95% CI':>22}  {'Cluster 95% CI':>22}")
    print("  " + "-" * 76)
    print(f"  {'F1 (macro, tuned)':<18} {f1:>8.4f}  [{ci_f1[1]:.4f}, {ci_f1[2]:.4f}]      [{cci_f1[1]:.4f}, {cci_f1[2]:.4f}]")
    print(f"  {'Precision (macro)':<18} {precision:>8.4f}  [{ci_prec[1]:.4f}, {ci_prec[2]:.4f}]")
    print(f"  {'Recall (macro)':<18} {recall:>8.4f}  [{ci_rec[1]:.4f}, {ci_rec[2]:.4f}]")
    print(f"  {'ROC-AUC':<18} {roc_auc:>8.4f}  [{ci_auc[1]:.4f}, {ci_auc[2]:.4f}]      [{cci_auc[1]:.4f}, {cci_auc[2]:.4f}]")
    print(f"  {'PR-AUC':<18} {pr_auc:>8.4f}  [{ci_pr[1]:.4f}, {ci_pr[2]:.4f}]")
    print(f"  {'MCC':<18} {mcc:>8.4f}  [{ci_mcc[1]:.4f}, {ci_mcc[2]:.4f}]")
    print(f"\n  F1 (macro, t=0.50): {f1_def:.4f}")
    print(f"  Cohen's Kappa     : {kappa:.4f}")
    print(f"  Test ECE (uncal.) : {ece_uncal:.4f} | Brier: {brier_uncal:.4f}")
    print(f"  Test ECE (calib.) : {ece_cal:.4f} | Brier: {brier_cal:.4f}")

    print("\nClassification Report (Held-Out Test Split):")
    print(classification_report(y_test, y_pred, target_names=["Non-God Class", "God Class"], digits=4))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion Matrix: TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")

    pd.DataFrame([{
        "Threshold_ValSelected": best_thresh,
        "F1_macro": f1, "F1_macro_CI_lo": ci_f1[1], "F1_macro_CI_hi": ci_f1[2],
        "F1_macro_ClusterCI_lo": cci_f1[1], "F1_macro_ClusterCI_hi": cci_f1[2],
        "F1_macro_default050": f1_def,
        "Precision_macro": precision, "Prec_CI_lo": ci_prec[1], "Prec_CI_hi": ci_prec[2],
        "Recall_macro": recall, "Rec_CI_lo": ci_rec[1], "Rec_CI_hi": ci_rec[2],
        "ROC_AUC": roc_auc, "AUC_CI_lo": ci_auc[1], "AUC_CI_hi": ci_auc[2],
        "ROC_AUC_ClusterCI_lo": cci_auc[1], "ROC_AUC_ClusterCI_hi": cci_auc[2],
        "PR_AUC": pr_auc, "PRAUC_CI_lo": ci_pr[1], "PRAUC_CI_hi": ci_pr[2],
        "MCC": mcc, "MCC_CI_lo": ci_mcc[1], "MCC_CI_hi": ci_mcc[2],
        "Cohens_Kappa": kappa,
        "ECE_uncalibrated": ece_uncal, "ECE_calibrated": ece_cal,
        "Brier_uncalibrated": brier_uncal, "Brier_calibrated": brier_cal,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }]).to_csv(output_dir / "test_metrics.csv", index=False)

    for plot_fn, y_p, name, path in [
        (RocCurveDisplay.from_predictions, y_pred_prob, f"Random Forest (AUC={roc_auc:.4f})", "roc_curve.png"),
        (PrecisionRecallDisplay.from_predictions, y_pred_prob, f"Random Forest (PR-AUC={pr_auc:.4f})", "pr_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 6))
        plot_fn(y_test, y_p, name=name, ax=ax).line_.set_color("#E8504C")
        plt.tight_layout()
        fig.savefig(output_dir / path, dpi=150)
        plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-God Class", "God Class"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion Matrix - Random Forest (t={best_thresh:.2f})\nHeld-Out Test Split")
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"  Saved: test_metrics.csv, roc_curve.png, pr_curve.png, confusion_matrix.png")

    # ==========================================================================
    # STEP 10 - McNemar's TEST vs PHPMD + Cohen's g + FP/FN ANALYSIS (s3.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 10 - McNemar's Test vs PHPMD Rule Baseline + Cohen's g + FP/FN (s3.5)")
    print("=" * 74)

    if "PHPMD_Flag" not in df.columns:
        print("  WARNING: 'PHPMD_Flag' column not found - skipping McNemar's test.")
    else:
        test_df = df.iloc[idx_test].copy()
        phpmd_pred = test_df["PHPMD_Flag"].values.astype(int)

        rf_correct = (y_pred == y_test)
        phpmd_correct = (phpmd_pred == y_test)

        b = int(np.sum(rf_correct & ~phpmd_correct))
        c = int(np.sum(~rf_correct & phpmd_correct))

        contingency = np.array([[int(np.sum(rf_correct & phpmd_correct)), b],
                                [c, int(np.sum(~rf_correct & ~phpmd_correct))]])
        result = mcnemar(contingency, exact=True)

        p_wins = b / (b + c) if (b + c) > 0 else np.nan
        cohens_g = abs(p_wins - 0.5) if not np.isnan(p_wins) else np.nan

        print(f"\nMcNemar's Test (exact binomial, alpha = 0.05):")
        print(f"  Discordant pairs (b+c) : {b + c}")
        print(f"  RF wins  (b)           : {b}")
        print(f"  PHPMD wins (c)         : {c}")
        if (b + c) > 0:
            print(f"  Discordant ratio b:c   : {b}:{c} ({b / (b + c) * 100:.1f}% RF wins)")
        print(f"  Exact p-value          : {result.pvalue:.4e}")
        print(f"  Cohen's g              : {cohens_g:.4f}")
        print(f"  Decision: {'REJECT H0 - RF significantly differs from PHPMD' if result.pvalue < 0.05 else 'FAIL TO REJECT H0'}")

        phpmd_f1 = f1_score(y_test, phpmd_pred, average="macro", zero_division=0)
        phpmd_mcc = matthews_corrcoef(y_test, phpmd_pred)
        print(f"\nComparison on same held-out test set:")
        print(f"  {'Metric':<12} {'RF':>8}  {'PHPMD':>8}  {'Delta':>8}")
        print(f"  {'F1 (macro)':<12} {f1:>8.4f}  {phpmd_f1:>8.4f}  {f1 - phpmd_f1:>+8.4f}")
        print(f"  {'MCC':<12} {mcc:>8.4f}  {phpmd_mcc:>8.4f}  {mcc - phpmd_mcc:>+8.4f}")

        test_df["RF_pred"] = y_pred
        test_df["RF_prob"] = y_pred_prob
        test_df["RF_FP"] = ((test_df[TARGET] == 0) & (test_df["RF_pred"] == 1)).astype(int)
        test_df["RF_FN"] = ((test_df[TARGET] == 1) & (test_df["RF_pred"] == 0)).astype(int)
        fp_rows = test_df[test_df["RF_FP"] == 1]
        fn_rows = test_df[test_df["RF_FN"] == 1]
        print(f"\n  FP: {len(fp_rows)} (Non-God flagged as God)")
        print(f"  FN: {len(fn_rows)} (God Class missed)")
        if len(fp_rows) > 0:
            print("  Top FP projects:", fp_rows["Project"].value_counts().head(5).to_dict())

        pd.concat([fp_rows.assign(ErrorType="FP"), fn_rows.assign(ErrorType="FN")]).to_csv(
            output_dir / "fp_fn_error_analysis.csv", index=False
        )
        pd.DataFrame([{
            "b_rf_wins": b, "c_phpmd_wins": c,
            "discordant_total": b + c,
            "pvalue": result.pvalue, "significant_p05": result.pvalue < 0.05,
            "cohens_g": cohens_g,
            "phpmd_f1_macro": phpmd_f1, "rf_f1_macro": f1,
            "phpmd_mcc": phpmd_mcc, "rf_mcc": mcc,
        }]).to_csv(output_dir / "mcnemar_test.csv", index=False)
        print(f"  Saved: mcnemar_test.csv, fp_fn_error_analysis.csv")

    # ==========================================================================
    # STEP 11 - FEATURE IMPORTANCE: MDI + PERMUTATION CROSS-CHECK (s4.5.1)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 11 - Feature Importance: MDI + Permutation Cross-Check (s4.5.1)")
    print("=" * 74)

    scaler_step = best_pipeline.named_steps["scaler"]
    rf_model = best_pipeline.named_steps["rf"]

    importances_mdi = rf_model.feature_importances_
    std_mdi = np.std([t.feature_importances_ for t in rf_model.estimators_], axis=0)

    X_test_scaled = scaler_step.transform(X_test)
    perm_result = permutation_importance(
        rf_model, X_test_scaled, y_test,
        n_repeats=30, random_state=RANDOM_STATE,
        scoring="f1_macro", n_jobs=-1,
    )
    perm_means = perm_result.importances_mean
    perm_stds = perm_result.importances_std

    feat_imp_df = pd.DataFrame({
        "Feature": features,
        "MDI_Importance": importances_mdi,
        "MDI_Std": std_mdi,
        "Perm_Importance": perm_means,
        "Perm_Std": perm_stds,
    }).sort_values("MDI_Importance", ascending=False).reset_index(drop=True)
    feat_imp_df["Rank_MDI"] = feat_imp_df["MDI_Importance"].rank(ascending=False).astype(int)
    feat_imp_df["Rank_Perm"] = feat_imp_df["Perm_Importance"].rank(ascending=False).astype(int)

    print(f"\n  {'Feature':<16}  {'MDI':>8}  {'Perm':>8}  {'Rank_MDI':>9}  {'Rank_Perm':>10}")
    print("  " + "-" * 63)
    for _, row in feat_imp_df.iterrows():
        print(
            f"  {row['Feature']:<16}  {row['MDI_Importance']:>8.4f}  "
            f"{row['Perm_Importance']:>8.4f}  {row['Rank_MDI']:>9}  {row['Rank_Perm']:>10}"
        )

    feat_imp_df.to_csv(output_dir / "feature_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(features) * 0.45)))
    for ax, col, std_col, title in [
        (axes[0], "MDI_Importance", "MDI_Std", "MDI (Mean Decrease in Impurity)"),
        (axes[1], "Perm_Importance", "Perm_Std", "Permutation Importance (Held-Out Test, macro-F1)"),
    ]:
        df_s = feat_imp_df.sort_values(col, ascending=True)
        colors = ["#E8504C" if i >= len(df_s) - 3 else "#4C9BE8" for i in range(len(df_s))]
        ax.barh(df_s["Feature"], df_s[col], xerr=df_s[std_col], color=colors, capsize=4, edgecolor="white")
        ax.set_xlabel("Importance", fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("RF Feature Importance - God Class Detection (Top 3 in Red)", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()
    print(f"  Saved: feature_importance.csv, feature_importance.png")

    # ==========================================================================
    # STEP 12 - SHAP TreeExplainer (s3.4, s4.5)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 12 - SHAP TreeExplainer (s3.4, s4.5)")
    print("=" * 74)

    if not SHAP_AVAILABLE:
        print("  SHAP not available - skipping.")
    else:
        X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=features)
        print("  Computing SHAP TreeExplainer values...")
        explainer = shap.TreeExplainer(rf_model)

        try:
            shap_values = explainer.shap_values(X_test_scaled_df)
            shap_vals_2d = shap_values[1] if isinstance(shap_values, list) else shap_values
            if shap_vals_2d.ndim == 3:
                shap_vals_2d = shap_vals_2d[:, :, 1]
        except Exception as e:
            print(f"  ERROR computing SHAP values: {e}")
            shap_vals_2d = None

        if shap_vals_2d is not None:
            base_value = (
                float(explainer.expected_value)
                if np.isscalar(explainer.expected_value)
                else float(explainer.expected_value[1])
            )
            print(f"  Base rate (expected_value): {base_value:.4f}")

            mean_abs_shap = np.abs(shap_vals_2d).mean(axis=0)
            shap_global_df = pd.DataFrame({
                "Feature": features,
                "Mean_Abs_SHAP": mean_abs_shap,
            }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

            fig, ax = plt.subplots(figsize=(9, max(5, len(features) * 0.45)))
            colors = ["#E8504C" if i < 3 else "#4C9BE8" for i in range(len(shap_global_df))]
            ax.barh(shap_global_df["Feature"], shap_global_df["Mean_Abs_SHAP"], color=colors, edgecolor="white")
            ax.set_xlabel("Mean |SHAP value|", fontsize=11)
            ax.set_title("Global Feature Importance (SHAP)\nGod Class Detection - PHP", fontsize=12)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            fig.savefig(shap_dir / "shap_global_bar.png", dpi=150, bbox_inches="tight")
            plt.close()
            shap_global_df.to_csv(shap_dir / "shap_global_importance.csv", index=False)

            plt.figure(figsize=(10, 7))
            shap.summary_plot(shap_vals_2d, X_test_scaled_df, show=False, plot_type="dot")
            plt.title("SHAP Beeswarm - God Class Predictions (Held-Out Test)", fontsize=11)
            plt.tight_layout()
            plt.savefig(shap_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
            plt.close()

            # Dependence plots for top features
            top_feats = shap_global_df["Feature"].tolist()
            dep_pairs = [(top_feats[0], top_feats[1])]
            if len(top_feats) >= 4:
                dep_pairs.append((top_feats[2], top_feats[3]))
            for pf, ig in dep_pairs:
                fig, ax = plt.subplots(figsize=(9, 6))
                shap.dependence_plot(pf, shap_vals_2d, X_test_scaled_df, interaction_index=ig, ax=ax, show=False)
                ax.set_title(f"SHAP Dependence: {pf} (colored by {ig})", fontsize=11)
                plt.tight_layout()
                fig.savefig(shap_dir / f"shap_dependence_{pf.lower()}.png", dpi=150, bbox_inches="tight")
                plt.close()

            # SHAP Interaction values
            try:
                shap_interaction = explainer.shap_interaction_values(X_test_scaled_df)
                if isinstance(shap_interaction, list):
                    shap_interaction = shap_interaction[1]
                if shap_interaction.ndim == 4:
                    shap_interaction = shap_interaction[:, :, :, 1]

                mean_interaction = np.abs(shap_interaction).mean(axis=0)
                fig, ax = plt.subplots(figsize=(max(8, len(features)), max(6, int(len(features) * 0.8))))
                sns.heatmap(
                    pd.DataFrame(mean_interaction, index=features, columns=features),
                    annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, annot_kws={"size": 8},
                )
                ax.set_title("Mean |SHAP Interaction Values|", fontsize=12)
                plt.tight_layout()
                fig.savefig(shap_dir / "shap_interaction_matrix.png", dpi=150, bbox_inches="tight")
                plt.close()

                f1_name, f2_name = top_feats[0], top_feats[1]
                idx1, idx2 = features.index(f1_name), features.index(f2_name)
                pair_inter = shap_interaction[:, idx1, idx2]
                fig, ax = plt.subplots(figsize=(8, 6))
                sc = ax.scatter(
                    X_test_scaled_df[f1_name], X_test_scaled_df[f2_name],
                    c=pair_inter, cmap="RdBu_r", alpha=0.6, s=16,
                )
                plt.colorbar(sc, ax=ax, label=f"SHAP Interaction ({f1_name} x {f2_name})")
                ax.set_xlabel(f"{f1_name} (scaled)")
                ax.set_ylabel(f"{f2_name} (scaled)")
                ax.set_title(f"{f1_name} x {f2_name} SHAP Interaction", fontsize=11)
                plt.tight_layout()
                fig.savefig(shap_dir / "shap_interaction_top_pair.png", dpi=150, bbox_inches="tight")
                plt.close()
            except Exception as e:
                print(f"  WARNING: SHAP interaction values skipped ({e})")

            # Waterfall plots for predicted positives
            flagged_idx = np.where(y_pred == 1)[0]
            n_plots = min(len(flagged_idx), MAX_WATERFALL_PLOTS)
            for plot_i, test_i in enumerate(flagged_idx[:n_plots]):
                try:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    shap.waterfall_plot(
                        shap.Explanation(
                            values=shap_vals_2d[test_i],
                            base_values=base_value,
                            data=X_test_scaled_df.iloc[test_i].values,
                            feature_names=features,
                        ),
                        show=False,
                        max_display=min(9, len(features)),
                    )
                    true_label = "God Class" if y_test[test_i] == 1 else "Non-God Class"
                    plt.title(
                        f"SHAP Waterfall - Test instance #{test_i}\n"
                        f"True: {true_label} | Pred prob: {y_pred_prob[test_i]:.3f}",
                        fontsize=10,
                    )
                    plt.tight_layout()
                    plt.savefig(shap_dir / f"waterfall_{plot_i:04d}_inst{test_i}.png", dpi=120, bbox_inches="tight")
                    plt.close()
                except Exception:
                    pass
            print(f"  Saved SHAP plots and {n_plots} waterfall explanations to {shap_dir}/")

    # ==========================================================================
    # STEP 13 - SENSITIVITY ANALYSIS: LABEL SOURCE & FEATURE ABLATION (s3.2.2)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 13 - Sensitivity Analysis: Label Source & Feature-Set Ablation (s3.2.2)")
    print("=" * 74)

    sens_rows = []
    # 13a. Feature-set ablation across the exact same owner-disjoint train/test split
    best_rf_params = {k.replace("rf__", ""): v for k, v in grid_search.best_params_.items()}
    for fs_name, fs_cols in FEATURE_SETS.items():
        if not all(c in df.columns for c in fs_cols):
            continue
        sub_df = df.dropna(subset=fs_cols + [TARGET]).copy()
        tr_sub = sub_df[sub_df["Split"] == "train"]
        te_sub = sub_df[sub_df["Split"] == "test"]
        if len(tr_sub) == 0 or len(te_sub) == 0 or tr_sub[TARGET].nunique() < 2 or te_sub[TARGET].nunique() < 2:
            continue
        k_sub = max(1, min(5, int(tr_sub[TARGET].sum()) - 1))
        sub_pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=k_sub)),
            ("rf", RandomForestClassifier(**best_rf_params, random_state=RANDOM_STATE, n_jobs=1)),
        ])
        sub_pipe.fit(tr_sub[fs_cols].values, tr_sub[TARGET].values)
        sub_prob = sub_pipe.predict_proba(te_sub[fs_cols].values)[:, 1]
        sub_pred = (sub_prob >= best_thresh).astype(int)
        sens_rows.append({
            "Dimension": "FeatureSet",
            "Condition": fs_name,
            "N_train": len(tr_sub),
            "N_test": len(te_sub),
            "F1_macro": round(f1_score(te_sub[TARGET].values, sub_pred, average="macro", zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(te_sub[TARGET].values, sub_prob), 4),
            "MCC": round(matthews_corrcoef(te_sub[TARGET].values, sub_pred), 4),
        })

    # 13b. LabelSource strata check (when multiple label sources exist)
    if has_label_source:
        for source in df["LabelSource"].dropna().unique():
            mask_src = df["LabelSource"] == source
            if mask_src.sum() < 20:
                continue
            sub_df = df[mask_src | (df[TARGET] == 0)].copy()
            tr_sub = sub_df[sub_df["Split"] == "train"]
            te_sub = sub_df[sub_df["Split"] == "test"]
            if len(tr_sub) == 0 or len(te_sub) == 0 or tr_sub[TARGET].nunique() < 2 or te_sub[TARGET].nunique() < 2:
                continue
            k_sub = max(1, min(5, int(tr_sub[TARGET].sum()) - 1))
            sub_pipe = ImbPipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=k_sub)),
                ("rf", RandomForestClassifier(**best_rf_params, random_state=RANDOM_STATE, n_jobs=1)),
            ])
            sub_pipe.fit(tr_sub[features].values, tr_sub[TARGET].values)
            sub_prob = sub_pipe.predict_proba(te_sub[features].values)[:, 1]
            sub_pred = (sub_prob >= best_thresh).astype(int)
            sens_rows.append({
                "Dimension": "LabelSource",
                "Condition": str(source),
                "N_train": len(tr_sub),
                "N_test": len(te_sub),
                "F1_macro": round(f1_score(te_sub[TARGET].values, sub_pred, average="macro", zero_division=0), 4),
                "ROC_AUC": round(roc_auc_score(te_sub[TARGET].values, sub_prob), 4),
                "MCC": round(matthews_corrcoef(te_sub[TARGET].values, sub_pred), 4),
            })

    if sens_rows:
        sens_df = pd.DataFrame(sens_rows)
        print(sens_df.to_string(index=False))
        sens_df.to_csv(output_dir / "sensitivity_analysis.csv", index=False)
        print(f"  Saved: sensitivity_analysis.csv")

    # ==========================================================================
    # STEP 14 - PER-PROJECT GENERALIZATION ANALYSIS (s3.5, s4.7)
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 14 - Per-Project Generalization Analysis on Held-Out Test Repos (s4.7)")
    print("=" * 74)

    test_df_pp = df.iloc[idx_test].copy()
    test_df_pp["y_pred"] = y_pred
    test_df_pp["y_pred_prob"] = y_pred_prob

    per_proj = []
    for proj, group in test_df_pp.groupby("Project"):
        p = precision_score(group[TARGET], group["y_pred"], zero_division=0)
        r = recall_score(group[TARGET], group["y_pred"], zero_division=0)
        f = f1_score(group[TARGET], group["y_pred"], zero_division=0)
        m = matthews_corrcoef(group[TARGET], group["y_pred"]) if group[TARGET].nunique() > 1 else float("nan")
        per_proj.append({
            "Project": proj,
            "N_classes": len(group),
            "N_godclass": int(group[TARGET].sum()),
            "Prevalence": round(group[TARGET].mean(), 4),
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(f, 4),
            "MCC": round(m, 4) if not np.isnan(m) else np.nan,
        })

    per_proj_df = pd.DataFrame(per_proj).sort_values(["F1", "N_classes"], ascending=[False, False])
    print(f"\n{'Project':<32} {'N':>5} {'GC':>4} {'Prev':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'MCC':>7}")
    print("  " + "-" * 82)
    for _, row in per_proj_df.iterrows():
        mcc_str = f"{row['MCC']:>7.4f}" if pd.notna(row["MCC"]) else "    N/A"
        print(
            f"  {row['Project']:<30} {row['N_classes']:>5} {row['N_godclass']:>4} "
            f"{row['Prevalence']:>6.3f} {row['Precision']:>7.4f} {row['Recall']:>7.4f} "
            f"{row['F1']:>7.4f} {mcc_str}"
        )

    per_proj_df.to_csv(output_dir / "per_project_metrics.csv", index=False)

    plot_pp = per_proj_df[per_proj_df["N_godclass"] > 0]
    if len(plot_pp) > 0:
        fig, ax = plt.subplots(figsize=(12, max(5, len(plot_pp) * 0.38)))
        colors_pp = ["#E8504C" if fv < 0.70 else "#50C878" for fv in plot_pp["F1"]]
        ax.barh(plot_pp["Project"], plot_pp["F1"], color=colors_pp, edgecolor="white")
        ax.axvline(f1, color="#FF9500", linestyle="--", alpha=0.8, label=f"Overall Macro-F1 = {f1:.4f}")
        ax.set_xlabel("God-Class F1 Score")
        ax.set_title("Per-Project Generalization on Unseen Test Repositories")
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        fig.savefig(output_dir / "per_project_f1.png", dpi=150)
        plt.close()
    print(f"  Saved: per_project_metrics.csv, per_project_f1.png")

    # ==========================================================================
    # STEP 15 - MODEL PERSISTENCE + REPRODUCIBILITY MANIFEST
    # ==========================================================================
    print("\n" + "=" * 74)
    print("STEP 15 - Model Persistence + Reproducibility Manifest")
    print("=" * 74)

    model_path = output_dir / "godclass_rf_pipeline.joblib"
    cal_model_path = output_dir / "godclass_rf_calibrated.joblib"
    joblib.dump(best_pipeline, model_path)
    joblib.dump(calibrated_pipeline, cal_model_path)

    manifest = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "label_mode": args.label_mode,
        "feature_set": args.feature_set,
        "random_state": RANDOM_STATE,
        "n_bootstrap": N_BOOTSTRAP,
        "alpha_raw": ALPHA_RAW,
        "alpha_bonferroni": alpha_bonferroni,
        "leakage_controls": {
            "owner_disjoint_splits": True,
            "zero_project_overlap_verified": True,
            "group_aware_cv": outer_cv_name,
            "threshold_selected_on_val_only": True,
            "val_selected_threshold": best_thresh,
        },
        "dataset": {
            "total_classes": int(len(df)),
            "god_classes": int(df[TARGET].sum()),
            "projects_total": int(df["Project"].nunique()),
            "split_counts": {
                "train": {"classes": int(len(X_train)), "god_classes": int(y_train.sum()), "projects": len(train_projs)},
                "val": {"classes": int(len(X_val)), "god_classes": int(y_val.sum()), "projects": len(val_projs)},
                "test": {"classes": int(len(X_test)), "god_classes": int(y_test.sum()), "projects": len(test_projs)},
            },
            "features": features,
        },
        "best_hyperparameters": grid_search.best_params_,
        "test_metrics": {
            "threshold_used": best_thresh,
            "f1_macro": round(f1, 4),
            "f1_macro_default050": round(f1_def, 4),
            "f1_95ci": [round(ci_f1[1], 4), round(ci_f1[2], 4)],
            "f1_cluster_95ci": [round(cci_f1[1], 4), round(cci_f1[2], 4)],
            "roc_auc": round(roc_auc, 4),
            "auc_95ci": [round(ci_auc[1], 4), round(ci_auc[2], 4)],
            "auc_cluster_95ci": [round(cci_auc[1], 4), round(cci_auc[2], 4)],
            "pr_auc": round(pr_auc, 4),
            "mcc": round(mcc, 4),
            "cohens_kappa": round(kappa, 4),
            "ece_uncal": round(ece_uncal, 4),
            "ece_cal": round(ece_cal, 4),
            "confusion_matrix": {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)},
        },
        "runtime_seconds": round(time.time() - run_start, 1),
    }

    manifest_path = output_dir / "reproducibility_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"  Saved: {model_path.name}, {cal_model_path.name}, {manifest_path.name}")

    # ==========================================================================
    # STEP 16 - FINAL SUMMARY
    # ==========================================================================
    logging.info("Experiment completed successfully")
    runtime = time.time() - run_start
    print("\n" + "=" * 74)
    print("FINAL SUMMARY")
    print("=" * 74)
    print(f"""
Dataset (Owner-Disjoint v3.3.1 | Mode: {args.label_mode})
  Total classes    : {len(df):,} across {df['Project'].nunique()} projects
  God Classes      : {int(df[TARGET].sum()):,} ({df[TARGET].mean() * 100:.2f}%)
  Train / Val / Test : {len(X_train):,} / {len(X_val):,} / {len(X_test):,} classes
  Features ({args.feature_set}) : {', '.join(features)}

Discriminability on Train (Mann-Whitney U, s3.3)
  Significant (raw alpha={ALPHA_RAW})         : {discriminative_raw}
  Significant (Bonferroni alpha={alpha_bonferroni:.4f}): {discriminative_bonf}

Held-Out Test Set Performance (19 Unseen Repositories, s3.5)
  Val-Tuned Threshold : {best_thresh:.2f} (Default 0.50 F1_macro = {f1_def:.4f})
  F1 (macro)          : {f1:.4f}  Instance 95% CI [{ci_f1[1]:.4f}, {ci_f1[2]:.4f}] | Cluster 95% CI [{cci_f1[1]:.4f}, {cci_f1[2]:.4f}]
  ROC-AUC             : {roc_auc:.4f}  Instance 95% CI [{ci_auc[1]:.4f}, {ci_auc[2]:.4f}] | Cluster 95% CI [{cci_auc[1]:.4f}, {cci_auc[2]:.4f}]
  PR-AUC              : {pr_auc:.4f}  Instance 95% CI [{ci_pr[1]:.4f}, {ci_pr[2]:.4f}]
  MCC                 : {mcc:.4f}  Instance 95% CI [{ci_mcc[1]:.4f}, {ci_mcc[2]:.4f}]
  Cohen's Kappa       : {kappa:.4f}
  ECE (calibrated)    : {ece_cal:.4f}

Group-Aware Train CV ({n_outer_splits}-fold {outer_cv_name}, s3.5)
  F1   mean +/- std   : {np.nanmean(cv_results['test_f1']):.4f} +/- {np.nanstd(cv_results['test_f1']):.4f}
  AUC  mean +/- std   : {np.nanmean(cv_results['test_roc_auc']):.4f} +/- {np.nanstd(cv_results['test_roc_auc']):.4f}
  MCC  mean +/- std   : {np.nanmean(cv_results['test_mcc']):.4f} +/- {np.nanstd(cv_results['test_mcc']):.4f}

Output Directory : {output_dir}
Runtime          : {runtime:.1f} seconds
""")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        print("\nFATAL ERROR:")
        print(str(exc))
        with open("fatal_error_log.txt", "w", encoding="utf-8") as _f:
            traceback.print_exc(file=_f)
        raise
