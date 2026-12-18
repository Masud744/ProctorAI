import argparse
import concurrent.futures
import math
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import lightgbm as lgb
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    configure_publication_plots,
    export_latex_table,
    hf_download,
    save_json,
    seed_everything,
)
from computer_vision.core.geometry import extract_landmark_metrics  # noqa: E402

REPO_ID = "n7i5x9/driver-drowsiness-dataset"
SHARD_FILES = {
    "train": [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ],
    "validation": ["data/validation-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
}
FEAT_COLS = ["ear", "mar", "yaw_abs", "pitch_abs", "roll_abs", "gaze_abs", "reproj_error_px"]


def _extract_chunk(args: tuple[str, list[tuple[int, bytes, str, int]]]) -> list[dict]:
    split_name, items = args
    cv2.setNumThreads(1)
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.4,
    )
    rows: list[dict] = []
    try:
        for row_idx, raw_bytes, path_str, label in items:
            arr = np.frombuffer(raw_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            base_stem = str(path_str).split(".rf.")[0]
            if img is None:
                continue
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            res = face_mesh.process(rgb)
            ms = (time.perf_counter() - t0) * 1000.0
            if not res.multi_face_landmarks:
                rows.append(
                    {
                        "split": split_name,
                        "row_idx": row_idx,
                        "base_stem": base_stem,
                        "label": int(label),
                        "detected": False,
                        "ear": math.nan,
                        "mar": math.nan,
                        "yaw": math.nan,
                        "pitch": math.nan,
                        "roll": math.nan,
                        "gaze_offset": math.nan,
                        "pose_valid": False,
                        "within_envelope": False,
                        "reproj_error_px": math.nan,
                        "latency_ms": ms,
                    }
                )
                continue
            lm = res.multi_face_landmarks[0].landmark
            ear, mar, pose, gaze = extract_landmark_metrics(lm, w, h)
            rows.append(
                {
                    "split": split_name,
                    "row_idx": row_idx,
                    "base_stem": base_stem,
                    "label": int(label),
                    "detected": True,
                    "ear": ear,
                    "mar": mar,
                    "yaw": pose.yaw,
                    "pitch": pose.pitch,
                    "roll": pose.roll,
                    "gaze_offset": gaze,
                    "pose_valid": pose.valid,
                    "within_envelope": pose.within_envelope,
                    "reproj_error_px": pose.reproj_error_px,
                    "latency_ms": ms,
                }
            )
    finally:
        face_mesh.close()
    return rows


def extract_all_features(workers: int, keep_raw: bool = False) -> pd.DataFrame:
    cache_pq = RESULTS_DIR / "drowsy_extracted_features.parquet"
    if cache_pq.exists():
        print(f"Loading cached features from {cache_pq}")
        return pd.read_parquet(cache_pq)

    all_rows: list[dict] = []
    repo_dir = DATA_DIR / REPO_ID.replace("/", "__")

    for split_name, files in SHARD_FILES.items():
        for rel_file in files:
            pq_path = hf_download(REPO_ID, rel_file, local_dir=repo_dir)
            raw_df = pd.read_parquet(pq_path)
            items = [
                (i, r["image"]["bytes"], r["image"].get("path", f"{split_name}_{i}"), int(r["label"]))
                for i, r in raw_df.iterrows()
            ]
            chunks = np.array_split(np.arange(len(items)), max(1, workers * 2))
            tasks = [(split_name, [items[int(k)] for k in c]) for c in chunks if len(c) > 0]
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for out_rows in ex.map(_extract_chunk, tasks):
                    all_rows.extend(out_rows)
            print(f"Extracted {split_name}/{pq_path.name}: total rows={len(all_rows)}")

    df = pd.DataFrame(all_rows)
    df.to_parquet(cache_pq, index=False)
    if not keep_raw:
        shutil.rmtree(repo_dir, ignore_errors=True)
    return df


def _eval_preds(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> dict:
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
    }


def _mcnemar_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return float(stats.chi2.sf(stat, df=1))


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sub = df.copy()
    sub["yaw_abs"] = sub["yaw"].abs().fillna(0.0)
    sub["pitch_abs"] = sub["pitch"].abs().fillna(0.0)
    sub["roll_abs"] = sub["roll"].abs().fillna(0.0)
    sub["gaze_abs"] = sub["gaze_offset"].abs().fillna(0.0)
    for c in ["ear", "mar", "reproj_error_px"]:
        sub[c] = sub[c].fillna(0.0)
    # In this dataset: label 0 = drowsy (positive event), 1 = not_drowsy
    y = (sub["label"].values == 0).astype(int)
    X = sub[FEAT_COLS].to_numpy(dtype=np.float64)
    return X, y


def make_models(seed: int) -> dict[str, object]:
    return {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=4, random_state=seed, n_jobs=2
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.06, random_state=seed
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=2, verbose=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=2,
            eval_metric="logloss",
        ),
    }


def evaluate_experiments(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    det = df[df["detected"]].copy()
    train_df = det[det["split"].isin(["train", "validation"])].copy()
    test_df = det[det["split"] == "test"].copy()

    # Stem overlap audit to prevent Roboflow augmentation train/test leakage
    train_stems = set(train_df["base_stem"])
    test_dedup = test_df[~test_df["base_stem"].isin(train_stems)].copy()

    # Deduplicated 5-fold GroupKFold across unique stems
    unique_det = det.drop_duplicates(subset=["base_stem", "label"]).copy()

    seeds = [42, 43, 44]
    X_tr, y_tr = build_feature_matrix(train_df)
    X_te_off, y_te_off = build_feature_matrix(test_df)
    X_te_clean, y_te_clean = build_feature_matrix(test_dedup)

    # Rule baselines
    rule_ear_clean = ((test_dedup["ear"] < 0.20)).to_numpy(dtype=int)
    rule_ear_mar_clean = ((test_dedup["ear"] < 0.20) | (test_dedup["mar"] > 0.50)).to_numpy(dtype=int)
    rule_score_clean = np.clip((0.25 - test_dedup["ear"].to_numpy()) / 0.15, 0.0, 1.0)

    summary_rows = [
        {
            "Model": "Fixed Rule (EAR < 0.20)",
            "Official Test F1": f"{f1_score(y_te_off, (test_df['ear'] < 0.20).astype(int)):.3f}",
            "Stem-Clean Test Acc": f"{accuracy_score(y_te_clean, rule_ear_clean):.3f}",
            "Stem-Clean Test F1": f"{f1_score(y_te_clean, rule_ear_clean):.3f}",
            "Stem-Clean AUROC": f"{roc_auc_score(y_te_clean, rule_score_clean):.3f}",
            "5-Fold Stem-Group AUROC": "N/A",
        },
        {
            "Model": "Fixed Rule (EAR < 0.20 OR MAR > 0.50)",
            "Official Test F1": f"{f1_score(y_te_off, ((test_df['ear'] < 0.20) | (test_df['mar'] > 0.50)).astype(int)):.3f}",
            "Stem-Clean Test Acc": f"{accuracy_score(y_te_clean, rule_ear_mar_clean):.3f}",
            "Stem-Clean Test F1": f"{f1_score(y_te_clean, rule_ear_mar_clean):.3f}",
            "Stem-Clean AUROC": f"{roc_auc_score(y_te_clean, np.maximum(rule_score_clean, np.clip((test_dedup['mar'].to_numpy()-0.35)/0.3, 0, 1))):.3f}",
            "5-Fold Stem-Group AUROC": "N/A",
        },
    ]

    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    best_probs_clean: dict[str, np.ndarray] = {}

    X_u, y_u = build_feature_matrix(unique_det)
    groups_u = unique_det["base_stem"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    for model_name in ["LogisticRegression", "RandomForest", "HistGradientBoosting", "LightGBM", "XGBoost"]:
        off_f1s, cl_accs, cl_f1s, cl_rocs, cv_rocs = [], [], [], [], []
        last_clean_prob = None
        for seed in seeds:
            clf = make_models(seed)[model_name]
            clf.fit(X_tr, y_tr)
            prob_off = clf.predict_proba(X_te_off)[:, 1]
            prob_cl = clf.predict_proba(X_te_clean)[:, 1]
            last_clean_prob = prob_cl
            m_off = _eval_preds(y_te_off, prob_off)
            m_cl = _eval_preds(y_te_clean, prob_cl)
            off_f1s.append(m_off["f1"])
            cl_accs.append(m_cl["acc"])
            cl_f1s.append(m_cl["f1"])
            cl_rocs.append(m_cl["auroc"])

            if seed == seeds[0]:
                oof = np.zeros(len(y_u), dtype=np.float64)
                for tr_i, va_i in gkf.split(X_u, y_u, groups_u):
                    m_cv = make_models(seed)[model_name]
                    m_cv.fit(X_u[tr_i], y_u[tr_i])
                    oof[va_i] = m_cv.predict_proba(X_u[va_i])[:, 1]
                cv_rocs.append(roc_auc_score(y_u, oof))

        best_probs_clean[model_name] = last_clean_prob
        fpr, tpr, _ = roc_curve(y_te_clean, last_clean_prob)
        roc_curves[model_name] = (fpr, tpr, float(np.mean(cl_rocs)))
        prec, rec, _ = precision_recall_curve(y_te_clean, last_clean_prob)
        pr_curves[model_name] = (rec, prec, float(average_precision_score(y_te_clean, last_clean_prob)))

        summary_rows.append(
            {
                "Model": model_name,
                "Official Test F1": f"{np.mean(off_f1s):.3f} $\\pm$ {np.std(off_f1s):.3f}",
                "Stem-Clean Test Acc": f"{np.mean(cl_accs):.3f} $\\pm$ {np.std(cl_accs):.3f}",
                "Stem-Clean Test F1": f"{np.mean(cl_f1s):.3f} $\\pm$ {np.std(cl_f1s):.3f}",
                "Stem-Clean AUROC": f"{np.mean(cl_rocs):.3f} $\\pm$ {np.std(cl_rocs):.3f}",
                "5-Fold Stem-Group AUROC": f"{cv_rocs[0]:.3f}",
            }
        )

    best_prob = best_probs_clean["LightGBM"]
    mcnemar_p = _mcnemar_p(y_te_clean, rule_ear_mar_clean, (best_prob >= 0.5).astype(int))

    # Image-level 1,000-resample bootstrap 95% CI on stem-clean test AUROC/AUPRC + awake rule FPR
    awake_all = det[det["label"] == 1]
    awake_clean = test_dedup[test_dedup["label"] == 1]
    awake_ear_fpr = float((awake_all["ear"] < 0.20).mean())
    awake_ear_mar_fpr = float(((awake_all["ear"] < 0.20) | (awake_all["mar"] > 0.50)).mean())
    awake_clean_ear_fpr = float((awake_clean["ear"] < 0.20).mean())

    rng_b = np.random.default_rng(42)
    boot_ci: dict[str, dict[str, list[float]]] = {}
    for model_name, prob_vec in best_probs_clean.items():
        aucs, aps = [], []
        n_c = len(y_te_clean)
        for _ in range(1000):
            idx = rng_b.integers(0, n_c, size=n_c)
            yb = y_te_clean[idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs.append(float(roc_auc_score(yb, prob_vec[idx])))
            aps.append(float(average_precision_score(yb, prob_vec[idx])))
        boot_ci[model_name] = {
            "auroc_ci95": [float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))],
            "auprc_ci95": [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))],
        }
        for row in summary_rows:
            if row["Model"] == model_name:
                ci_a = boot_ci[model_name]["auroc_ci95"]
                mean_a = float(row["Stem-Clean AUROC"].split(" ")[0])
                row["Stem-Clean AUROC (95% CI)"] = f"{mean_a:.3f} [{ci_a[0]:.3f}, {ci_a[1]:.3f}]"

    for row in summary_rows:
        if "Stem-Clean AUROC (95% CI)" not in row:
            row["Stem-Clean AUROC (95% CI)"] = row["Stem-Clean AUROC"]

    # Plot ROC + PR curves
    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for nm, (fpr, tpr, auc_v) in roc_curves.items():
        axes[0].plot(fpr, tpr, linewidth=1.4, label=f"{nm} ({auc_v:.3f})")
    fpr_r, tpr_r, _ = roc_curve(y_te_clean, rule_score_clean)
    axes[0].plot(fpr_r, tpr_r, "--", color="black", linewidth=1.1, label=f"EAR Rule ({roc_auc_score(y_te_clean, rule_score_clean):.3f})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("(a) ROC on Stem-Clean Drowsiness Test")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")

    for nm, (rec, prec, ap_v) in pr_curves.items():
        axes[1].plot(rec, prec, linewidth=1.4, label=f"{nm} (AP={ap_v:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision-Recall on Stem-Clean Test")
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_drowsiness_roc_pr.pdf", bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    meta = {
        "total_images": int(len(df)),
        "detected_images": int(len(det)),
        "detection_rate": float(len(det) / len(df)),
        "official_test_n": int(len(test_df)),
        "stem_clean_test_n": int(len(test_dedup)),
        "train_test_stem_overlap_removed": int(len(test_df) - len(test_dedup)),
        "unique_group_cv_n": int(len(unique_det)),
        "awake_detected_n": int(len(awake_all)),
        "fixed_ear_awake_fpr_all": awake_ear_fpr,
        "fixed_ear_or_mar_awake_fpr_all": awake_ear_mar_fpr,
        "fixed_ear_awake_fpr_clean": awake_clean_ear_fpr,
        "stem_clean_bootstrap_ci95": boot_ci,
        "mcnemar_rule_vs_lgbm_p": mcnemar_p,
        "mean_facemesh_ms": float(det["latency_ms"].mean()),
    }
    return summary_df, unique_det, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    seed_everything(42)
    df = extract_all_features(workers=args.workers, keep_raw=args.keep_raw)
    summary_df, _, meta = evaluate_experiments(df)
    summary_df.to_csv(RESULTS_DIR / "table2_drowsiness_eval.csv", index=False)
    save_json(meta, RESULTS_DIR / "exp2_drowsiness_summary.json")
    export_latex_table(
        summary_df,
        RESULTS_DIR / "table2_drowsiness_eval.tex",
        caption="Drowsiness classification across geometric baselines and trained classifiers on official and stem-deduplicated splits (Mean $\\pm$ SD across 3 seeds).",
        label="tab:drowsiness_eval",
    )
    print("\n=== EXP-02 DROWSINESS SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()

