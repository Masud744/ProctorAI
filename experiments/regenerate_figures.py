from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import FIGURES_DIR, RESULTS_DIR, configure_publication_plots, seed_everything  # noqa: E402
import exp2_drowsiness as exp2  # noqa: E402


# Muted academic palette aligned with manuscript TikZ figures and Elsevier accessibility rules
SLATE_DARK = "#2B4C7E"
SLATE_MID = "#6E8EB8"
SLATE_TINT = "#EDF2F7"
SAGE_DARK = "#215E42"
SAGE_MID = "#488B68"
SAND_DARK = "#7A4B1E"
SAND_ACCENT = "#C27D38"
BURGUNDY = "#9E4747"
PLUM = "#6D4C7D"
INK = "#1E293B"
EDGE = "#1E293B"


def build_fig1_biwi() -> None:
    df = pd.read_parquet(RESULTS_DIR / "biwi_frame_predictions.parquet")
    subj_df = pd.read_csv(RESULTS_DIR / "biwi_per_subject.csv")
    subj_df["cal_py_mae"] = 0.5 * (subj_df["cal_pitch"] + subj_df["cal_yaw"])

    det = df[df["detected"]].copy()
    env = det[det["pose_valid"] & det["within_envelope"]].copy()

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))

    ax = axes[0]
    ax.axvspan(-50, 50, color=SLATE_TINT, alpha=0.85, zorder=0, label="Envelope (|yaw| \u2264 50\u00b0)")
    ax.scatter(det["gt_yaw"], det["legacy_yaw"], s=4, alpha=0.22, color=SAND_ACCENT, rasterized=True, label="Legacy solvePnP")
    ax.scatter(env["gt_yaw"], env["est_yaw"], s=4, alpha=0.28, color=SLATE_DARK, rasterized=True, label="Canonical 3D SQPNP")
    ax.plot([-68, 68], [-68, 68], "--", color=INK, linewidth=1.1, label="Identity ($y = x$)")
    ax.axvline(-50, color="#64748B", linestyle=":", linewidth=0.9)
    ax.axvline(50, color="#64748B", linestyle=":", linewidth=0.9)
    ax.set_xlim(-76, 76)
    ax.set_ylim(-76, 76)
    ax.set_xlabel("BIWI Ground-Truth Yaw (deg)")
    ax.set_ylabel("Estimated Yaw (deg)")
    ax.set_title("(a) Head-Yaw Tracking on BIWI (20 Subjects)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.0, loc="upper left", markerscale=2.5)
    ax.text(
        0.97, 0.05,
        "Envelope $r$ = 0.906\nMissed \u226530\u00b0: 34.2% \u2192 0.15%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
    )

    ax2 = axes[1]
    groups = ["Pitch MAE", "Yaw MAE", "2-Axis Mean"]
    est_specs = [
        ("Legacy PnP (12.2k)", ["leg_pitch", "leg_yaw", "leg_py_mae"], SAND_ACCENT),
        ("Canonical 3D (12.2k)", ["raw_pitch", "raw_yaw", "raw_py_mae"], SLATE_DARK),
        ("Canonical + Offset (9.3k)", ["cal_pitch", "cal_yaw", "cal_py_mae"], SAGE_DARK),
    ]
    x = np.arange(len(groups))
    w = 0.25
    for idx, (label, cols, color) in enumerate(est_specs):
        means = [subj_df[c].mean() for c in cols]
        stds = [subj_df[c].std() for c in cols]
        offs = (idx - 1) * w
        bars = ax2.bar(
            x + offs, means, yerr=stds, width=w, capsize=2.5,
            color=color, edgecolor=EDGE, linewidth=0.5, label=label,
            error_kw={"elinewidth": 0.85, "ecolor": EDGE},
        )
        for b, m, s in zip(bars, means, stds):
            ax2.text(b.get_x() + b.get_width() / 2.0, m + s + 0.8, f"{m:.1f}\u00b0", ha="center", va="bottom", fontsize=6.9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_ylim(0, 58)
    ax2.set_ylabel("Subject-Level MAE (deg)")
    ax2.set_title("(b) Matched 2-Axis Error (Mean \u00b1 SD)", loc="left", pad=8)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.9, ncol=2, loc="upper right")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "fig1_biwi_head_pose.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def build_fig2_drowsiness() -> None:
    seed_everything(42)
    df = pd.read_parquet(RESULTS_DIR / "drowsy_extracted_features.parquet")
    det = df[df["detected"]].copy()
    train_df = det[det["split"].isin(["train", "validation"])].copy()
    test_df = det[det["split"] == "test"].copy()
    test_dedup = test_df[~test_df["base_stem"].isin(set(train_df["base_stem"]))].copy()

    X_tr, y_tr = exp2.build_feature_matrix(train_df)
    X_te_clean, y_te_clean = exp2.build_feature_matrix(test_dedup)
    rule_score_clean = np.clip((0.25 - test_dedup["ear"].to_numpy()) / 0.15, 0.0, 1.0)

    models = ["LogisticRegression", "RandomForest", "HistGradientBoosting", "LightGBM", "XGBoost"]
    colors = [SLATE_DARK, SAND_ACCENT, SAGE_DARK, BURGUNDY, PLUM]
    styles = ["-", "-", "-", "-.", "-"]

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))

    for nm, col, ls in zip(models, colors, styles):
        clf = exp2.make_models(44)[nm]
        clf.fit(X_tr, y_tr)
        prob = clf.predict_proba(X_te_clean)[:, 1]
        fpr, tpr, _ = roc_curve(y_te_clean, prob)
        prec, rec, _ = precision_recall_curve(y_te_clean, prob)
        axes[0].plot(fpr, tpr, linestyle=ls, linewidth=1.35, color=col, label=f"{nm} ({roc_auc_score(y_te_clean, prob):.3f})")
        axes[1].plot(rec, prec, linestyle=ls, linewidth=1.35, color=col, label=f"{nm} ({average_precision_score(y_te_clean, prob):.3f})")

    fpr_r, tpr_r, _ = roc_curve(y_te_clean, rule_score_clean)
    prec_r, rec_r, _ = precision_recall_curve(y_te_clean, rule_score_clean)
    axes[0].plot(fpr_r, tpr_r, "--", color=INK, linewidth=1.15, label=f"Fixed EAR Rule ({roc_auc_score(y_te_clean, rule_score_clean):.3f})")
    axes[1].plot(rec_r, prec_r, "--", color=INK, linewidth=1.15, label=f"Fixed EAR Rule ({average_precision_score(y_te_clean, rule_score_clean):.3f})")

    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.03)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("(a) ROC on Stem-Clean Test ($n$ = 128)", loc="left", pad=8)
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.9, loc="lower right")

    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(0.56, 1.03)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision\u2013Recall on Stem-Clean Test", loc="left", pad=8)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.9, loc="lower left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "fig2_drowsiness_roc_pr.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def build_fig3_coco() -> None:
    df = pd.read_parquet(RESULTS_DIR / "coco_val_phone_eval.parquet")
    summary_df = pd.read_csv(RESULTS_DIR / "table3_coco_phone.csv")

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    for sz, col in [(320, SLATE_DARK), (640, SAGE_DARK)]:
        sub = summary_df[summary_df["Input Size"] == f"{sz}x{sz}"]
        x = np.arange(len(sub))
        ax.plot(x, sub["All Precision"].astype(float), marker="o", markersize=4.5, linewidth=1.4, label=f"Precision ({sz}px)", color=col)
        ax.plot(x, sub["Foreground (>=2%) Recall"].astype(float), marker="s", markersize=4.2, linestyle="--", linewidth=1.4, label=f"FG Recall ({sz}px)", color=col)

    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["0%", "0.5%", "1.0%", "2.0%"])
    ax.set_ylim(0.42, 0.96)
    ax.set_xlabel("Minimum Bounding-Box Area Threshold")
    ax.set_ylabel("Precision / Recall Score")
    ax.set_title("(a) COCO val2017 Precision\u2013Recall Trade-off", loc="left", pad=8)
    # Sits cleanly inside the vertical gap between 0.59 and 0.77 where no curve passes
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.0, ncol=2, loc="center")

    ax2 = axes[1]
    # Exclude cold-start init spike (first 3 frames) for steady-state CPU latency bounds >= 0
    v320 = df["ms_320"].to_numpy()[3:]
    v640 = df["ms_640"].to_numpy()[3:]
    means = [float(v320.mean()), float(v640.mean())]
    stds = [float(v320.std()), float(v640.std())]
    bars = ax2.bar(
        ["320\u00d7320\n(ProctorAI)", "640\u00d7640\n(Default)"],
        means,
        yerr=stds,
        capsize=4,
        color=[SLATE_DARK, SLATE_MID],
        width=0.48,
        edgecolor=EDGE,
        linewidth=0.55,
        error_kw={"elinewidth": 0.85, "ecolor": EDGE},
    )
    for b, m, s in zip(bars, means, stds):
        ax2.text(b.get_x() + b.get_width() / 2.0, m + s + 1.2, f"{m:.1f} \u00b1 {s:.1f} ms", ha="center", va="bottom", fontsize=7.6)
    ax2.set_ylim(0, 46)
    ax2.set_ylabel("Steady-State CPU Latency (ms/img)")
    ax2.set_title("(b) YOLOv8n Steady-State Speed (Ryzen 5 3500X)", loc="left", pad=8)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "fig3_coco_phone_ablation.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def build_fig4_daisee() -> None:
    abl_df = pd.read_csv(RESULTS_DIR / "table5_progressive_ablation.csv")
    lin_shap_df = pd.read_csv(RESULTS_DIR / "daisee_shap_importance_logreg.csv")

    pretty_names = {
        "ear_std": "EAR Variability (ear_std)",
        "gaze_dev_mean": "Iris Gaze Drift (gaze_dev_mean)",
        "blink_rate_per_min": "Blink Rate (blink_rate_per_min)",
        "max_away_sec": "Max Gaze-Away Dur. (max_away_sec)",
        "perclos": "PERCLOS (perclos)",
        "yaw_abs_mean": "Mean |Yaw| (yaw_abs_mean)",
        "off_axis_ratio": "Off-Axis Ratio (off_axis_ratio)",
        "pitch_abs_mean": "Mean |Pitch| (pitch_abs_mean)",
        "mar_var_short": "Short MAR Var. (mar_var_short)",
        "ear_rel_mean": "Relative EAR Mean (ear_rel_mean)",
    }

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.25), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    short_labels = ["S0\nLeg.", "S1\n3D", "S2a\nPr\u2212", "S2b\nLR\u2212", "S3\nCal.", "S4a\nLGB\u2212", "S4b\nLGB+", "S4c\nLR+", "S4d\nLRc", "S4e\nGrd"]
    cv_aucs = abl_df["CV AUROC"].astype(float).to_numpy()
    cv_aps = abl_df["CV AUPRC"].astype(float).to_numpy()
    x = np.arange(len(short_labels))
    w_bar = 0.37
    b1 = ax.bar(x - w_bar / 2, cv_aucs, width=w_bar, label="CV AUROC", color=SLATE_DARK, edgecolor=EDGE, linewidth=0.5)
    b2 = ax.bar(x + w_bar / 2, cv_aps, width=w_bar, label="CV PR-AUC", color=SAND_ACCENT, edgecolor=EDGE, linewidth=0.5)
    for rect, val in zip(b1, cv_aucs):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", rotation=90, fontsize=6.5)
    for rect, val in zip(b2, cv_aps):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", rotation=90, fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=5.8)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("5-Fold Subject-Disjoint Score")
    ax.set_title("(a) Progressive Ablation Across Stages", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", loc="upper center", ncol=2, fontsize=7.3)

    ax2 = axes[1]
    top_shap = lin_shap_df.head(10).iloc[::-1]
    labels = [pretty_names.get(f, f) for f in top_shap["feature"]]
    vals = top_shap["mean_abs_shap"].to_numpy()
    bars = ax2.barh(labels, vals, color=SAGE_DARK, edgecolor=EDGE, linewidth=0.5, height=0.66)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.008, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=7.0)
    ax2.set_xlim(0.0, 0.56)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.set_xlabel("Mean |SHAP| Contribution (Log-Odds)")
    ax2.set_title("(b) Top-10 Global SHAP Risk Drivers", loc="left", pad=8)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIGURES_DIR / "fig4_daisee_ablation_and_shap.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def build_fig5_perturbations() -> None:
    df = pd.read_csv(RESULTS_DIR / "table6_perturbation_robustness.csv")
    label_map = {
        "Clean (Baseline)": "Clean (Baseline)",
        "Low Light (alpha=0.50)": "Low Light (\u03b1 = 0.50)",
        "Low Light (alpha=0.25)": "Low Light (\u03b1 = 0.25)",
        "Low Light (alpha=0.12)": "Low Light (\u03b1 = 0.12)",
        "Gaussian Blur (sigma=1.5)": "Gaussian Blur (\u03c3 = 1.5)",
        "Gaussian Blur (sigma=3.0)": "Gaussian Blur (\u03c3 = 3.0)",
        "Resolution 0.50x (320x240)": "Resolution 0.50\u00d7 (320\u00d7240)",
        "Resolution 0.25x (160x120)": "Resolution 0.25\u00d7 (160\u00d7120)",
        "Eyeglass Glare (opacity=0.45)": "Eyeglass Glare (0.45)",
        "Eyeglass Glare (opacity=0.75)": "Eyeglass Glare (0.75)",
    }

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.55), gridspec_kw={"width_ratios": [1.26, 1.04]}, sharey=True)

    ax = axes[0]
    y_pos = np.arange(len(df))
    det_vals = [float(str(x).rstrip("%")) for x in df["Face Det (%)"]]
    env_vals = [float(str(x).rstrip("%")) for x in df["Env Valid (%)"]]
    mae_vals = df["Mean 3D MAE (deg)"].astype(float).to_numpy()
    clean_labels = [label_map.get(c, c) for c in df["Condition"]]

    b1 = ax.barh(y_pos - 0.19, det_vals, height=0.36, label="Face Detection (%)", color=SLATE_MID, edgecolor=EDGE, linewidth=0.45)
    b2 = ax.barh(y_pos + 0.19, env_vals, height=0.36, label="Valid Envelope Pose (%)", color=SLATE_DARK, edgecolor=EDGE, linewidth=0.45)

    for bar, v in zip(b1, det_vals):
        ax.text(v + 1.1, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=6.8)
    for bar, v in zip(b2, env_vals):
        ax.text(v + 1.1, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", fontsize=6.8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Coverage / Gate Retention (%)")
    ax.set_title("(a) Landmark & Safety-Gate Survival", loc="left", pad=25)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1",
        ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=7.1,
        columnspacing=0.9, handlelength=1.5,
    )

    ax2 = axes[1]
    clean_mae = float(mae_vals[0])
    b_mae = ax2.barh(y_pos, mae_vals, height=0.56, color=SAND_ACCENT, edgecolor=EDGE, linewidth=0.45, label="Mean 3D MAE")
    ax2.axvline(clean_mae, color=SAGE_DARK, linestyle="--", linewidth=1.15, label=f"Clean ({clean_mae:.2f}\u00b0)")
    for bar, v in zip(b_mae, mae_vals):
        ax2.text(v + 0.18, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f}\u00b0", va="center", ha="left", fontsize=6.9)

    ax2.set_xlim(0, 12.0)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Valid-Envelope 3D MAE (deg)")
    ax2.set_title("(b) Gated Pose Error Stability", loc="left", pad=25)
    ax2.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1",
        ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=7.1,
        columnspacing=0.9, handlelength=1.5,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGURES_DIR / "fig5_perturbation_robustness.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    build_fig1_biwi()
    build_fig2_drowsiness()
    build_fig3_coco()
    build_fig4_daisee()
    build_fig5_perturbations()
    print("Regenerated all 5 figures cleanly.")


if __name__ == "__main__":
    main()
