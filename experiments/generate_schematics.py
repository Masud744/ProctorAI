"""Sync experimental JSON/CSV metrics into HTML schematics and export PDFs."""

import json
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
TIKZ_DIR = ROOT_DIR / "paper" / "figures" / "tikz"
MANUSCRIPT_DIR = ROOT_DIR / "paper" / "manuscript"


def _load_metrics() -> dict:
    exp1 = json.loads((RESULTS_DIR / "exp1_biwi_summary.json").read_text())
    exp3 = json.loads((RESULTS_DIR / "exp3_coco_summary.json").read_text())
    exp4 = json.loads((RESULTS_DIR / "exp4_daisee_summary.json").read_text())
    exp5 = json.loads((RESULTS_DIR / "exp5_profiling_summary.json").read_text())
    shap_df = pd.read_csv(RESULTS_DIR / "daisee_shap_importance_logreg.csv")
    prof_df = pd.read_csv(RESULTS_DIR / "table7_cpu_latency_profile.csv").set_index("Pipeline Component")
    coco_df = pd.read_csv(RESULTS_DIR / "table3_coco_phone.csv")
    daisee_df = pd.read_csv(RESULTS_DIR / "table4_daisee_models.csv").set_index("Model")
    return {
        "exp1": exp1,
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
        "shap": shap_df,
        "prof": prof_df,
        "coco": coco_df,
        "daisee": daisee_df,
    }


def _short_shap_name(name: str) -> str:
    aliases = {
        "ear_std": "ear_std",
        "gaze_dev_mean": "gaze_dev",
        "blink_rate_per_min": "blink_rate",
        "max_away_sec": "max_away",
        "perclos": "perclos",
    }
    return aliases.get(name, name[:10])


def _sync_fig1(m: dict) -> Path:
    path = TIKZ_DIR / "Fig_1_System_Architecture.html"
    html = path.read_text(encoding="utf-8")
    e5 = m["exp5"]
    pkt_b = int(e5["telemetry_payload_bytes"])
    conc_fps = float(e5["concurrent_dual_thread_fps"])
    poll_hz = float(e5["yolo_effective_poll_hz_with_60ms_sleep"])
    html = re.sub(r"HTTPS &bull; \d+ B", f"HTTPS &bull; {pkt_b} B", html)
    html = re.sub(r"Main CV Thread &bull; [\d.]+ FPS", f"Main CV Thread &bull; {conc_fps:.1f} FPS", html)
    html = re.sub(r"Async Thread &bull; [\d.]+ Hz", f"Async Thread &bull; {poll_hz:.1f} Hz", html)
    path.write_text(html, encoding="utf-8")
    return path


def _sync_fig2(m: dict) -> Path:
    path = TIKZ_DIR / "Fig_2_Pose_and_Calibration.html"
    html = path.read_text(encoding="utf-8")
    e1 = m["exp1"]
    leg_miss = 100.0 * float(e1["legacy_false_forward_at_gt_ge30deg"])
    env_miss = 100.0 * float(e1["canonical_false_forward_at_gt_ge30deg"])
    r_yaw = float(e1["pearson_r_yaw_env"])
    subjs = int(e1["subjects_evaluated"])

    html = re.sub(r"Reproj(?:\. Err)? &le; [^<&]+", "Reproj &le; 25.6 px ", html)
    html = html.replace('<div class="sub-lbl">Reproj &le; 25.6 px </div>', '<div class="sub-lbl">Reproj. Err &le; 25.6 px</div>')
    html = re.sub(r"[\d.]+% Missed \(&ge;30&deg;\)", f"{leg_miss:.1f}% Missed (&ge;30&deg;)", html)
    html = re.sub(r"r = [\d.]+ &bull; [\d.]+%", f"r = {r_yaw:.3f} &bull; {env_miss:.2f}%", html)
    html = re.sub(r"\d+ BIWI Subjects Validated", f"{subjs} BIWI Subjects Validated", html)
    html = html.replace("|yaw|&le;30&deg;", "|yaw|&le;18&deg;")
    path.write_text(html, encoding="utf-8")
    return path


def _sync_fig3(m: dict) -> Path:
    path = TIKZ_DIR / "Fig_3_Temporal_and_XAI.html"
    html = path.read_text(encoding="utf-8")
    e4 = m["exp4"]
    e5 = m["exp5"]
    ds = m["daisee"]

    model_kb = float(e5["logreg_model_size_kb"])
    prior_row = ds.loc["LogisticRegression (Calibrated Prior)"]
    test_auc = float(str(prior_row["Off. Test AUROC"]).split(" ")[0])
    cv_ap = float(str(prior_row["5-Fold CV AUPRC"]).split(" ")[0])

    fps_p = e4["fps_expanded_summary"]["perclos"]["15hz"]
    r_15 = float(fps_p["r"])
    mae_15 = float(fps_p["mae"])
    n_clips = int(e4["fps_expanded_n_clips"])
    n_subjs = int(e4["fps_expanded_n_subjects"])

    html = re.sub(r"[\d.]+ KB Runtime Model", f"{model_kb:.1f} KB Runtime Model", html)
    html = re.sub(r"AUC [\d.]+", f"AUC {test_auc:.3f}", html)
    html = re.sub(r"CV AUPRC: [\d.]+ &bull; [\d.]+ KB", f"CV AUPRC: {cv_ap:.3f} &bull; {model_kb:.1f} KB", html)
    html = re.sub(r"DAiSEE FPS Invariance \([^)]+\)", f"DAiSEE {n_clips} Clips / {n_subjs} Subj. (30v15)", html)
    html = re.sub(r"PERCLOS r = [\d.]+ &bull; MAE [\d.]+", f"PERCLOS r = {r_15:.4f} &bull; MAE {mae_15:.4f}", html)

    # Render Global Mean |SHAP| SVG panel directly from CSV values and exact proportional widths
    top5 = m["shap"].head(5).reset_index(drop=True)
    max_shap = float(top5["mean_abs_shap"].max())
    bar_colors = ["#c27d38", "#2b4c7e", "#2b4c7e", "#215e42", "#215e42"]
    max_bar_px = 102.0

    shap_lines = [
        '<div class="node" style="left:740px; top:59px;">',
        '  <svg width="224" height="144" viewBox="0 0 224 144">',
        '    <rect x="2" y="2" width="220" height="140" rx="9" fill="#ffffff" stroke="#1f2937" stroke-width="1.7"/>',
        '    <text x="112" y="23" text-anchor="middle" font-size="11.0" font-weight="700" fill="#111827">Global Mean |SHAP| (DAiSEE)</text>',
        '    <line x1="16" y1="31" x2="208" y2="31" stroke="#e5e7eb" stroke-width="1.1"/>',
    ]
    for idx, row in top5.iterrows():
        y_txt = 49 + idx * 20
        y_rect = 40 + idx * 20
        val = float(row["mean_abs_shap"])
        w_px = round(max_bar_px * (val / max(1e-9, max_shap)), 1)
        x_val = round(74.0 + w_px + 19.0, 1)
        lbl = _short_shap_name(str(row["feature"]))
        col = bar_colors[idx]
        shap_lines.extend([
            f'    <text x="68" y="{y_txt}" text-anchor="end" font-size="9.4" font-weight="700" fill="#111827">{lbl}</text>',
            f'    <rect x="74" y="{y_rect}" width="{w_px}" height="10" rx="2.5" fill="{col}"/>',
            f'    <text x="{x_val}" y="{y_txt}" text-anchor="middle" font-size="9.0" font-weight="700" fill="#111827">{val:.3f}</text>',
        ])
    shap_lines.extend(["  </svg>", "</div>"])
    shap_block = "\n".join(shap_lines)

    html = re.sub(
        r'<div class="node" style="left:740px; top:59px;">[\s\S]*?</div>(?=\s*\n\s*<!-- Bottom Card: Runtime Behavior ?Assessment)',
        shap_block,
        html,
    )
    path.write_text(html, encoding="utf-8")
    return path


def _sync_fig4(m: dict) -> Path:
    path = TIKZ_DIR / "Fig_4_Dual_Thread_Runtime_and_Privacy.html"
    html = path.read_text(encoding="utf-8")
    e3 = m["exp3"]
    e5 = m["exp5"]
    prof = m["prof"]
    coco = m["coco"]

    conc_fps = float(e5["concurrent_dual_thread_fps"])
    poll_hz = float(e5["yolo_effective_poll_hz_with_60ms_sleep"])
    pkt_b = int(e5["telemetry_payload_bytes"])
    kb_min = float(e5["telemetry_kb_per_min_at_5s"])
    sync1_ms = float(e5["sync_yolo_baselines"]["k_1"]["mean_ms"])
    sync1_fps = float(e5["sync_yolo_baselines"]["k_1"]["fps"])

    cv_ms = float(prof.loc["End-to-End Main CV Loop (No Inline YOLO)", "Mean (ms)"])
    conc_ms = float(prof.loc["Concurrent Main CV + Live Async YOLO", "Mean (ms)"])
    conc_p95 = float(prof.loc["Concurrent Main CV + Live Async YOLO", "P95 (ms)"])
    fd_ms = float(prof.loc["MediaPipe FaceDetection", "Mean (ms)"])
    fm_ms = float(prof.loc["MediaPipe FaceMesh (Refined)", "Mean (ms)"])
    yolo_ms = float(prof.loc["YOLOv8n @ 320px (Worker Infer.)", "Mean (ms)"])

    px_per_ms = 5.5
    cv_w = round(cv_ms * px_per_ms, 1)
    blk_ms = max(0.5, sync1_ms - cv_ms)
    blk_w = round(min(265.0, blk_ms * px_per_ms), 1)
    blk_txt_x = round(100.0 + cv_w + 1.0 + blk_w / 2.0, 1)
    sync_end_x = round(min(488.0, 100.0 + cv_w + 1.0 + blk_w + 34.0), 1)

    fd_w = round(fd_ms * px_per_ms, 1)
    fm_w = round(fm_ms * px_per_ms, 1)
    rest_w = max(8.0, round(conc_ms * px_per_ms - fd_w - fm_w, 1))
    geom_w = round(rest_w * 0.48, 1)
    shap_w = round(rest_w - geom_w, 1)
    fd_x = 100.0
    fm_x = round(fd_x + fd_w + 1.0, 1)
    g_x = round(fm_x + fm_w + 1.0, 1)
    s_x = round(g_x + geom_w + 1.0, 1)
    conc_lbl_x = round(s_x + shap_w + 74.0, 1)

    yolo_w = round(min(246.0, yolo_ms * px_per_ms), 1)
    yolo_lbl_x = round(100.0 + yolo_w / 2.0, 1)
    lock_x = round(100.0 + yolo_w + 8.0, 1)
    lock_cx = round(lock_x + 42.0, 1)

    html = re.sub(
        r"Concurrent CV Loop \([\d.]+ FPS\) &amp; Async YOLOv8n \([\d.]+ Hz Poll\)",
        f"Concurrent CV Loop ({conc_fps:.1f} FPS) &amp; Async YOLOv8n ({poll_hz:.1f} Hz Poll)",
        html,
    )
    html = re.sub(
        r"Local Media Hold &rarr; \d+ B Pseudonymous &rarr; DB Audit",
        f"Local Media Hold &rarr; {pkt_b} B Pseudonymous &rarr; DB Audit",
        html,
    )

    swim_block = "\n".join([
        '<div class="node" style="left:16px; top:58px;">',
        '  <svg width="544" height="170" viewBox="0 0 544 170">',
        '    <rect x="2" y="2" width="540" height="166" rx="9" fill="#ffffff" stroke="#1f2937" stroke-width="1.7"/>',
        '    <text x="16" y="22" font-size="10.8" font-weight="700" fill="#111827">CPU Thread Execution Swimlanes (Measured Mean Latency)</text>',
        '    <line x1="100" y1="34" x2="100" y2="146" stroke="#94a3b8" stroke-width="1.1"/>',
        '    <line x1="182.5" y1="34" x2="182.5" y2="146" stroke="#e2e8f0" stroke-width="1.0" stroke-dasharray="3 2"/>',
        '    <line x1="265" y1="34" x2="265" y2="146" stroke="#e2e8f0" stroke-width="1.0" stroke-dasharray="3 2"/>',
        '    <line x1="347.5" y1="34" x2="347.5" y2="146" stroke="#e2e8f0" stroke-width="1.0" stroke-dasharray="3 2"/>',
        '    <line x1="430" y1="34" x2="430" y2="146" stroke="#e2e8f0" stroke-width="1.0" stroke-dasharray="3 2"/>',
        '    <text x="100" y="159" text-anchor="middle" font-size="8.6" font-weight="700" fill="#4b5563">0 ms</text>',
        '    <text x="182.5" y="159" text-anchor="middle" font-size="8.6" font-weight="700" fill="#4b5563">15 ms</text>',
        '    <text x="265" y="159" text-anchor="middle" font-size="8.6" font-weight="700" fill="#4b5563">30 ms</text>',
        '    <text x="347.5" y="159" text-anchor="middle" font-size="8.6" font-weight="700" fill="#4b5563">45 ms</text>',
        '    <text x="430" y="159" text-anchor="middle" font-size="8.6" font-weight="700" fill="#4b5563">60 ms</text>',
        '    <text x="16" y="49" font-size="9.2" font-weight="700" fill="#374151">Blocking Sync</text>',
        f'    <text x="16" y="60" font-size="8.2" font-weight="700" fill="#4b5563">({sync1_fps:.1f} FPS)</text>',
        f'    <rect x="100" y="40" width="{cv_w}" height="20" rx="2.5" fill="#e2e8f0"/>',
        f'    <text x="{round(100 + cv_w/2, 1)}" y="53" text-anchor="middle" font-size="7.8" font-weight="700" fill="#111827">CV ({cv_ms:.1f} ms)</text>',
        f'    <rect x="{round(100 + cv_w + 1, 1)}" y="40" width="{blk_w}" height="20" rx="2.5" fill="#dfba8f" stroke="#9a5b1e" stroke-width="1.0"/>',
        f'    <text x="{blk_txt_x}" y="53" text-anchor="middle" font-size="8.0" font-weight="700" fill="#111827">Blocked YOLO Inline (+{blk_ms:.1f} ms)</text>',
        f'    <text x="{sync_end_x}" y="53" text-anchor="middle" font-size="8.8" font-weight="700" fill="#111827">{sync1_ms:.1f} ms</text>',
        '    <text x="16" y="86" font-size="9.4" font-weight="700" fill="#111827">Main CV Loop</text>',
        f'    <text x="16" y="97" font-size="8.4" font-weight="700" fill="#4b5563">({conc_fps:.1f} FPS)</text>',
        f'    <rect x="{fd_x}" y="76" width="{fd_w}" height="21" rx="2.5" fill="#4a77a8"/>',
        f'    <text x="{round(fd_x + fd_w/2, 1)}" y="89.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="#ffffff">{fd_ms:.1f}</text>',
        f'    <rect x="{fm_x}" y="76" width="{fm_w}" height="21" rx="2.5" fill="#2b4c7e"/>',
        f'    <text x="{round(fm_x + fm_w/2, 1)}" y="89.5" text-anchor="middle" font-size="7.3" font-weight="700" fill="#ffffff">Mesh {fm_ms:.1f}</text>',
        f'    <rect x="{g_x}" y="76" width="{geom_w}" height="21" rx="2.0" fill="#215e42"/>',
        f'    <rect x="{s_x}" y="76" width="{shap_w}" height="21" rx="2.0" fill="#64748b"/>',
        f'    <text x="{conc_lbl_x}" y="89.5" text-anchor="middle" font-size="9.0" font-weight="700" fill="#111827">{conc_ms:.2f} ms (P95: {conc_p95:.1f} ms)</text>',
        '    <text x="16" y="122" font-size="9.4" font-weight="700" fill="#111827">Async Worker</text>',
        f'    <text x="16" y="133" font-size="8.4" font-weight="700" fill="#4b5563">({poll_hz:.1f} Hz Poll)</text>',
        f'    <rect x="100" y="113" width="{yolo_w}" height="21" rx="2.5" fill="#c27d38"/>',
        f'    <text x="{yolo_lbl_x}" y="126.5" text-anchor="middle" font-size="8.0" font-weight="700" fill="#ffffff">YOLOv8n ({yolo_ms:.1f} ms)</text>',
        f'    <rect x="{lock_x}" y="113" width="96" height="21" rx="3" fill="#ffffff" stroke="#374151" stroke-width="1.2" stroke-dasharray="3 2"/>',
        f'    <text x="{round(lock_x + 48.0, 1)}" y="126.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="#111827">+60 ms sleep (trunc.)</text>',
        f'    <path d="M {round(lock_x + 48.0, 1)} 113 V 104 H {round(g_x + geom_w/2, 1)} V 98" fill="none" stroke="#374151" stroke-width="1.4" stroke-dasharray="2.5 2"/>',
        '    <text x="488" y="126.5" text-anchor="middle" font-size="8.8" font-weight="700" fill="#111827">Zero Stall</text>',
        '  </svg>',
        '</div>',
    ])
    html = re.sub(
        r"(<!-- ================= LEFT TOP:[^\n]*-->\s*\n)[\s\S]*?(?=\s*\n\s*<!-- ================= LEFT BOTTOM)",
        lambda m_rx: m_rx.group(1) + swim_block,
        html,
    )

    # Data-driven COCO bars (exact proportional lengths to CPU latency)
    ms640 = float(e3["mean_ms_640"])
    ms320 = float(e3["mean_ms_320"])
    speedup = float(e3["speedup_320_vs_640"])
    n_coco = int(e3["total_images"])
    row_320 = coco[(coco["Input Size"] == "320x320") & (coco["Area Filter"].str.contains("Prod"))].iloc[0]
    prec320 = float(row_320["All Precision"])
    ec = e3["exact_counts"]
    neg_n = int(e3["negative_images"])
    fpr320_raw = 100.0 * int(ec["320_No filter"]["fp"]) / neg_n
    fpr320_prod = 100.0 * int(ec["320_>= 2.0% (Prod)"]["fp"]) / neg_n
    fpr640_raw = 100.0 * int(ec["640_No filter"]["fp"]) / neg_n
    w640 = 162.0
    w320 = round(w640 * (ms320 / max(1e-6, ms640)), 1)

    html = re.sub(r"FPR: [\d.]+&rarr;[\d.]+%", f"FPR: {fpr320_raw:.2f}&rarr;{fpr320_prod:.2f}%", html)
    html = re.sub(r"COCO Phone Validation \([\d,]+ Images\)", f"COCO Phone Validation ({n_coco:,} Images)", html)
    html = re.sub(r"[\d.]+&times; Fast", f"{speedup:.2f}&times; Fast", html)
    html = re.sub(r"640px Raw \([\d.]+ ms\)", f"640px Raw ({ms640:.1f} ms)", html)
    html = re.sub(r"320px Prod \([\d.]+ ms\)", f"320px Prod ({ms320:.1f} ms)", html)
    html = re.sub(r'<rect x="276" y="50" width="[\d.]+" height="11"', f'<rect x="276" y="50" width="{w640}" height="11"', html)
    html = re.sub(r'<rect x="276" y="87" width="[\d.]+" height="11"', f'<rect x="276" y="87" width="{w320}" height="11"', html)
    html = re.sub(r"FPR [\d.]+%", f"FPR {fpr640_raw:.2f}%", html)
    html = re.sub(r"[\d.]+ Prec &bull; [\d.]+% Neg FPR", f"{prec320:.3f} Prec &bull; {fpr320_prod:.2f}% Neg FPR", html)

    # Telemetry packet + SLA proportional bars
    html = re.sub(r"\d+ B / 5s HTTPS Telemetry", f"{pkt_b} B / 5s HTTPS Telemetry", html)
    html = re.sub(r"[\d.]+ KB/min", f"{kb_min:.2f} KB/min", html)
    cl_mean = float(e5["backend_35_clients_student_query_mean_ms"])
    cl_p95 = float(e5["backend_35_clients_student_query_p95_ms"])
    full_ms = float(e5["backend_3500_rows_full_pagination_ms"])
    w_full = 150.0
    w_cl = round(w_full * (cl_mean / max(1e-6, full_ms)), 1)
    html = re.sub(r'<rect x="110" y="27" width="[\d.]+" height="8"', f'<rect x="110" y="27" width="{w_cl}" height="8"', html)
    html = re.sub(r"35-Client Mean[\s\S]*?Full Sync", f"""35-Client Mean</text>
    <rect x="110" y="27" width="{w_cl}" height="8" rx="2" fill="#2b4c7e"/>
    <text x="{round(110 + w_cl + 7, 1)}" y="34" font-size="8.6" font-weight="700" fill="#111827">{cl_mean:.1f} ms (P95: {cl_p95:.1f} ms)</text>

    <text x="14" y="51" font-size="8.6" font-weight="700" fill="#111827">3,500-Row Fetch</text>
    <rect x="110" y="44" width="{w_full}" height="8" rx="2" fill="#c27d38"/>
    <text x="267" y="51" font-size="8.6" font-weight="700" fill="#111827">{full_ms:.1f} ms Full Sync""", html)

    path.write_text(html, encoding="utf-8")
    return path


def export_pdf(html_path: Path, pdf_path: Path) -> None:
    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        str(html_path.resolve()),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    metrics = _load_metrics()
    targets = [
        (_sync_fig1(metrics), MANUSCRIPT_DIR / "Figure_1.pdf"),
        (_sync_fig2(metrics), MANUSCRIPT_DIR / "Figure_2.pdf"),
        (_sync_fig3(metrics), MANUSCRIPT_DIR / "Figure_3.pdf"),
        (_sync_fig4(metrics), MANUSCRIPT_DIR / "Figure_4.pdf"),
    ]
    for html_p, pdf_p in targets:
        export_pdf(html_p, pdf_p)
        print(f"Exported {pdf_p.name} <- {html_p.name}")


if __name__ == "__main__":
    sys.exit(main())
