import argparse
import math
from pathlib import Path
import shutil
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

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

REPO_ID = "detection-datasets/coco"
VAL_SHARDS = [
    "data/val-00000-of-00002-c4f2e391ee4aba11.parquet",
    "data/val-00001-of-00002-7af5414a3b178949.parquet",
]
PERSON_CAT = 0
CELL_PHONE_CAT = 67


def _detect_bbox_xyxy(df: pd.DataFrame) -> bool:
    xywh_ok, xyxy_ok, checked = 0, 0, 0
    for _, rec in df.head(50).iterrows():
        objs = rec["objects"]
        for box, area in zip(objs["bbox"], objs["area"]):
            x0, y0, v2, v3 = map(float, box)
            a_wh = max(0.0, v2 * v3)
            a_xy = max(0.0, (v2 - x0) * (v3 - y0))
            if v2 > x0 and v3 > y0 and a_xy >= 0.85 * float(area) and a_xy < 3.0 * max(1.0, float(area)):
                xyxy_ok += 1
            if a_wh >= 0.85 * float(area) and a_wh < 3.0 * max(1.0, float(area)):
                xywh_ok += 1
            checked += 1
            if checked >= 80:
                break
        if checked >= 80:
            break
    is_xyxy = xyxy_ok > xywh_ok
    print(f"Detected COCO bbox format: {'xyxy' if is_xyxy else 'xywh'} (xyxy_ok={xyxy_ok}, xywh_ok={xywh_ok})")
    return is_xyxy


def _gt_phone_area_ratios(objects: dict, img_w: int, img_h: int, is_xyxy: bool) -> tuple[bool, float, int]:
    cats = list(objects["category"])
    bboxes = list(objects["bbox"])
    frame_area = float(max(1, img_w * img_h))
    max_phone_ratio = 0.0
    has_phone = False
    n_persons = 0

    for cat, box in zip(cats, bboxes):
        if int(cat) == PERSON_CAT:
            n_persons += 1
        elif int(cat) == CELL_PHONE_CAT:
            has_phone = True
            x0, y0, v2, v3 = map(float, box)
            bw, bh = ((v2 - x0), (v3 - y0)) if is_xyxy else (v2, v3)
            ratio = max(0.0, bw * bh) / frame_area
            if ratio > max_phone_ratio:
                max_phone_ratio = ratio
    return has_phone, max_phone_ratio, n_persons


def run_coco_eval(imgsz_list: tuple[int, ...] = (320, 640), keep_raw: bool = False) -> pd.DataFrame:
    cache_pq = RESULTS_DIR / "coco_val_phone_eval.parquet"
    if cache_pq.exists():
        print(f"Loading cached COCO eval from {cache_pq}")
        return pd.read_parquet(cache_pq)

    yolo_path = ROOT_DIR / "yolov8n.pt"
    model = YOLO(str(yolo_path))
    repo_dir = DATA_DIR / REPO_ID.replace("/", "__")

    rows: list[dict] = []
    for shard in VAL_SHARDS:
        pq_path = hf_download(REPO_ID, shard, local_dir=repo_dir)
        df = pd.read_parquet(pq_path)
        is_xyxy = _detect_bbox_xyxy(df)
        print(f"Running YOLOv8n on {pq_path.name} ({len(df)} images)...")
        for idx, rec in df.iterrows():
            raw_bytes = rec["image"]["bytes"]
            img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            frame_area = float(max(1, w * h))
            has_gt_phone, gt_max_ratio, n_gt_persons = _gt_phone_area_ratios(rec["objects"], w, h, is_xyxy)

            entry = {
                "image_id": int(rec["image_id"]),
                "width": w,
                "height": h,
                "gt_has_phone": has_gt_phone,
                "gt_max_phone_area_ratio": gt_max_ratio,
                "gt_n_persons": n_gt_persons,
            }

            for sz in imgsz_list:
                t0 = time.perf_counter()
                preds = model(img, verbose=False, conf=0.25, imgsz=sz)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                best_conf = 0.0
                best_area = 0.0
                best_conf_ge40_area = 0.0
                n_pred_persons = 0
                for r in preds:
                    for b in r.boxes:
                        cname = model.names[int(b.cls[0])]
                        conf = float(b.conf[0])
                        x1, y1, x2, y2 = map(float, b.xyxy[0])
                        area_r = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
                        if cname == "person" and conf >= 0.40:
                            n_pred_persons += 1
                        elif cname == "cell phone":
                            if conf > best_conf:
                                best_conf = conf
                                best_area = area_r
                            if conf >= 0.40 and area_r > best_conf_ge40_area:
                                best_conf_ge40_area = area_r

                entry[f"ms_{sz}"] = dt_ms
                entry[f"phone_conf_{sz}"] = best_conf
                entry[f"phone_area_at_best_{sz}"] = best_area
                entry[f"phone_max_area_ge40_{sz}"] = best_conf_ge40_area
                entry[f"persons_ge40_{sz}"] = n_pred_persons
            rows.append(entry)

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_pq, index=False)
    if not keep_raw:
        shutil.rmtree(repo_dir, ignore_errors=True)
    return out_df


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize_coco(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y_all = df["gt_has_phone"].to_numpy()
    # Prominent foreground phones (>=2% of frame) vs negative (no phone) to match webcam hand-held scale
    fg_mask = (~df["gt_has_phone"]) | (df["gt_max_phone_area_ratio"] >= 0.02)
    fg_df = df[fg_mask]
    y_fg = fg_df["gt_has_phone"].to_numpy()

    configs = []
    exact_counts: dict[str, dict] = {}
    for sz in (320, 640):
        for min_area_pct, label_area in [(0.0, "No filter"), (0.5, ">= 0.5%"), (1.0, ">= 1.0%"), (2.0, ">= 2.0% (Prod)")]:
            min_a = min_area_pct / 100.0
            pred_all = (df[f"phone_max_area_ge40_{sz}"] > 0.0) & (df[f"phone_max_area_ge40_{sz}"] >= min_a)
            tp = int(np.sum(pred_all & y_all))
            fp = int(np.sum(pred_all & ~y_all))
            fn = int(np.sum(~pred_all & y_all))
            tn = int(np.sum(~pred_all & ~y_all))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fpr = fp / max(1, fp + tn)
            prec_ci = _wilson_ci(tp, tp + fp)

            pred_fg = (fg_df[f"phone_max_area_ge40_{sz}"] > 0.0) & (fg_df[f"phone_max_area_ge40_{sz}"] >= min_a)
            tp_fg = int(np.sum(pred_fg & y_fg))
            fn_fg = int(np.sum(~pred_fg & y_fg))
            rec_fg = tp_fg / max(1, tp_fg + fn_fg)
            rec_fg_ci = _wilson_ci(tp_fg, tp_fg + fn_fg)

            exact_counts[f"{sz}_{label_area}"] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "tp_fg": tp_fg, "fn_fg": fn_fg,
                "prec_wilson_ci95": [round(prec_ci[0], 4), round(prec_ci[1], 4)],
                "rec_fg_wilson_ci95": [round(rec_fg_ci[0], 4), round(rec_fg_ci[1], 4)],
            }

            configs.append(
                {
                    "Input Size": f"{sz}x{sz}",
                    "Area Filter": label_area,
                    "All Precision": f"{prec:.3f}",
                    "Prec. 95% CI": f"[{prec_ci[0]:.3f}, {prec_ci[1]:.3f}]",
                    "All Recall": f"{rec:.3f}",
                    "All F1": f"{f1:.3f}",
                    "Foreground (>=2%) Recall": f"{rec_fg:.3f}",
                    "Neg FP (Rate %)": f"{fp} ({100.0 * fpr:.2f}%)",
                    "CPU Latency (ms)": f"{df[f'ms_{sz}'].mean():.1f}",
                }
            )

    summary_df = pd.DataFrame(configs)

    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for sz, col in [(320, "#0072b2"), (640, "#009e73")]:
        sub = summary_df[summary_df["Input Size"] == f"{sz}x{sz}"]
        x = np.arange(len(sub))
        axes[0].plot(x, sub["All Precision"].astype(float), marker="o", label=f"Prec ({sz}px)", color=col)
        axes[0].plot(x, sub["Foreground (>=2%) Recall"].astype(float), marker="s", linestyle="--", label=f"FG Recall ({sz}px)", color=col)
    axes[0].set_xticks(np.arange(4))
    axes[0].set_xticklabels(["0%", "0.5%", "1.0%", "2.0%"])
    axes[0].set_xlabel("Minimum Bounding-Box Area Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) Precision vs Foreground Recall Trade-off")
    axes[0].legend(frameon=False, fontsize=7)

    lat320 = df["ms_320"].to_numpy()
    lat640 = df["ms_640"].to_numpy()
    axes[1].bar(["320x320\n(ProctorAI)", "640x640\n(Default)"], [lat320.mean(), lat640.mean()],
                yerr=[lat320.std(), lat640.std()], capsize=4, color=["#0072b2", "#56b4e9"], width=0.5, edgecolor="black")
    axes[1].set_ylabel("CPU Inference Latency (ms/img)")
    axes[1].set_title("(b) YOLOv8n CPU Latency (Ryzen 5 3500X)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_coco_phone_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    meta = {
        "total_images": int(len(df)),
        "negative_images": int((~y_all).sum()),
        "gt_phone_images": int(y_all.sum()),
        "gt_foreground_phone_images_ge2pct": int(y_fg.sum()),
        "mean_ms_320": float(lat320.mean()),
        "mean_ms_640": float(lat640.mean()),
        "speedup_320_vs_640": float(lat640.mean() / max(1e-6, lat320.mean())),
        "exact_counts": exact_counts,
    }
    return summary_df, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    seed_everything(42)
    df = run_coco_eval(keep_raw=args.keep_raw)
    summary_df, meta = summarize_coco(df)
    summary_df.to_csv(RESULTS_DIR / "table3_coco_phone.csv", index=False)
    save_json(meta, RESULTS_DIR / "exp3_coco_summary.json")
    export_latex_table(
        summary_df,
        RESULTS_DIR / "table3_coco_phone.tex",
        caption="Cell-phone detection ablation on COCO val2017 across input sizes and bounding-box area thresholds.",
        label="tab:coco_phone",
    )
    print("\n=== EXP-03 COCO PHONE SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()
