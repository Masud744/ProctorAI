from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import resource
import struct
import time
from typing import Any
import urllib.request
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

for _d in (DATA_DIR, CACHE_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def configure_publication_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "TeX Gyre Heros", "Liberation Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.65,
            "axes.labelcolor": "#1E293B",
            "text.color": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "legend.fontsize": 7.4,
            "figure.titlesize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.45,
            "grid.color": "#CBD5E1",
        }
    )


def _sanitize_latex_text(val: object) -> object:
    if not isinstance(val, str):
        return val
    # Split around existing inline $...$ math segments so $\pm$ stays untouched
    parts = val.split("$")
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        seg = seg.replace("\\", "\\textbackslash{}")
        seg = seg.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
        seg = seg.replace("<=", "$\\le$").replace(">=", "$\\ge$")
        seg = seg.replace("<", "$<$").replace(">", "$>$")
        parts[idx] = seg
    return "$".join(parts)


def export_latex_table(
    df: pd.DataFrame,
    filepath: Path,
    caption: str,
    label: str,
    index: bool = False,
    column_format: str | None = None,
) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    safe_df = df.copy()
    safe_df.columns = [_sanitize_latex_text(c) for c in safe_df.columns]
    for col in safe_df.columns:
        if safe_df[col].dtype == object or str(safe_df[col].dtype) == "str":
            safe_df[col] = safe_df[col].map(_sanitize_latex_text)
    if column_format is None:
        ncols = len(safe_df.columns) + (1 if index else 0)
        column_format = "l" + "c" * max(0, ncols - 1)
    latex = safe_df.to_latex(
        index=index,
        escape=False,
        column_format=column_format,
        caption=_sanitize_latex_text(caption),
        label=label,
        position="t!",
    )
    filepath.write_text(latex, encoding="utf-8")


def save_json(data: dict[str, Any], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def hf_download(repo_id: str, filename: str, local_dir: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    target_dir = local_dir or DATA_DIR / repo_id.replace("/", "__")
    target_dir.mkdir(parents=True, exist_ok=True)
    path_str = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(target_dir),
    )
    return Path(path_str)


@dataclass(frozen=True)
class RemoteZipEntry:
    name: str
    method: int
    comp_size: int
    uncomp_size: int
    local_header_offset: int


def _http_get_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Range fetch failed ({start}-{end}) on {url}: {last_err}")


class RemoteZipReader:
    """Streams individual entries from remote Zip32/Zip64 archives via HTTP Range."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.entries: dict[str, RemoteZipEntry] = {}
        self._load_central_directory()

    def _load_central_directory(self) -> None:
        head_req = urllib.request.Request(
            self.url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(head_req, timeout=20) as resp:
            total_size = int(resp.headers["Content-Length"])

        tail_start = max(0, total_size - 65536)
        tail = _http_get_range(self.url, tail_start, total_size - 1)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx == -1:
            raise ValueError(f"EOCD signature not found in {self.url}")

        cd_size, cd_offset = struct.unpack("<II", tail[eocd_idx + 12 : eocd_idx + 20])
        if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
            z64_idx = tail.rfind(b"PK\x06\x06")
            if z64_idx == -1:
                raise ValueError("Zip64 EOCD missing for large archive")
            cd_size, cd_offset = struct.unpack("<QQ", tail[z64_idx + 40 : z64_idx + 56])

        cd = _http_get_range(self.url, cd_offset, cd_offset + cd_size - 1)
        pos = 0
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
            comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack(
                "<IIHHH", cd[pos + 20 : pos + 34]
            )
            loc_off = struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
            name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
            extra = cd[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]

            if 0xFFFFFFFF in (comp_sz, uncomp_sz, loc_off):
                ep = 0
                while ep + 4 <= len(extra):
                    eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                    if eid == 0x0001:
                        vals = extra[ep + 4 : ep + 4 + esz]
                        vp = 0
                        if uncomp_sz == 0xFFFFFFFF:
                            uncomp_sz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                            vp += 8
                        if comp_sz == 0xFFFFFFFF:
                            comp_sz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                            vp += 8
                        if loc_off == 0xFFFFFFFF:
                            loc_off = struct.unpack("<Q", vals[vp : vp + 8])[0]
                    ep += 4 + esz

            self.entries[name] = RemoteZipEntry(
                name=name,
                method=method,
                comp_size=comp_sz,
                uncomp_size=uncomp_sz,
                local_header_offset=loc_off,
            )
            pos += 46 + fn_len + ex_len + cm_len

    def read_bytes(self, entry_name: str) -> bytes:
        entry = self.entries[entry_name]
        # Over-read local header to skip needing two HTTP round-trips
        end = entry.local_header_offset + 64 + entry.comp_size + 512
        buf = _http_get_range(self.url, entry.local_header_offset, end)
        if buf[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local header for {entry_name}")
        fn_len, ex_len = struct.unpack("<HH", buf[26:30])
        data_start = 30 + fn_len + ex_len
        comp_data = buf[data_start : data_start + entry.comp_size]
        if len(comp_data) < entry.comp_size:
            extra = _http_get_range(
                self.url,
                entry.local_header_offset + data_start + len(comp_data),
                entry.local_header_offset + data_start + entry.comp_size - 1,
            )
            comp_data += extra
        if entry.method == 0:
            return comp_data
        if entry.method == 8:
            return zlib.decompress(comp_data, -15)
        raise ValueError(f"Unsupported zip compression method {entry.method} for {entry_name}")
