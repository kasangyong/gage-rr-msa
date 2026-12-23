"""Data loaders with checksum verification.

NIST files (committed unmodified with data/raw/NOTICE.md; scripts/fetch_data.py re-downloads if missing):
    MPC61.DAT   resistivity probe gauge study, 300 rows
    MPC61A.DAT  probe bias table (difference from wafer mean), 25 rows
    MPC62.DAT   check standard 137 with probe 2362, 25 rows

PLOS file (committed, CC BY 4.0):
    cleary2022_pone0267641_S2.xlsx  Cleary et al. (2022) PLOS ONE 17(5): e0267641, S2 File
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    md5: str


NIST_BASE = "https://www.itl.nist.gov/div898/handbook/datasets/"
SOURCES: dict[str, Source] = {
    "mpc61": Source("MPC61.DAT", NIST_BASE + "MPC61.DAT", "ec6b89d063705ef7a77b84167f160645"),
    "mpc61a": Source("MPC61A.DAT", NIST_BASE + "MPC61A.DAT", "927aa6a92dfd23915f9599d86d4c4896"),
    "mpc62": Source("MPC62.DAT", NIST_BASE + "MPC62.DAT", "39b68ae9d884fcba87c654bab5552101"),
    "plos": Source(
        "cleary2022_pone0267641_S2.xlsx",
        "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0267641.s002",
        "39bc27ba59f0fb5abb626ad5feb746e1",
    ),
}


class ChecksumError(RuntimeError):
    pass


def md5sum(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def raw_path(key: str, raw_dir: Path = RAW) -> Path:
    src = SOURCES[key]
    path = raw_dir / src.filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/fetch_data.py")
    actual = md5sum(path)
    if actual != src.md5:
        raise ChecksumError(f"{path.name}: md5 {actual} != expected {src.md5}")
    return path


def _read_after_rule(path: Path, names: list[str]) -> pd.DataFrame:
    """Read whitespace-separated rows that follow the dashed rule line of a NIST .DAT file."""
    lines = path.read_text(encoding="ascii").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("---")) + 1
    rows = [line.split() for line in lines[start:] if line.strip()]
    return pd.DataFrame(rows, columns=names).apply(pd.to_numeric)


def load_nist_gauge(raw_dir: Path = RAW) -> pd.DataFrame:
    """MPC61.DAT: one row per run x wafer x probe x day; `avg` and `sd` summarize 6 repeats."""
    names = ["run", "wafer", "probe", "month", "day", "op", "temp", "avg", "sd"]
    df = _read_after_rule(raw_path("mpc61", raw_dir), names)
    for col in ["run", "wafer", "probe", "month", "day", "op"]:
        df[col] = df[col].astype(int)
    return df


def load_nist_bias(raw_dir: Path = RAW) -> pd.DataFrame:
    """MPC61A.DAT: difference from the wafer mean by probe, for run 1 (d1) and run 2 (d2)."""
    df = _read_after_rule(raw_path("mpc61a", raw_dir), ["wafer", "probe", "d1", "d2"])
    df[["wafer", "probe"]] = df[["wafer", "probe"]].astype(int)
    return df


def load_nist_check_standard(raw_dir: Path = RAW) -> pd.DataFrame:
    """MPC62.DAT: check standard 137 measured with probe 2362 on 25 occasions."""
    names = ["crystal", "check_id", "month", "day", "hour", "minute", "op", "humidity", "probe", "temp",
             "value", "sd", "df"]
    df = _read_after_rule(raw_path("mpc62", raw_dir), names)
    for col in ["crystal", "check_id", "month", "day", "hour", "minute", "op", "humidity", "probe", "df"]:
        df[col] = df[col].astype(int)
    return df


PLOS_MEASURES = {"thickness": "cm", "area": "cm2", "echo": "AU"}


_COMBINED_PREFIX = {"thickness": "thick", "area": "area", "echo": "echo"}


def read_plos_rater_sheet(rater: int, raw_dir: Path = RAW) -> pd.DataFrame:
    """One 'Rater N' sheet as published (used only to document the layout error in Rater 2, RF11-RF15)."""
    sheet = pd.read_excel(raw_path("plos", raw_dir), sheet_name=f"Rater {rater}", engine="openpyxl")
    return sheet.dropna(subset=["Image ID"]).set_index("Image ID")


def load_plos_ultrasound(raw_dir: Path = RAW) -> pd.DataFrame:
    """Cleary et al. (2022) S2 File, sheet 'All USR-combined', reshaped to long form.

    The combined sheet is used because in the 'Rater 2' sheet the rows USR-RF11..RF15 are laid out
    measure-major (thick1, thick2, thick3, area1, ...) instead of trial-major; the combined sheet has
    those values in the right columns and matches the per-rater sheets everywhere else
    (tests/test_io.py::test_plos_rater_sheets_vs_combined).

    Columns: muscle (VL, RF, FDI), image (e.g. VL1), rater (1-3), trial (1-3), measure, value.
    """
    sheet = pd.read_excel(raw_path("plos", raw_dir), sheet_name="All USR-combined", engine="openpyxl")
    sheet = sheet.dropna(subset=["Image ID"])
    lower = {c.lower(): c for c in sheet.columns}
    frames = []
    for rater in (1, 2, 3):
        for trial in (1, 2, 3):
            for measure in PLOS_MEASURES:
                col = lower[f"r{rater}{_COMBINED_PREFIX[measure]}{trial}"]
                frames.append(pd.DataFrame({
                    "image_id": sheet["Image ID"].astype(str),
                    "rater": rater,
                    "trial": trial,
                    "measure": measure,
                    "value": sheet[col].astype(float),
                }))
    long = pd.concat(frames, ignore_index=True)
    image = long["image_id"].str.removeprefix("USR-")
    long["muscle"] = image.str.extract(r"^([A-Z]+)", expand=False)
    long["image"] = image
    return long[["muscle", "image", "rater", "trial", "measure", "value"]]


def plos_study(df: pd.DataFrame, muscle: str, measure: str) -> pd.DataFrame:
    """One crossed study (parts = images, operators = raters) in the columns the Gage R&R functions expect."""
    s = df[(df["muscle"] == muscle) & (df["measure"] == measure)]
    return s.rename(columns={"image": "part", "rater": "operator"})[["part", "operator", "trial", "value"]]
