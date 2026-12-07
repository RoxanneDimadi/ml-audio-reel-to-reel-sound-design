"""P8 report: assemble ``outputs/REPORT.md`` from every stage's own report.

Order: flags, a hypothesis summary, then data (inspect, data quality, preprocessing), detectors
(validation), RQ1 (test), RQ2 (random chains, Optuna, ablation, fool test), RQ3 (listening), and
the Muller et al. (CHI 2019) table that places each step on their scale. A stage that has not run
yet is listed as missing instead of failing the report, so the report can be built at any point.

Flags (ANALYSIS_PLAN section 8): the search detector's false-positive rate on unprocessed
MUSDB18 above ``eval.musdb_fpr_flag_above``, P(tape) near zero on every clean excerpt, and any
embedder that was skipped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from tapefool.config import Config
from tapefool.provenance import write_run_info

NEAR_ZERO = 0.01

SECTIONS: list[tuple[str, list[str]]] = [
    ("Data", ["data_report.md", "data_quality.md", "preprocess_aalto.md", "prepare_musdb.md"]),
    ("Detectors (validation)", ["models/val_report.md"]),
    ("RQ1: can a model tell tape from digital? (test split)", ["rq1/rq1_report.md"]),
    (
        "RQ2: can effects make a clean song register as tape?",
        ["rq2/random_chains.md", "rq2/optuna_search.md", "rq2/ablation.md", "rq2/fool_test.md"],
    ),
    ("RQ3: does it sound the same to the human ear?", ["rq3/rq3_report.md"]),
]

MULLER = [
    (
        "Discovery",
        "Aalto tape dataset (Akai 4000D + CHOWTape) and MUSDB18-HQ",
        "`download`, `inspect`",
    ),
    ("Capture", "Zenodo archives, sizes checked; file headers profiled", "`download`, `inspect`"),
    (
        "Curation",
        "Duplicates, missing files, sample rates and clipping checked; silent windows dropped; "
        "input/target aligned by one lag per pair",
        "`data-quality`, `preprocess-aalto`, `prepare-musdb`",
    ),
    (
        "Design",
        "Label = went through the Akai machine; splits = Train + Val folders for training, the "
        "Test folder's music halved in time for validation and test; groups = 60 s blocks; "
        "threshold by Youden's J on validation",
        "`configs/default.yaml`, `docs/ANALYSIS_PLAN.md`",
    ),
    (
        "Creation",
        "Embeddings, detectors, effect chains, listening clips",
        "`embed`, `train-detectors`, `optuna-search`, `listening-kit`",
    ),
]


def read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def demote(md: str) -> str:
    """Push every heading two levels down so stage reports nest under the report's sections."""
    return re.sub(r"^(#{1,4}) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", md, flags=re.M)


def flags(cfg: Config) -> list[str]:
    out = cfg.path("outputs")
    found = []
    limit = float(cfg.get_path("eval.musdb_fpr_flag_above"))
    sel = read_json(out / "models/selection.json")
    if sel:
        from tapefool.search.scoring import rq2_detectors

        sel = {**sel, "primary": rq2_detectors(cfg)[0]}
    val = out / "models/val_metrics.csv"
    if sel and val.exists():
        t = pd.read_csv(val).set_index("model")
        if sel["primary"] in t.index and "musdb_train_fpr" in t.columns:
            fpr = t.loc[sel["primary"], "musdb_train_fpr"]
            if pd.notna(fpr) and fpr > limit:
                found.append(
                    f"The search detector (`{sel['primary']}`) calls {fpr:.0%} of unprocessed "
                    f"MUSDB18 train excerpts tape (above {limit:.0%}), so clean songs already "
                    "look like tape to it; RQ2 fool rates must be read against that."
                )
    ft = out / "rq2/fool_test.csv"
    if sel and ft.exists():
        t = pd.read_csv(ft)
        r = t[(t["detector"] == sel["primary"]) & (t["condition"] == "unprocessed")]
        if len(r):
            r = r.iloc[0]
            if r["fpr"] > limit:
                found.append(
                    f"On the MUSDB18 test songs, the search detector calls {r['fpr']:.0%} of "
                    "unprocessed excerpts tape."
                )
            per = out / "rq2/fool_test_per_excerpt.csv"
            if per.exists():
                p = pd.read_csv(per)
                p = p[(p["detector"] == sel["primary"]) & (p["condition"] == "unprocessed")]
                if len(p) and (p.groupby("song")["p_tape"].max() < NEAR_ZERO).all():
                    found.append(
                        f"P(tape) is below {NEAR_ZERO} for every unprocessed test song, so the "
                        "detector may separate the datasets rather than tape from digital."
                    )
    idx = read_json(cfg.path("embeddings") / "index.json")
    for name, why in (idx or {}).get("skipped", {}).items():
        found.append(f"Embedder `{name}` was skipped: {why}")
    return found


def verdict(d: dict[str, Any] | None) -> str:
    if not d:
        return "not run"
    if "supported" in d:
        return "supported" if d["supported"] else "not supported"
    return "; ".join(f"{k}: {verdict(v)}" for k, v in d.items() if isinstance(v, dict)) or "n/a"


def hypotheses(cfg: Config) -> list[str]:
    out = cfg.path("outputs")
    rq1 = read_json(out / "rq1/hypotheses.json") or {}
    h2a = read_json(out / "rq2/h2a.json")
    ft = read_json(out / "rq2/fool_test.json") or {}
    rq3 = read_json(out / "rq3/rq3.json") or {}
    rows = [
        (
            "H1a",
            "The primary detector reaches balanced accuracy >= 0.90 on the test split",
            rq1.get("H1a"),
        ),
        ("H1b", "Learned embeddings beat the mel baseline (ROC AUC, DeLong)", rq1.get("H1b")),
        ("H1c", "False-positive rate on unprocessed MUSDB18 test songs < 0.10", rq1.get("H1c")),
        ("H1d", "CHOWTape is caught less often than real Akai tape", rq1.get("H1d")),
        ("H2a", "Roll-off and saturation matter most; reverb matters little", h2a),
        ("H2b", "The Optuna chain raises the fool rate above 0.70", ft.get("H2b")),
        ("H2c", "The chain also fools the second detector, but less", ft.get("H2c")),
    ]
    lines = ["| Hypothesis | Claim | Result |", "|---|---|---|"]
    lines += [f"| {h} | {claim} | {verdict(d)} |" for h, claim, d in rows]
    sheets = rq3.get("sheets") or []
    for h, claim in (
        ("H3a", "By ear, I call Optuna-chain clips tape less often than the detector"),
        ("H3b", "My ear-detector gap is smaller for the CHOWTape plugin"),
        ("H3c", "By ear, I tell real tape, tape-like effects and digital apart (above 1/3)"),
    ):
        res = [s[h]["supported"] for s in sheets if h in s]
        if not res:
            text = "not run"
        elif len(res) == 1:
            text = "supported" if res[0] else "not supported"
        else:
            text = f"supported on {sum(res)} of {len(res)} answer sheets"
        lines.append(f"| {h} | {claim} | {text} |")
    return lines


def run(cfg: Config) -> None:
    out = cfg.path("outputs")
    lines = ["# Tape fool: report", ""]
    fl = flags(cfg)
    lines += ["## Flags", ""]
    lines += [f"- **FLAG:** {f}" for f in fl] if fl else ["None."]
    lines += ["", "## Hypotheses", "", *hypotheses(cfg), ""]
    missing = []
    for title, files in SECTIONS:
        lines += [f"## {title}", ""]
        for f in files:
            path = out / f
            if path.exists():
                lines += [demote(path.read_text(encoding="utf-8").strip()), ""]
            else:
                missing.append(f)
                lines += [f"*`{f}` not produced yet.*", ""]
    lines += [
        "## Where each step sits (Muller et al., CHI 2019)",
        "",
        "| Stage of the scale | What this project did | Where |",
        "|---|---|---|",
        *[f"| {a} | {b} | {c} |" for a, b, c in MULLER],
        "",
        "Every labeling and processing choice is in `configs/default.yaml`; the reasons are in "
        "`docs/ANALYSIS_PLAN.md` and the data and model cards.",
        "",
    ]
    md = "\n".join(lines)
    (out / "REPORT.md").write_text(md, encoding="utf-8")
    write_run_info(out / "report_run", cfg, "report", {"missing": missing, "flags": len(fl)})
    print(f"Wrote {out / 'REPORT.md'} ({len(fl)} flag(s); {len(missing)} section(s) missing)")


__all__ = ["flags", "hypotheses", "run"]
