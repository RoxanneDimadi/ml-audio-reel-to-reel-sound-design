"""P7 listening-analyze: "Does it sound the same to the human ear?" (RQ3).

Reads every response sheet (``clip,answer`` CSVs saved by ``listening_test.html``) in
``listening.responses_dir`` and joins it to ``outputs/rq3/key.csv``. Each sheet is analyzed on
its own:

- per condition: tape rate with a Wilson CI over clips, an exact binomial test against 0.5, the
  detector's tape rate on the same clips, and an exact McNemar test of sheet vs. detector calls;
- on the Akai conditions (real tape vs. its digital input): ``tpr``, ``fpr``, balanced accuracy;
- Cohen's kappa between the sheet and the detector over all clips.

Family F3 (Holm, within each sheet): the binomial and McNemar tests. H3a: the tape rate on
``optuna_chain`` is below the detector's, with Holm McNemar p < ``eval.alpha``. H3b: the gap
(detector rate minus sheet rate) is smaller for ``chowtape_plugin`` than for ``optuna_chain``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from tapefool.config import Config
from tapefool.detect.stats import holm, mcnemar, wilson_ci
from tapefool.provenance import write_run_info

log = logging.getLogger(__name__)

ANSWERS = {"tape": True, "digital": False}


def read_sheet(path: Path, key: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).rename(columns=str.strip)
    if not {"clip", "answer"} <= set(df.columns):
        raise ValueError(f"{path.name}: needs columns clip,answer")
    df["answer"] = df["answer"].str.strip().str.lower()
    bad = df[~df["answer"].isin(ANSWERS)]
    if len(bad):
        raise ValueError(
            f"{path.name}: answers must be tape or digital, got {sorted(set(bad['answer']))}"
        )
    unknown = set(df["clip"]) - set(key["clip"])
    if unknown:
        raise ValueError(f"{path.name}: {len(unknown)} clip names are not in key.csv (old kit?)")
    if df["clip"].duplicated().any():
        raise ValueError(f"{path.name}: a clip is answered twice")
    out = key.merge(df, on="clip", how="inner")
    out["sheet_tape"] = out["answer"].map(ANSWERS)
    out["sheet"] = path.stem
    return out


def analyze_sheet(df: pd.DataFrame, cfg: Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ci = float(cfg.get_path("eval.ci"))
    alpha = float(cfg.get_path("eval.alpha"))
    rows, tests = [], []
    for cond, g in df.groupby("condition", sort=False):
        s = g["sheet_tape"].to_numpy(bool)
        d = g["detector_tape"].to_numpy(bool)
        k = int(s.sum())
        lo, hi = wilson_ci(k, len(s), ci)
        binom_p = float(stats.binomtest(k, len(s), 0.5).pvalue)
        mc = mcnemar(s, d, exact_below=10**9)
        rows.append(
            {
                "sheet": g["sheet"].iloc[0],
                "condition": cond,
                "n": len(s),
                "tape_rate": k / len(s),
                "tape_rate_ci_low": lo,
                "tape_rate_ci_high": hi,
                "binomial_p": binom_p,
                "detector_tape_rate": float(d.mean()),
                "gap": float(d.mean() - k / len(s)),
                "mcnemar_p": mc["p_value"],
            }
        )
        tests += [(cond, "binomial_p", binom_p), (cond, "mcnemar_p", mc["p_value"])]
    adj = holm([t[2] for t in tests])
    by = {(c, name): a for (c, name, _), a in zip(tests, adj, strict=True)}
    for r in rows:
        r["binomial_p_holm"] = by[(r["condition"], "binomial_p")]
        r["mcnemar_p_holm"] = by[(r["condition"], "mcnemar_p")]

    table = {r["condition"]: r for r in rows}
    summary: dict[str, Any] = {"sheet": df["sheet"].iloc[0], "n_clips": len(df)}
    s_all, d_all = df["sheet_tape"].to_numpy(bool), df["detector_tape"].to_numpy(bool)
    agree = float((s_all == d_all).mean())
    kappa = float(cohen_kappa_score(s_all, d_all)) if len(set(s_all) | set(d_all)) > 1 else np.nan
    summary["agreement_with_detector"] = agree
    summary["kappa_with_detector"] = kappa
    if {"akai_target", "akai_input"} <= set(table):
        tpr = table["akai_target"]["tape_rate"]
        fpr = table["akai_input"]["tape_rate"]
        summary["akai"] = {"tpr": tpr, "fpr": fpr, "balanced_accuracy": (tpr + 1 - fpr) / 2}
    if "optuna_chain" in table:
        oc = table["optuna_chain"]
        summary["H3a"] = {
            "tape_rate": oc["tape_rate"],
            "detector_tape_rate": oc["detector_tape_rate"],
            "mcnemar_p_holm": oc["mcnemar_p_holm"],
            "supported": bool(
                oc["tape_rate"] < oc["detector_tape_rate"] and oc["mcnemar_p_holm"] < alpha
            ),
        }
        if "chowtape_plugin" in table:
            cp = table["chowtape_plugin"]
            summary["H3b"] = {
                "gap_chowtape_plugin": cp["gap"],
                "gap_optuna_chain": oc["gap"],
                "supported": bool(cp["gap"] < oc["gap"]),
            }
    return rows, summary


def run(cfg: Config) -> None:
    out = cfg.path("outputs") / "rq3"
    key = pd.read_csv(out / "key.csv")
    responses = Path(str(cfg.get_path("listening.responses_dir")))
    sheets = sorted(responses.glob("*.csv")) if responses.exists() else []
    if not sheets:
        msg = (
            "# RQ3: does it sound the same to the human ear?\n\n"
            f"No response sheets in `{responses}` yet. Open `listening_test.html` in the "
            "listening kit, answer every clip, save the CSV into that folder, then run "
            "`tapefool listening-analyze` again.\n"
        )
        (out / "rq3_report.md").write_text(msg, encoding="utf-8")
        (out / "rq3.json").write_text(json.dumps({"sheets": []}), encoding="utf-8")
        print(msg)
        return

    all_rows, summaries = [], []
    for path in sheets:
        df = read_sheet(path, key)
        missing = len(key) - len(df)
        if missing:
            log.warning("%s: %d clips have no answer; analyzing the rest", path.name, missing)
        rows, summary = analyze_sheet(df, cfg)
        summary["unanswered"] = missing
        all_rows += rows
        summaries.append(summary)
    table = pd.DataFrame(all_rows)
    table.to_csv(out / "listening_results.csv", index=False)
    (out / "rq3.json").write_text(
        json.dumps({"sheets": summaries}, indent=2, default=float), encoding="utf-8"
    )

    order = list(cfg.get_path("listening.conditions"))
    lines = [
        "# RQ3: does it sound the same to the human ear?",
        "",
        "Each response sheet is analyzed on its own. Tape rate = share of clips answered "
        "tape (Wilson 95% CI over clips); the detector column is the primary detector's tape "
        "rate on the same clips. p-values are Holm-adjusted within each sheet (family F3).",
        "",
    ]
    for summary in summaries:
        name = summary["sheet"]
        lines += [
            f"## {name}",
            "",
            "| Condition | Clips | Tape rate [95% CI] | Binomial p vs. 0.5 | Detector tape rate "
            "| Gap (detector − ear) | McNemar p |",
            "|---|---|---|---|---|---|---|",
        ]
        sub = table[table["sheet"] == name].copy()
        sub["o"] = sub["condition"].map({c: i for i, c in enumerate(order)})
        for r in sub.sort_values("o").to_dict("records"):
            lines.append(
                f"| {r['condition']} | {r['n']} | {r['tape_rate']:.2f} "
                f"[{r['tape_rate_ci_low']:.2f}, {r['tape_rate_ci_high']:.2f}] | "
                f"{r['binomial_p_holm']:.3g} | {r['detector_tape_rate']:.2f} | "
                f"{r['gap']:+.2f} | {r['mcnemar_p_holm']:.3g} |"
            )
        lines += [
            "",
            f"Agreement with the detector: {summary['agreement_with_detector']:.2f} "
            f"(Cohen's kappa {summary['kappa_with_detector']:.2f}).",
        ]
        if "akai" in summary:
            a = summary["akai"]
            lines.append(
                f"Real Akai tape vs. its digital input: TPR {a['tpr']:.2f}, FPR {a['fpr']:.2f}, "
                f"balanced accuracy {a['balanced_accuracy']:.2f}."
            )
        for h in ("H3a", "H3b"):
            if h in summary:
                lines.append(f"{h} supported: **{summary[h]['supported']}**.")
        lines.append("")
    md = "\n".join(lines) + "\n"
    (out / "rq3_report.md").write_text(md, encoding="utf-8")
    write_run_info(out / "listening_analyze_run", cfg, "listening-analyze",
                   {"sheets": len(summaries)})  # fmt: skip
    print(md)


__all__ = ["analyze_sheet", "read_sheet", "run"]
