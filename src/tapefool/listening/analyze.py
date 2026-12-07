"""P7 listening-analyze: "Does it sound the same to the human ear?" (RQ3).

Reads every response sheet (``clip,answer[,choices]`` CSVs saved by ``listening_test.html``) in
``listening.responses_dir`` and joins it to ``outputs/rq3/key.csv``. Answers are ``tape`` (real
tape), ``effects`` (tape-like effects) or ``digital``; a sheet without a ``choices`` column was
answered with tape/digital only. "Tape rate" counts both ``tape`` and ``effects``, since both
mean the clip sounds like tape, so every sheet is scored the same way. Each sheet is analyzed on
its own:

- per condition: tape rate with a Wilson CI over clips, an exact binomial test against 0.5, the
  detector's tape rate on the same clips, and an exact McNemar test of sheet vs. detector calls;
- on the Akai conditions (real tape vs. its digital input): ``tpr``, ``fpr``, balanced accuracy;
- Cohen's kappa between the sheet and the detector over all clips;
- three-answer sheets only: the share of clips given the right label (``TRUTH``: Akai output =
  real tape; Optuna chain and CHOW Tape = tape-like effects; clean song and Akai input =
  digital), per condition and overall, with an exact one-sided binomial test against 1/3.

Family F3 (Holm, within each sheet): the binomial and McNemar tests, plus the label-accuracy test.
H3a: the tape rate on ``optuna_chain`` is below the detector's, with Holm McNemar p <
``eval.alpha``. H3b: the gap (detector rate minus sheet rate) is smaller for ``chowtape_plugin``
than for ``optuna_chain``. H3c: overall label accuracy is above 1/3, with Holm p < ``eval.alpha``.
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

ANSWERS = {"tape": True, "effects": True, "digital": False}  # True = sounds like tape
TRUTH = {
    "akai_target": "tape",
    "optuna_chain": "effects",
    "chowtape_plugin": "effects",
    "clean_musdb": "digital",
    "akai_input": "digital",
}


def read_sheet(path: Path, key: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).rename(columns=str.strip)
    if not {"clip", "answer"} <= set(df.columns):
        raise ValueError(f"{path.name}: needs columns clip,answer")
    df["answer"] = df["answer"].str.strip().str.lower()
    bad = df[~df["answer"].isin(ANSWERS)]
    if len(bad):
        raise ValueError(
            f"{path.name}: answers must be tape, effects or digital, "
            f"got {sorted(set(bad['answer']))}"
        )
    unknown = set(df["clip"]) - set(key["clip"])
    if unknown:
        raise ValueError(f"{path.name}: {len(unknown)} clip names are not in key.csv (old kit?)")
    if df["clip"].duplicated().any():
        raise ValueError(f"{path.name}: a clip is answered twice")
    three = "choices" in df.columns and "effects" in str(df["choices"].iloc[0])
    out = key.merge(df[["clip", "answer"]], on="clip", how="inner")
    out["sheet_tape"] = out["answer"].map(ANSWERS)
    out["three_answers"] = three
    out["sheet"] = path.stem
    return out


def analyze_sheet(df: pd.DataFrame, cfg: Config) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ci = float(cfg.get_path("eval.ci"))
    alpha = float(cfg.get_path("eval.alpha"))
    three = bool(df["three_answers"].iloc[0])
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
        if three and cond in TRUTH:
            rows[-1]["label_accuracy"] = float((g["answer"] == TRUTH[cond]).mean())
            for a in ("tape", "effects", "digital"):
                rows[-1][f"answered_{a}"] = float((g["answer"] == a).mean())
        tests += [(cond, "binomial_p", binom_p), (cond, "mcnemar_p", mc["p_value"])]
    label = None
    if three:
        known = df[df["condition"].isin(TRUTH)]
        k = int((known["answer"] == known["condition"].map(TRUTH)).sum())
        p = float(stats.binomtest(k, len(known), 1 / 3, alternative="greater").pvalue)
        lo, hi = wilson_ci(k, len(known), ci)
        label = {"accuracy": k / len(known), "ci_low": lo, "ci_high": hi, "n": len(known),
                 "binomial_p": p}  # fmt: skip
        tests.append(("all", "label_p", p))
    adj = holm([t[2] for t in tests])
    by = {(c, name): a for (c, name, _), a in zip(tests, adj, strict=True)}
    for r in rows:
        r["binomial_p_holm"] = by[(r["condition"], "binomial_p")]
        r["mcnemar_p_holm"] = by[(r["condition"], "mcnemar_p")]
    if label is not None:
        label["binomial_p_holm"] = by[("all", "label_p")]

    table = {r["condition"]: r for r in rows}
    summary: dict[str, Any] = {"sheet": df["sheet"].iloc[0], "n_clips": len(df),
                               "three_answers": three}  # fmt: skip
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
    if label is not None:
        summary["H3c"] = {**label, "supported": bool(label["binomial_p_holm"] < alpha)}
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
        "My answers are analyzed one answer sheet at a time. Tape rate = share of clips I "
        "answered real tape or tape-like effects (Wilson 95% CI over clips); the detector column "
        "is the search detector's tape rate on the same clips. p-values are Holm-adjusted "
        "within each answer sheet (family F3).",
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
        if "H3c" in summary:
            c = summary["H3c"]
            sub3 = sub.sort_values("o")
            lines += [
                "",
                "Three answers (share of each condition's clips given each answer; the right "
                "one is real tape for akai_target, tape-like effects for optuna_chain and "
                "chowtape_plugin, digital otherwise):",
                "",
                "| Condition | Real tape | Tape-like effects | Digital | Right label |",
                "|---|---|---|---|---|",
            ]
            for r in sub3.to_dict("records"):
                lines.append(
                    f"| {r['condition']} | {r['answered_tape']:.2f} | "
                    f"{r['answered_effects']:.2f} | {r['answered_digital']:.2f} | "
                    f"{r['label_accuracy']:.2f} |"
                )
            lines += [
                "",
                f"Right label overall: {c['accuracy']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]"
                f" of {c['n']} clips; chance is 0.33 (one-sided binomial, Holm p "
                f"{c['binomial_p_holm']:.3g}).",
            ]
        for h in ("H3a", "H3b", "H3c"):
            if h in summary:
                lines.append(f"{h} supported: **{summary[h]['supported']}**.")
        lines.append("")
    md = "\n".join(lines) + "\n"
    (out / "rq3_report.md").write_text(md, encoding="utf-8")
    write_run_info(out / "listening_analyze_run", cfg, "listening-analyze",
                   {"sheets": len(summaries)})  # fmt: skip
    print(md)


__all__ = ["analyze_sheet", "read_sheet", "run"]
