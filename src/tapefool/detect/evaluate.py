"""P5 eval-baseline: the one-time evaluation on the held-out data (RQ1).

Uses the detectors, thresholds and calibration frozen by ``train-detectors``; nothing is refit here.

- **Aalto test split, Akai clips:** every metric in METRICS.md for every detector, the dummy
  baselines and zero-shot CLAP, with block-bootstrap 95% CIs (``cv_group``), plus a breakdown by
  tape configuration and per part (collage, continuous). The test split is the second half of
  each part of the unseen Test-folder music, at both tape speeds.
- **H1a** primary ``balanced_accuracy`` ≥ 0.90. **H1b** DeLong primary vs. ``mel_baseline``, with
  every pairwise detector comparison (DeLong and McNemar) in family F1, Holm-corrected.
- **H1c** ``fpr`` on unprocessed MUSDB18 *test* excerpts with a Wilson CI (upper bound < 0.10).
- **H1d** for each CHOWTape emulation separately: its ``tpr`` vs. the Akai ``tpr``, with a
  bootstrap CI of the difference; Holm across the two emulations.
- **Generalization (ANALYSIS_PLAN §7):** test ROC AUC inside the validation bootstrap CI.

The test split is evaluated **once**: ``outputs/rq1/evaluated.lock`` records the selection it was
run with. Re-running with the same selection reproduces the same numbers; a different selection is
refused until the change is explained in ANALYSIS_PLAN.md section 8 and the lock removed.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from tapefool.config import Config
from tapefool.data.aalto import resplit
from tapefool.data.musdb import song_roles
from tapefool.detect.metrics import all_metrics, negative_only_metrics
from tapefool.detect.stats import delong_test, grouped_bootstrap, holm, mcnemar, wilson_ci
from tapefool.detect.train import AKAI_SOURCES, load_embeddings, zero_shot_proba
from tapefool.embed.run import AALTO_MANIFEST, MUSDB_MANIFEST
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.tracking import log_metrics, mlflow_run

log = logging.getLogger(__name__)

CI_KEYS = ("balanced_accuracy", "roc_auc", "tpr", "fpr", "mcc", "eer")
CHOWTAPE_SOURCES = ("chowtape", "chowtape_wowflutter")


class EvaluationLockedError(RuntimeError):
    """The test split was already evaluated with a different model selection."""


def _metric_fn(key: str, y: np.ndarray, p: np.ndarray, thr: float, cfg: Config):
    ev = cfg["eval"]

    def fn(idx: np.ndarray) -> float:
        yy = y[idx]
        if len(set(yy)) < 2:
            return float("nan")
        return all_metrics(yy, p[idx], thr, list(ev["fpr_operating_points"]), 10)[key]

    return fn


def score_set(
    y: np.ndarray, p: np.ndarray, thr: float, groups: np.ndarray, cfg: Config, seed: int
) -> dict[str, float]:
    ev = cfg["eval"]
    m = all_metrics(y, p, thr, list(ev["fpr_operating_points"]), int(ev["ece_bins"]))
    for key in CI_KEYS:
        _, lo, hi = grouped_bootstrap(
            _metric_fn(key, y, p, thr, cfg),
            groups,
            int(ev["bootstrap_iters"]),
            float(ev["ci"]),
            seed,
        )
        m[f"{key}_ci_low"], m[f"{key}_ci_high"] = lo, hi
    return m


def tpr_diff_ci(
    p_a: np.ndarray,
    g_a: np.ndarray,
    p_b: np.ndarray,
    g_b: np.ndarray,
    thr: float,
    cfg: Config,
    seed: int,
) -> tuple[float, float, float]:
    """TPR(a) − TPR(b) on all-positive sets, with a block-bootstrap CI (each set by its groups)."""
    ev = cfg["eval"]
    rng = np.random.default_rng(seed)
    ua, ub = np.unique(g_a), np.unique(g_b)
    ma = [np.flatnonzero(g_a == g) for g in ua]
    mb = [np.flatnonzero(g_b == g) for g in ub]
    hit_a, hit_b = p_a >= thr, p_b >= thr
    point = float(hit_a.mean() - hit_b.mean())
    vals = []
    for _ in range(int(ev["bootstrap_iters"])):
        ia = np.concatenate([ma[i] for i in rng.integers(0, len(ua), len(ua))])
        ib = np.concatenate([mb[i] for i in rng.integers(0, len(ub), len(ub))])
        vals.append(hit_a[ia].mean() - hit_b[ib].mean())
    lo, hi = np.percentile(vals, [(1 - ev["ci"]) / 2 * 100, (1 + ev["ci"]) / 2 * 100])
    # Two-sided bootstrap p-value for "difference = 0"
    v = np.asarray(vals)
    p_val = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    return point, float(lo), float(hi), p_val


def check_lock(cfg: Config, selection: dict[str, Any]) -> None:
    out = cfg.path("outputs") / "rq1"
    lock = out / "evaluated.lock"
    digest = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()[:16]
    if lock.exists():
        prev = json.loads(lock.read_text(encoding="utf-8"))
        if prev["selection_digest"] != digest:
            raise EvaluationLockedError(
                f"The Aalto test split was already evaluated on {prev['when']} with a different "
                "model selection. Explain the change in docs/ANALYSIS_PLAN.md section 8, "
                f"then delete {lock} to evaluate again."
            )
    out.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps(
            {"selection_digest": digest, "when": pd.Timestamp.now().isoformat(timespec="seconds")}
        ),
        encoding="utf-8",
    )


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _ci(r: dict[str, Any], key: str) -> str:
    return f"{_fmt(r.get(key))} [{_fmt(r.get(key + '_ci_low'))}, {_fmt(r.get(key + '_ci_high'))}]"


def spectral_brightness(x: np.ndarray, sr: int) -> tuple[float, float]:
    """(95% spectral rolloff in Hz, energy above 8 kHz relative to total in dB) of one clip."""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    total = float(spec.sum()) + 1e-20
    rolloff = float(freqs[np.searchsorted(np.cumsum(spec), 0.95 * total)])
    hf = float(spec[freqs >= 8000].sum()) + 1e-20
    return rolloff, 10 * np.log10(hf / total)


def lofi_check(cfg: Config, mus: pd.DataFrame, ids: list[str], name: str, det: Any) -> dict:
    """Are clean songs called tape darker (less treble) than the rest?

    Spearman correlation of P(tape) with spectral rolloff and with energy above 8 kHz, and the
    medians for excerpts called tape vs. not (Mann-Whitney U), on unseen clean MUSDB18 excerpts.
    Writes ``outputs/rq1/lofi_check.csv``.
    """
    from scipy import stats

    from tapefool.data.musdb import load_excerpt

    sr = int(cfg.get_path("audio.base_sr"))
    rows = mus.set_index("excerpt_id").loc[ids].reset_index()
    p = det.proba(load_embeddings(cfg, name, "musdb", ids))
    feats = [spectral_brightness(load_excerpt(r, cfg), sr) for r in rows.itertuples()]
    df = rows[["excerpt_id", "song", "split"]].assign(
        p_tape=p,
        called_tape=p >= det.threshold,
        rolloff_hz=[f[0] for f in feats],
        hf_db=[f[1] for f in feats],
    )
    df.to_csv(cfg.path("outputs") / "rq1" / "lofi_check.csv", index=False)
    out: dict[str, Any] = {
        "detector": name,
        "n": len(df),
        "n_called_tape": int(df["called_tape"].sum()),
    }
    for col in ("rolloff_hz", "hf_db"):
        rho, p_rho = stats.spearmanr(df["p_tape"], df[col])
        a, b = df.loc[df["called_tape"], col], df.loc[~df["called_tape"], col]
        mw = (
            stats.mannwhitneyu(a, b, alternative="less").pvalue
            if len(a) and len(b)
            else float("nan")
        )
        out[col] = {
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
            "median_called_tape": float(a.median()) if len(a) else float("nan"),
            "median_called_clean": float(b.median()) if len(b) else float("nan"),
            "mannwhitney_p_darker": float(mw),
        }
    out["top_songs"] = (
        df.groupby("song")["p_tape"].mean().sort_values(ascending=False).head(10).round(3).to_dict()
    )
    return out


def run(cfg: Config) -> None:
    seed = int(cfg["seed"])
    set_global_seed(seed)
    alpha = float(cfg.get_path("eval.alpha"))
    group_col = cfg.get_path("detector.group_col")
    models_dir = cfg.path("outputs") / "models"
    selection = json.loads((models_dir / "selection.json").read_text(encoding="utf-8"))
    check_lock(cfg, selection)
    primary, second = selection["primary"], selection["second"]
    dets = {n: joblib.load(p) for n, p in selection["models"].items()}
    val = pd.read_csv(models_dir / "val_metrics.csv").set_index("model")

    clips = resplit(pd.read_parquet(cfg.path("work") / AALTO_MANIFEST), cfg)
    test = clips[clips["split"] == "test"]
    akai = test[test["source"].isin(AKAI_SOURCES)]
    y, g = akai["label"].to_numpy(), akai[group_col].to_numpy()
    probs = {
        n: d.proba(load_embeddings(cfg, n, "aalto", akai["clip_id"].tolist()))
        for n, d in dets.items()
    }

    rows = []
    tr = clips[(clips["split"] == "train") & clips["source"].isin(AKAI_SOURCES)]
    prior = float(tr["label"].mean())
    rng = np.random.default_rng(seed)
    baselines = {
        "dummy_stratified": (rng.random(len(y)) < prior).astype(float),
        "dummy_prior": np.full(len(y), float(prior >= 0.5)),
    }
    for name, p in baselines.items():
        rows.append(
            {
                "model": name,
                "kind": "baseline",
                "threshold": 0.5,
                **score_set(y, p, 0.5, g, cfg, seed),
            }
        )
    for name, p in probs.items():
        thr = dets[name].threshold
        rows.append(
            {
                "model": name,
                "kind": "detector",
                "threshold": thr,
                **score_set(y, p, thr, g, cfg, seed),
            }
        )
    if "clap_music" in dets:
        feats_clap = load_embeddings(cfg, "clap_music", "aalto", akai["clip_id"].tolist())
        p_zs = zero_shot_proba(cfg, feats_clap)
        if p_zs is not None:
            rows.append(
                {
                    "model": "clap_zero_shot",
                    "kind": "reference",
                    "threshold": 0.5,
                    **score_set(y, p_zs, 0.5, g, cfg, seed),
                }
            )
    table = pd.DataFrame(rows)

    by_cfg = []
    # Breakdowns: each tape configuration, and each part of the test music (e.g. collage vs.
    # continuous piece) when the split defines parts
    subsets = [
        (c, akai["tape_config"].to_numpy() == c) for c in sorted(akai["tape_config"].unique())
    ]
    if "part" in akai.columns:
        parts = akai["part"].fillna("").to_numpy()
        subsets += [(f"{pt} (both speeds)", parts == pt) for pt in sorted(set(parts)) if pt]
    for name, p in probs.items():
        for cfg_name, mask in subsets:
            mm = all_metrics(y[mask], p[mask], dets[name].threshold, [0.05], 10)
            by_cfg.append(
                {
                    "model": name,
                    "tape_config": cfg_name,
                    "balanced_accuracy": mm["balanced_accuracy"],
                    "roc_auc": mm["roc_auc"],
                    "tpr": mm["tpr"],
                    "fpr": mm["fpr"],
                }
            )

    # Family F1: every pairwise detector comparison (DeLong on AUC, McNemar on decisions)
    names = list(probs)
    f1 = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            dl = delong_test(y, probs[a], probs[b])
            mc = mcnemar(
                dets[a].predict_from_proba(probs[a]) == y,
                dets[b].predict_from_proba(probs[b]) == y,
                int(cfg.get_path("eval.mcnemar_exact_below")),
            )
            f1 += [
                {"test": "delong", "a": a, "b": b, "diff": dl["diff"], "p": dl["p_value"]},
                {
                    "test": "mcnemar",
                    "a": a,
                    "b": b,
                    "diff": float(mc["b"] - mc["c"]),
                    "p": mc["p_value"],
                },
            ]
    for row, p_adj in zip(f1, holm([r["p"] for r in f1]) if f1 else [], strict=True):
        row["p_holm"] = p_adj

    prim = table.set_index("model").loc[primary]
    hyp: dict[str, Any] = {}
    hyp["H1a"] = {
        "balanced_accuracy": prim["balanced_accuracy"],
        "ci": [prim["balanced_accuracy_ci_low"], prim["balanced_accuracy_ci_high"]],
        "supported": bool(prim["balanced_accuracy"] >= 0.90),
    }
    h1b = next(
        (r for r in f1 if r["test"] == "delong" and {r["a"], r["b"]} == {primary, "mel_baseline"}),
        None,
    )
    if h1b and primary != "mel_baseline":
        sign = 1 if h1b["a"] == primary else -1
        hyp["H1b"] = {
            "auc_diff_primary_minus_mel": sign * h1b["diff"],
            "p_holm": h1b["p_holm"],
            "supported": bool(sign * h1b["diff"] > 0 and h1b["p_holm"] < alpha),
        }
    else:
        hyp["H1b"] = {"supported": False, "note": "the primary detector is the mel baseline"}

    musdb_path = cfg.path("work") / MUSDB_MANIFEST
    musdb_rows = []
    if musdb_path.exists():
        mus = pd.read_parquet(musdb_path)
        role = song_roles(mus, cfg)
        for split in ("train", "test"):
            # Train songs the detectors trained or validated on are left out (detector.extra_clean).
            ids = mus.loc[(mus["split"] == split) & role.isin(["search", "test"]), "excerpt_id"]
            ids = ids.tolist()
            if not ids:
                continue
            for name, det in dets.items():
                p = det.proba(load_embeddings(cfg, name, "musdb", ids))
                m = negative_only_metrics(p, det.threshold)
                lo, hi = wilson_ci(
                    int(round(m["fpr"] * len(p))), len(p), float(cfg.get_path("eval.ci"))
                )
                musdb_rows.append(
                    {"model": name, "split": split, **m, "fpr_ci_low": lo, "fpr_ci_high": hi}
                )
        lofi = None
        lofi_ids = mus.loc[role.isin(["search", "test"]), "excerpt_id"].tolist()
        if lofi_ids:
            from tapefool.search.scoring import rq2_detectors

            target = rq2_detectors(cfg)[0]
            lofi = lofi_check(cfg, mus, lofi_ids, target, dets[target])
            hyp["lofi_check"] = lofi
        mt = pd.DataFrame(musdb_rows)
        r = mt[(mt["model"] == primary) & (mt["split"] == "test")]
        if len(r):
            r = r.iloc[0]
            hyp["H1c"] = {
                "fpr": r["fpr"],
                "ci": [r["fpr_ci_low"], r["fpr_ci_high"]],
                "supported": bool(r["fpr_ci_high"] < 0.10),
            }

    chow_rows = []
    akai_tape = akai[akai["label"] == 1]
    p_akai = probs[primary][akai["label"].to_numpy() == 1]
    for src in CHOWTAPE_SOURCES:
        ch = test[test["source"] == src]
        if ch.empty:
            continue
        for name, det in dets.items():
            p_ch = det.proba(load_embeddings(cfg, name, "aalto", ch["clip_id"].tolist()))
            p_ak = probs[name][akai["label"].to_numpy() == 1]
            d, lo, hi, p_val = tpr_diff_ci(
                p_ch,
                ch[group_col].to_numpy(),
                p_ak,
                akai_tape[group_col].to_numpy(),
                det.threshold,
                cfg,
                seed,
            )
            chow_rows.append(
                {
                    "model": name,
                    "emulation": src,
                    "tpr_chowtape": float((p_ch >= det.threshold).mean()),
                    "tpr_akai": float((p_ak >= det.threshold).mean()),
                    "diff": d,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p": p_val,
                }
            )
    ct = pd.DataFrame(chow_rows)
    if len(ct):
        prim_rows = ct[ct["model"] == primary].copy()
        prim_rows["p_holm"] = holm(prim_rows["p"].tolist())
        hyp["H1d"] = {
            r.emulation: {
                "tpr_chowtape": r.tpr_chowtape,
                "tpr_akai": r.tpr_akai,
                "diff_ci": [r.ci_low, r.ci_high],
                "p_holm": r.p_holm,
                "supported": bool(r.ci_high < 0),
            }
            for r in prim_rows.itertuples()
        }
    del p_akai

    if primary in val.index:
        lo, hi = val.loc[primary, "roc_auc_ci_low"], val.loc[primary, "roc_auc_ci_high"]
        hyp["generalizes"] = {
            "test_roc_auc": prim["roc_auc"],
            "val_roc_auc_ci": [lo, hi],
            "balanced_accuracy_ok": bool(prim["balanced_accuracy"] >= 0.90),
            "within_val_ci": bool(lo <= prim["roc_auc"] <= hi),
        }

    out = cfg.path("outputs") / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(by_cfg).to_csv(out / "test_by_tape_config.csv", index=False)
    pd.DataFrame(f1).to_csv(out / "family_f1_tests.csv", index=False)
    if musdb_rows:
        pd.DataFrame(musdb_rows).to_csv(out / "musdb_unprocessed_fpr.csv", index=False)
    if len(ct):
        ct.to_csv(out / "chowtape_check.csv", index=False)
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=2, default=float), encoding="utf-8")

    search_name = str(cfg.get_path("search.detector", "primary") or "primary")
    if search_name == "primary":
        search_name = primary
    lines = [
        "# RQ1: detection on the held-out Aalto test split (second half of the unseen music)",
        "",
        f"Primary detector `{primary}`, second `{second}`; the effects search and listening "
        f"test use `{search_name}` (`search.detector`). Thresholds and calibration frozen "
        "on validation. The test split is the second half of each part (collage, continuous) "
        "at both tape speeds, "
        f"{len(akai)} clips; 95% CIs resample 60 s blocks.",
        "",
        "| Model | Balanced accuracy | ROC AUC | TPR | FPR | EER |",
        "|---|---|---|---|---|---|",
    ]
    for r in table.to_dict(orient="records"):
        lines.append(
            f"| {r['model']} | {_ci(r, 'balanced_accuracy')} | {_ci(r, 'roc_auc')} | "
            f"{_ci(r, 'tpr')} | {_ci(r, 'fpr')} | {_ci(r, 'eer')} |"
        )
    lines += [
        "",
        "## By tape configuration and part of the test music",
        "",
        "| Model | Tape | Bal. acc. | ROC AUC | TPR | FPR |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['model']} | {r['tape_config']} | {_fmt(r['balanced_accuracy'])} | "
        f"{_fmt(r['roc_auc'])} | {_fmt(r['tpr'])} | {_fmt(r['fpr'])} |"
        for r in by_cfg
    ]
    if musdb_rows:
        lines += [
            "",
            "## Clean songs (unprocessed MUSDB18; all true negatives)",
            "",
            "Train rows use only the songs kept for the effects search, never seen by a detector.",
            "",
            "| Model | Split | FPR [95% Wilson CI] | Mean P(tape) |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r['model']} | {r['split']} | {_fmt(r['fpr'])} [{_fmt(r['fpr_ci_low'])}, "
            f"{_fmt(r['fpr_ci_high'])}] | {_fmt(r['mean_p_tape'])} |"
            for r in musdb_rows
        ]
    if len(ct):
        lines += [
            "",
            "## CHOWTape vs. real tape (H1d)",
            "",
            "| Model | Emulation | TPR CHOWTape | TPR Akai | Difference [95% CI] |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.model} | {r.emulation} | {_fmt(r.tpr_chowtape)} | {_fmt(r.tpr_akai)} | "
            f"{_fmt(r.diff)} [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}] |"
            for r in ct.itertuples()
        ]
    if f1:
        lines += [
            "",
            "## Detector comparisons (family F1, Holm)",
            "",
            "| Test | A | B | Diff | p (Holm) |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['test']} | {r['a']} | {r['b']} | {_fmt(r['diff'])} | {_fmt(r['p_holm'])} |"
            for r in f1
        ]
    lf = hyp.get("lofi_check")
    if lf:
        lines += [
            "",
            f"## Are clean songs called tape darker? (`{lf['detector']}`)",
            "",
            f"{lf['n_called_tape']} of {lf['n']} unseen clean MUSDB18 excerpts are called tape. "
            "Spearman correlation of P(tape) with brightness, and medians for excerpts called "
            "tape vs. not (Mann-Whitney U, one-sided: called-tape excerpts are darker).",
            "",
            "| Measure | Spearman rho (p) | Median, called tape | Median, called clean | p |",
            "|---|---|---|---|---|",
        ]
        for col, label in (
            ("rolloff_hz", "95% rolloff (Hz)"),
            ("hf_db", "Energy above 8 kHz (dB)"),
        ):
            c = lf[col]
            lines.append(
                f"| {label} | {_fmt(c['spearman_rho'])} ({_fmt(c['spearman_p'])}) | "
                f"{_fmt(c['median_called_tape'])} | {_fmt(c['median_called_clean'])} | "
                f"{_fmt(c['mannwhitney_p_darker'])} |"
            )
        lines += ["", "Songs with the highest mean P(tape): " + "; ".join(
            f"{k} ({v:.2f})" for k, v in lf["top_songs"].items())]  # fmt: skip
    lines += [
        "",
        "## Hypotheses",
        "",
        "```json",
        json.dumps(hyp, indent=2, default=float),
        "```",
        "",
    ]
    md = "\n".join(lines) + "\n"
    (out / "rq1_report.md").write_text(md, encoding="utf-8")
    with mlflow_run(cfg, "eval-baseline", primary=primary):
        log_metrics({f"test_{k}": v for k, v in prim.items() if isinstance(v, float)})
    write_run_info(out, cfg, "eval-baseline", {"primary": primary, "second": second})
    print(md)


__all__ = ["EvaluationLockedError", "run", "tpr_diff_ci"]
