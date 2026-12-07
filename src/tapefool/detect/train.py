"""P4 train-detectors: one logistic-regression detector per embedding; select on validation.

For every embedder listed in ``cache/embeddings/index.json``:

1. **Train** on the Aalto ``train`` split (all Train and Val folder recordings after ``resplit``),
   Akai clips only (clean input = 0, Akai output = 1), plus the MUSDB18 train songs picked by
   ``detector.extra_clean`` as extra clean examples (their own ``musdb/<song>`` groups; a share of
   them joins validation). ``StandardScaler`` → L2 ``LogisticRegression`` (``class_weight:
   balanced``). C is tuned over ``detector.C_grid`` by ``GroupKFold`` on ``detector.group_col``
   (``cv_group``: recording + 60 s block, shared by the clean and tape versions), so neighbouring
   clips and the two versions of a passage never sit on both sides of a fold. No random splitting
   anywhere.
2. **Validate** on the Aalto ``val`` split (first half of each part of the Test-folder music): every
   metric in METRICS.md, with block-bootstrap CIs for ROC AUC and balanced accuracy, and a breakdown
   by tape configuration.
3. **Threshold** by ``detector.threshold_rule`` (Youden's J) on validation, then frozen.
4. **Calibration**: if validation ECE > ``detector.ece_poor_above``, Platt scaling is fit on
   validation and both versions are reported; the calibrated one is used downstream.
5. **Early warning** (ANALYSIS_PLAN §8): the false-positive rate on *unprocessed MUSDB18 train*
   excerpts, all true negatives. MUSDB18 test songs are not touched here.

Beside every detector: ``dummy_stratified`` and ``dummy_prior`` (chance given the class
balance), and zero-shot CLAP as a no-training reference. Selection (ANALYSIS_PLAN §5):
primary = best validation ROC AUC, ties by lower log loss; second = best remaining *pretrained*
embedder (never the mel baseline). The Aalto test split and the CHOWTape clips are not touched
by this stage.

Writes ``outputs/models/{<embedder>.joblib, selection.json, val_metrics.csv, val_report.md}``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tapefool.config import Config
from tapefool.data.aalto import resplit
from tapefool.data.musdb import song_roles
from tapefool.detect.metrics import all_metrics, choose_threshold, negative_only_metrics
from tapefool.detect.stats import grouped_bootstrap
from tapefool.embed.run import AALTO_MANIFEST, MUSDB_MANIFEST, embed_dir
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.tracking import log_metrics, log_params, mlflow_run

log = logging.getLogger(__name__)

AKAI_SOURCES = ("akai_input", "akai")
PRETRAINED_EXCLUDE = ("mel_baseline",)


class TrainingError(RuntimeError):
    """Detectors could not be trained."""


class Detector:
    """A fitted pipeline plus optional Platt calibration and the frozen threshold."""

    def __init__(self, name: str, pipeline: Any, threshold: float, platt: Any = None) -> None:
        self.name, self.pipeline, self.threshold, self.platt = name, pipeline, threshold, platt

    def raw_proba(self, feats: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(feats)[:, 1]

    def proba(self, feats: np.ndarray) -> np.ndarray:
        p = self.raw_proba(feats)
        if self.platt is None:
            return p
        return self.platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]

    def predict(self, feats: np.ndarray) -> np.ndarray:
        return (self.proba(feats) >= self.threshold).astype(int)

    def predict_from_proba(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) >= self.threshold).astype(int)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_embeddings(cfg: Config, name: str, dataset: str, ids: list[str]) -> np.ndarray:
    data = np.load(embed_dir(cfg, name) / f"{dataset}.npz", allow_pickle=False)
    pos = {k: i for i, k in enumerate(data["ids"].tolist())}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise TrainingError(
            f"{name}: {len(missing)} {dataset} clips have no embedding; re-run embed"
        )
    return data["X"][[pos[i] for i in ids]]


def fit_detector(feats: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: Config) -> GridSearchCV:
    d = cfg["detector"]
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight=d["class_weight"], max_iter=int(d["max_iter"])),
    )
    n_groups = len(np.unique(groups))
    folds = min(int(d["cv_folds"]), n_groups)
    if folds < 2:
        raise TrainingError(f"Only {n_groups} {d['group_col']} group(s) in train; need at least 2")
    search = GridSearchCV(
        pipe,
        {"logisticregression__C": list(d["C_grid"])},
        cv=GroupKFold(n_splits=folds),
        scoring=d["cv_scoring"],
        refit=True,
    )
    search.fit(feats, y, groups=groups)
    return search


def evaluate(
    y: np.ndarray, p: np.ndarray, thr: float, groups: np.ndarray, cfg: Config, seed: int
) -> dict[str, float]:
    ev = cfg["eval"]
    m = all_metrics(y, p, thr, list(ev["fpr_operating_points"]), int(ev["ece_bins"]))
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    def _auc(idx: np.ndarray) -> float:
        return roc_auc_score(y[idx], p[idx]) if len(set(y[idx])) == 2 else float("nan")

    def _bacc(idx: np.ndarray) -> float:
        if len(set(y[idx])) < 2:
            return float("nan")
        return balanced_accuracy_score(y[idx], (p[idx] >= thr).astype(int))

    iters, ci = int(ev["bootstrap_iters"]), float(ev["ci"])
    for key, fn in (("roc_auc", _auc), ("balanced_accuracy", _bacc)):
        _, lo, hi = grouped_bootstrap(fn, groups, iters, ci, seed)
        m[f"{key}_ci_low"], m[f"{key}_ci_high"] = lo, hi
    return m


def zero_shot_proba(cfg: Config, audio_emb: np.ndarray) -> np.ndarray | None:
    path = embed_dir(cfg, "clap_music") / "zeroshot_text.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    audio_unit = audio_emb / np.linalg.norm(audio_emb, axis=1, keepdims=True).clip(1e-12)
    text_unit = z["T"] / np.linalg.norm(z["T"], axis=1, keepdims=True).clip(1e-12)
    sims = float(z["logit_scale"]) * audio_unit @ text_unit.T
    k = int(z["n_tape"])
    # Softmax over all prompts; P(tape) = total probability on the tape prompts
    e = np.exp(sims - sims.max(axis=1, keepdims=True))
    return e[:, :k].sum(axis=1) / e.sum(axis=1)


def select(table: pd.DataFrame) -> dict[str, Any]:
    trained = table[table["kind"] == "detector"].sort_values(
        ["roc_auc", "log_loss"], ascending=[False, True]
    )
    if trained.empty:
        raise TrainingError("No detector was trained")
    primary = trained.iloc[0]["model"]
    rest = trained[(trained["model"] != primary) & ~trained["model"].isin(PRETRAINED_EXCLUDE)]
    second = rest.iloc[0]["model"] if len(rest) else None
    return {"primary": primary, "second": second}


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def report_md(
    table: pd.DataFrame, by_config: pd.DataFrame, sel: dict[str, Any], notes: list[str]
) -> str:
    cols = [
        "model",
        "roc_auc",
        "roc_auc_ci_low",
        "roc_auc_ci_high",
        "balanced_accuracy",
        "tpr",
        "fpr",
        "eer",
        "log_loss",
        "ece",
        "threshold",
        "C",
        "musdb_train_fpr",
    ]
    lines = ["# Detector validation (first half of the unseen Akai music)", ""]
    lines += [
        f"**Primary detector:** `{sel['primary']}`  ",
        f"**Second detector:** `{sel['second']}`",
        "",
    ]
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table.itertuples():
        vals = [_fmt(getattr(r, c, None)) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    lines += [
        "",
        "`musdb_train_fpr`: share of unprocessed MUSDB18 *train* excerpts called tape "
        "(all are clean). Test songs are untouched until the fool test.",
        "",
    ]
    lines += [
        "## By tape configuration (validation)",
        "",
        "| model | tape_config | balanced_accuracy | roc_auc |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r.model} | {r.tape_config} | {r.balanced_accuracy:.3f} | {r.roc_auc:.3f} |"
        for r in by_config.itertuples()
    ]
    lines.append("")
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(lines) + "\n"


def run(cfg: Config) -> None:
    seed = int(cfg["seed"])
    set_global_seed(seed)
    d = cfg["detector"]
    index = json.loads((cfg.path("embeddings") / "index.json").read_text(encoding="utf-8"))
    names = index["available"]
    clips = resplit(pd.read_parquet(cfg.path("work") / AALTO_MANIFEST), cfg)
    akai = clips[clips["source"].isin(AKAI_SOURCES)]
    tr, va = akai[akai["split"] == "train"], akai[akai["split"] == "val"]
    for part, df in (("train", tr), ("val", va)):
        if df["label"].nunique() < 2:
            raise TrainingError(f"Aalto {part} split lacks one of the classes")
    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
    g_tr, g_va = tr[d["group_col"]].to_numpy(), va[d["group_col"]].to_numpy()
    musdb_path = cfg.path("work") / MUSDB_MANIFEST
    musdb = pd.read_parquet(musdb_path) if musdb_path.exists() else None
    if musdb is not None:
        musdb = musdb.assign(role=song_roles(musdb, cfg))
    # Clean songs the detectors never see: the effects-search songs.
    mus_train_ids = (
        musdb.loc[musdb["role"] == "search", "excerpt_id"].tolist() if musdb is not None else []
    )
    extra = {
        part: musdb[musdb["role"] == f"detector_{part}"] if musdb is not None else pd.DataFrame()
        for part in ("train", "val")
    }
    mus_ids = {part: df["excerpt_id"].tolist() for part, df in extra.items() if len(df)}
    if mus_ids:
        y_tr = np.concatenate([y_tr, np.zeros(len(extra["train"]), int)])
        g_tr = np.concatenate([g_tr, ("musdb/" + extra["train"]["song"]).to_numpy()])
        y_va = np.concatenate([y_va, np.zeros(len(extra["val"]), int)])
        g_va = np.concatenate([g_va, ("musdb/" + extra["val"]["song"]).to_numpy()])
    cfg_va = np.concatenate([va["tape_config"].to_numpy(), np.full(len(extra["val"]), "musdb")])

    def features(name: str, part: str, aalto_df: pd.DataFrame) -> np.ndarray:
        feats = load_embeddings(cfg, name, "aalto", aalto_df["clip_id"].tolist())
        if part in mus_ids:
            feats = np.vstack([feats, load_embeddings(cfg, name, "musdb", mus_ids[part])])
        return feats

    out = cfg.path("outputs") / "models"
    out.mkdir(parents=True, exist_ok=True)
    rows, by_cfg, notes = [], [], []
    if mus_ids:
        notes.append(
            f"Extra clean examples: {len(extra['train'])} MUSDB18 train excerpts in training, "
            f"{len(extra['val'])} in validation ({extra['train']['song'].nunique()} + "
            f"{extra['val']['song'].nunique()} songs); `musdb_train_fpr` uses only the "
            f"{len(mus_train_ids)} excerpts of songs kept for the effects search."
        )
    notes.append(
        f"Class balance: train {int(y_tr.sum())} tape / {int((1 - y_tr).sum())} clean; "
        f"val {int(y_va.sum())} tape / {int((1 - y_va).sum())} clean."
    )
    notes.append(
        f"Train groups ({d['group_col']}): {len(np.unique(g_tr))}; "
        f"val groups: {len(np.unique(g_va))}."
    )

    for kind, strategy in (("dummy_stratified", "stratified"), ("dummy_prior", "prior")):
        if kind not in d.get("baselines", []):
            continue
        dummy = DummyClassifier(strategy=strategy, random_state=seed).fit(
            np.zeros((len(y_tr), 1)), y_tr
        )
        p = dummy.predict_proba(np.zeros((len(y_va), 1)))[:, 1]
        m = evaluate(y_va, p, 0.5, g_va, cfg, seed)
        rows.append({"model": kind, "kind": "baseline", "threshold": 0.5, **m})

    for name in names:
        feats_tr = features(name, "train", tr)
        feats_va = features(name, "val", va)
        with mlflow_run(cfg, "train-detectors", run_name=name, embedder=name):
            search = fit_detector(feats_tr, y_tr, g_tr, cfg)
            pipe = search.best_estimator_
            best_c = float(search.best_params_["logisticregression__C"])
            p_raw = pipe.predict_proba(feats_va)[:, 1]
            thr = choose_threshold(y_va, p_raw, d["threshold_rule"], d["fixed_threshold"])
            m = evaluate(y_va, p_raw, thr, g_va, cfg, seed)
            platt = None
            if d.get("calibration", "none") == "platt" or m["ece"] > float(d["ece_poor_above"]):
                platt = LogisticRegression().fit(_logit(p_raw).reshape(-1, 1), y_va)
                det = Detector(name, pipe, 0.5, platt)
                p_cal = det.proba(feats_va)
                det.threshold = choose_threshold(
                    y_va, p_cal, d["threshold_rule"], d["fixed_threshold"]
                )
                m_cal = evaluate(y_va, p_cal, det.threshold, g_va, cfg, seed)
                notes.append(
                    f"{name}: validation ECE {m['ece']:.3f} > {d['ece_poor_above']}; "
                    "Platt "
                    "scaling fit on validation "
                    f"(ECE after {m_cal['ece']:.3f}). Uncalibrated "
                    "row shown as `<name>_uncalibrated`."
                )
                rows.append(
                    {
                        "model": f"{name}_uncalibrated",
                        "kind": "uncalibrated",
                        "C": best_c,
                        "threshold": thr,
                        **m,
                    }
                )
                m, thr = m_cal, det.threshold
            else:
                det = Detector(name, pipe, thr)
            row = {"model": name, "kind": "detector", "C": best_c, "threshold": thr, **m}
            if mus_train_ids:
                p_mus = det.proba(load_embeddings(cfg, name, "musdb", mus_train_ids))
                row["musdb_train_fpr"] = negative_only_metrics(p_mus, det.threshold)["fpr"]
                row["musdb_train_mean_p_tape"] = float(p_mus.mean())
            rows.append(row)
            log_params(
                {
                    "embedder": name,
                    "C": best_c,
                    "threshold": det.threshold,
                    "calibrated": platt is not None,
                }
            )
            log_metrics({f"val_{k}": v for k, v in row.items() if isinstance(v, float)})
            joblib.dump(det, out / f"{name}.joblib")
            for cfg_name in sorted(set(cfg_va)):
                mask = cfg_va == cfg_name
                if len(set(y_va[mask])) < 2:
                    continue
                mm = all_metrics(y_va[mask], det.proba(feats_va[mask]), det.threshold, [0.05], 10)
                by_cfg.append(
                    {
                        "model": name,
                        "tape_config": cfg_name,
                        "balanced_accuracy": mm["balanced_accuracy"],
                        "roc_auc": mm["roc_auc"],
                    }
                )

        if name == "clap_music":
            p_zs = zero_shot_proba(cfg, feats_va)
            if p_zs is not None:
                m = evaluate(y_va, p_zs, 0.5, g_va, cfg, seed)
                rows.append({"model": "clap_zero_shot", "kind": "reference", "threshold": 0.5, **m})

    for skipped, why in index.get("skipped", {}).items():
        notes.append(f"{skipped} not trained: {why}")
    table = pd.DataFrame(rows)
    sel = select(table)
    musdb_fpr = (
        table.loc[table["model"] == sel["primary"], "musdb_train_fpr"]
        if "musdb_train_fpr" in table.columns
        else pd.Series(dtype=float)
    )
    flag_above = float(cfg.get_path("eval.musdb_fpr_flag_above"))
    if len(musdb_fpr) and pd.notna(musdb_fpr.iloc[0]) and musdb_fpr.iloc[0] > flag_above:
        notes.insert(
            0,
            f"**FLAG:** the primary detector calls {musdb_fpr.iloc[0]:.0%} of clean "
            f"MUSDB18 train excerpts tape (> {flag_above:.0%}); "
            "see ANALYSIS_PLAN §8.",
        )
    if sel["primary"] in PRETRAINED_EXCLUDE:
        notes.insert(0, "**FLAG:** the mel baseline has the best validation ROC AUC.")

    table.to_csv(out / "val_metrics.csv", index=False)
    sel.update(
        {
            "selected_on": "Aalto val split (first half of each new-music part), "
            "ROC AUC (ties: log loss)",
            "thresholds": {
                r["model"]: float(r["threshold"]) for r in rows if r["kind"] == "detector"
            },
            "models": {n: str(out / f"{n}.joblib") for n in names},
        }
    )
    (out / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    md = report_md(table, pd.DataFrame(by_cfg), sel, notes)
    (out / "val_report.md").write_text(md, encoding="utf-8")
    write_run_info(
        out, cfg, "train-detectors", {"primary": sel["primary"], "second": sel["second"]}
    )
    print(md)


__all__ = ["Detector", "TrainingError", "fit_detector", "run", "select", "zero_shot_proba"]
