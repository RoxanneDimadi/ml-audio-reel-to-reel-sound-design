"""Stage registry: what each CLI stage runs, which CRISP-DM phase it belongs to, and its inputs.

Each stage checks that its inputs exist and names the stage to run first if they do not.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tapefool.config import Config


class StageInputError(RuntimeError):
    """A stage's inputs are missing."""


class StageNotImplementedError(NotImplementedError):
    """The stage is part of a later build step and has not been written yet."""


@dataclass(frozen=True)
class Stage:
    name: str
    phase: str
    target: str  # "module:function", function(cfg) -> None
    help: str
    requires: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (path template, stage)

    def check_inputs(self, cfg: Config) -> None:
        missing = []
        for template, producer in self.requires:
            path = Path(
                template.format(
                    data=cfg.path("data"),
                    cache=cfg.path("cache"),
                    outputs=cfg.path("outputs"),
                    work=cfg.path("work"),
                    embeddings=cfg.path("embeddings"),
                )
            )
            if not path.exists():
                missing.append(f"  {path}  (run `tapefool {producer}` first)")
        if missing:
            raise StageInputError(f"Stage '{self.name}' is missing inputs:\n" + "\n".join(missing))

    def load(self) -> Callable[[Config], None]:
        module, func = self.target.split(":")
        return getattr(importlib.import_module(module), func)


AALTO_MANIFEST = "{work}/manifests/aalto_clips.parquet"
MUSDB_MANIFEST = "{work}/manifests/musdb_excerpts.parquet"
SELECTION = "{outputs}/models/selection.json"
# selection.json is committed as a record; the trained detector is not, so check for it too
DETECTOR = "{outputs}/models/mel_baseline.joblib"
TRAINED = ((SELECTION, "train-detectors"), (DETECTOR, "train-detectors"))
BEST_CHAIN = "{outputs}/rq2/best_chain.json"

STAGES: tuple[Stage, ...] = (
    Stage("env-check", "P0 Environment", "tapefool.envcheck:run",
          "Check Python, packages, device, embedders, folders and disk space"),
    Stage("fetch-models", "P0 Environment", "tapefool.models:run",
          "Download pretrained weights (PANNs CNN14, LAION CLAP music) to cache/models"),
    Stage("download", "P2 Data acquisition", "tapefool.data.download:run",
          "Download the Aalto and MUSDB18-HQ archives, verify md5, extract"),
    Stage("inspect", "P2 Data understanding", "tapefool.data.inspect:run",
          "Profile both datasets; write outputs/data_report.{md,json}",
          (("{data}/MANIFEST.json", "download"),)),
    Stage("data-quality", "P2 Data understanding", "tapefool.data.quality:run",
          "Duplicates, leakage groups, missing/unpaired files, formats, bad values, class balance",
          (("{data}/MANIFEST.json", "download"),)),
    Stage("preprocess-aalto", "P3 Data preparation", "tapefool.data.aalto:run",
          "Pair, align, resample, segment, loudness-normalize and validate Aalto clips",
          (("{outputs}/content_groups.csv", "data-quality"),)),
    Stage("prepare-musdb", "P3 Data preparation", "tapefool.data.musdb:run",
          "Pick seeded MUSDB18 excerpts and validate the manifest",
          (("{data}/MANIFEST.json", "download"),)),
    Stage("embed", "P4 Modeling", "tapefool.embed.run:run",
          "Extract and cache embeddings for every clip and embedder",
          (("{cache}/models/weights.json", "fetch-models"),
           (AALTO_MANIFEST, "preprocess-aalto"),
           (MUSDB_MANIFEST, "prepare-musdb"))),
    Stage("train-detectors", "P4 Modeling", "tapefool.detect.train:run",
          "Train logistic-regression detectors; select on validation; write selection.json",
          (("{embeddings}/index.json", "embed"),)),
    Stage("eval-baseline", "P5 Evaluation", "tapefool.detect.evaluate:run",
          "One-time evaluation on the held-out half of the unseen Akai music (RQ1)",
          TRAINED),
    Stage("random-chains", "P6 Experimentation", "tapefool.search.random_chains:run",
          "Random effect chains on MUSDB18 train, XGBoost surrogate and SHAP (RQ2)",
          (*TRAINED, (MUSDB_MANIFEST, "prepare-musdb"))),
    Stage("optuna-search", "P6 Experimentation", "tapefool.search.optuna_search:run",
          "Optuna TPE search for the chain that maximizes mean P(tape) (RQ2)",
          (*TRAINED, (MUSDB_MANIFEST, "prepare-musdb"))),
    Stage("ablation", "P6 Experimentation", "tapefool.search.ablation:run",
          "Remove each effect from the best chain and measure the drop (RQ2)",
          ((BEST_CHAIN, "optuna-search"),)),
    Stage("plugin-info", "P6 Experimentation", "tapefool.effects.plugin:run_info_stage",
          "List each plugin preset's parameter names and ranges (outputs/plugins/)"),
    Stage("plugin-search", "P6 Experimentation", "tapefool.search.plugin_search:run",
          "Optional: Optuna over a plugin's own parameters on MUSDB18 train songs (RQ2)",
          (*TRAINED, (MUSDB_MANIFEST, "prepare-musdb"))),
    Stage("fool-test", "P6 Experimentation", "tapefool.fooltest.run:run",
          "Best chain and every plugin preset, once, on MUSDB18 test songs; fool rate, transfer",
          ((BEST_CHAIN, "optuna-search"),)),
    Stage("listening-kit", "P7 Human evaluation", "tapefool.listening.build_kit:run",
          "Build loudness-matched stimuli, key.csv and listening_test.html (RQ3)",
          ((BEST_CHAIN, "optuna-search"), (AALTO_MANIFEST, "preprocess-aalto"))),
    Stage("listening-analyze", "P7 Human evaluation", "tapefool.listening.analyze:run",
          "Analyze listening-test responses (RQ3)",
          (("{outputs}/rq3/key.csv", "listening-kit"),)),
    Stage("report", "P8 Reporting", "tapefool.report.build:run",
          "Assemble outputs/REPORT.md",
          (("{outputs}/rq1", "eval-baseline"),)),
)  # fmt: skip

STAGE_BY_NAME = {s.name: s for s in STAGES}
PIPELINE_ORDER = [s.name for s in STAGES if s.name != "env-check"]


def not_implemented(stage: str, build_step: str) -> StageNotImplementedError:
    return StageNotImplementedError(
        f"Stage '{stage}' is planned for {build_step} of the build order and is not written yet."
    )
