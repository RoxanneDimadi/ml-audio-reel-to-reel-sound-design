"""pandera schemas for every manifest, plus the leakage check. Validation fails fast."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

SPLITS = ["train", "val", "test"]
# akai_input = clean (label 0); the rest are tape (label 1). CHOWTape sources are evaluation-only.
SOURCES = ["akai_input", "akai", "chowtape", "chowtape_wowflutter"]

AaltoClipSchema = pa.DataFrameSchema(
    {
        "clip_id": pa.Column(str, unique=True),
        "pair_id": pa.Column(str),
        # Hash of the clean input audio: the grouping unit for splits, CV folds and bootstrap,
        # so the same source passage reused across pairs or tape speeds never straddles splits.
        "content_group": pa.Column(str),
        # content_group plus the index of its contiguous ``audio.group_block_seconds`` block: the
        # unit for GroupKFold and the block bootstrap, since one recording yields many clips.
        # A block of a passage has the same cv_group in every version (clean, Akai, CHOWTape).
        "cv_group": pa.Column(str),
        "subset": pa.Column(str),
        "source": pa.Column(str, pa.Check.isin(SOURCES)),
        "split": pa.Column(str, pa.Check.isin(SPLITS)),
        "label": pa.Column(int, pa.Check.isin([0, 1])),
        "tape_speed_ips": pa.Column(float, pa.Check.isin([3.75, 7.5]), nullable=True),
        "tape_config": pa.Column(str),
        "start_s": pa.Column(float, pa.Check.ge(0)),
        "path": pa.Column(str),
    },
    checks=[
        # Clean inputs are label 0; Akai and CHOWTape outputs are label 1.
        pa.Check(
            lambda df: ((df["source"] == "akai_input") == (df["label"] == 0)).all(),
            error="label must be 0 exactly for source == akai_input",
        ),
    ],
    strict=True,
    coerce=True,
    name="aalto_clips",
)

MusdbExcerptSchema = pa.DataFrameSchema(
    {
        "excerpt_id": pa.Column(str, unique=True),
        "song": pa.Column(str),
        "split": pa.Column(str, pa.Check.isin(["train", "test"])),
        "start_s": pa.Column(float, pa.Check.ge(0)),
        "mixture_path": pa.Column(str),
        "stem_paths": pa.Column(str),  # JSON object {stem: path}
    },
    strict=True,
    coerce=True,
    name="musdb_excerpts",
)


class LeakageError(AssertionError):
    """A grouping unit (pair or song) appears in more than one split."""


def check_no_leakage(df: pd.DataFrame, group_col: str, split_col: str = "split") -> None:
    """Fail if any value of ``group_col`` appears in more than one split."""
    n_splits = df.groupby(group_col)[split_col].nunique()
    leaked = n_splits[n_splits > 1]
    if len(leaked):
        examples = ", ".join(map(str, leaked.index[:5]))
        raise LeakageError(f"{len(leaked)} {group_col} value(s) span several splits: {examples}")


def validate_aalto(df: pd.DataFrame) -> pd.DataFrame:
    out = AaltoClipSchema.validate(df, lazy=True)
    check_no_leakage(out, "pair_id")
    check_no_leakage(out, "content_group")
    return out


def validate_musdb(df: pd.DataFrame) -> pd.DataFrame:
    out = MusdbExcerptSchema.validate(df, lazy=True)
    check_no_leakage(out, "song")
    return out
