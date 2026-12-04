from __future__ import annotations

import json

import pandas as pd
import pandera.errors
import pytest

from tapefool.data.schemas import LeakageError, check_no_leakage, validate_aalto, validate_musdb


def aalto_rows(split_for_pair: dict[str, str]) -> pd.DataFrame:
    rows = []
    for pair, split in split_for_pair.items():
        for source, label in (("akai_input", 0), ("akai", 1)):
            rows.append(
                dict(clip_id=f"{pair}/{source}/0", pair_id=pair, content_group=f"g_{pair}",
                     cv_group=f"g_{pair}/b0",
                     subset="MiniPulse100_AKAI_7.5IPS",
                     source=source, split=split, label=label, tape_speed_ips=7.5,
                     tape_config="7.5IPS_Maxell", start_s=0.0, path=f"x/{pair}_{source}.wav")
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_valid_aalto_manifest_passes() -> None:
    validate_aalto(aalto_rows({"s/train/1": "train", "s/val/2": "val", "s/test/3": "test"}))


def test_bad_label_fails() -> None:
    df = aalto_rows({"s/train/1": "train"})
    df.loc[0, "label"] = 1
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_aalto(df)


def test_bad_split_fails() -> None:
    df = aalto_rows({"s/train/1": "train"})
    df["split"] = "validation"
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_aalto(df)


def test_nulls_fail() -> None:
    df = aalto_rows({"s/train/1": "train"})
    df.loc[0, "path"] = None
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_aalto(df)


def test_pair_leakage_detected() -> None:
    df = aalto_rows({"s/train/1": "train"})
    df.loc[1, "split"] = "test"  # target of the same pair in another split
    with pytest.raises(LeakageError, match="s/train/1"):
        check_no_leakage(df, "pair_id")


def test_musdb_song_leakage_detected() -> None:
    df = pd.DataFrame(
        [dict(excerpt_id=f"song{i}", song="A", split=s, start_s=0.0, mixture_path="m.wav",
              stem_paths=json.dumps({"drums": "d.wav"})) for i, s in enumerate(["train", "test"])]
    )  # fmt: skip
    with pytest.raises(LeakageError):
        validate_musdb(df)


def test_content_group_leakage_detected() -> None:
    df = aalto_rows({"a/train/1": "train", "b/test/1": "test"})
    df["content_group"] = "g_same_input"  # same clean audio reused at another tape speed
    with pytest.raises(LeakageError, match="content_group"):
        validate_aalto(df)


def test_no_random_train_test_split_in_pipeline(repo_root) -> None:
    """Splits come from the dataset folders and GroupKFold, never a random row split."""
    offenders = [
        str(p) for p in (repo_root / "src").rglob("*.py") if "train_test_split" in p.read_text()
    ]
    assert offenders == []


@pytest.mark.parametrize(
    ("name", "speed", "config"),
    [
        ("ReelToReel_Dataset_MiniPulse100_AKAI_IPS[3.75]_SCOTCH", 3.75, "3.75IPS_SCOTCH"),
        ("ReelToReel_Dataset_MiniPulse100_AKAI_IPS[7.5]_MAXELL", 7.5, "7.5IPS_MAXELL"),
        ("X_AKAI_7.5IPS_Maxell", 7.5, "7.5IPS_MAXELL"),
        ("ReelToReel_Dataset_MiniPulse100_CHOWTAPE", None, "CHOWTAPE"),
    ],
)
def test_tape_speed_and_config_parsing(name, speed, config) -> None:
    from tapefool.data.layout import parse_tape_config, parse_tape_speed

    assert parse_tape_speed(name) == speed
    assert parse_tape_config(name) == config
