"""P7 listening-kit: the clips for "Does it sound the same to the human ear?" (RQ3).

Conditions (``listening.conditions``), ``clips_per_condition`` clips each, ``clip_seconds`` long:

- ``clean_musdb``: unprocessed MUSDB18 **test** excerpts.
- ``optuna_chain``: MUSDB18 test excerpts through the best chain from ``optuna-search``.
- ``chowtape_plugin``: MUSDB18 test excerpts through ``listening.plugin_preset``. If that plugin
  cannot be loaded here, the CHOWTape clips from the Aalto test split stand in, and ``key.csv``
  says so in ``origin``.
- ``akai_target`` / ``akai_input``: the real Akai tape output and its digital input, Aalto test.

Each MUSDB18 excerpt is used for one condition only, so no clip is the same music as another.
Every clip is loudness-matched (``loudness.target_lufs``), gets ``fade_ms`` fades, and is saved
under a random name; the order is shuffled. The key (condition, origin, and the search
detector's call on the clip's middle ``audio.clip_seconds``) goes to ``outputs/rq3/key.csv``,
outside the kit folder. ``listening_test.html`` plays the clips and saves the answers as a CSV
for ``listening-analyze``. Each clip is answered with one of ``listening.answers``: "real tape",
"tape-like effects" or "digital" (DECISIONS 50; the first response sheet used tape/digital only).

The clips are built once. While response sheets exist, re-running only rewrites the page for the
same clips and key, so earlier sheets still match.
"""

from __future__ import annotations

import html
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from tapefool.config import Config
from tapefool.data.aalto import MANIFEST as AALTO_MANIFEST
from tapefool.data.aalto import audio_channel, find_pairs, read_window, test_segments
from tapefool.data.musdb import load_excerpt
from tapefool.effects.chain import apply_chain
from tapefool.effects.plugin import PluginUnavailableError, apply_preset, load_preset, preset
from tapefool.embed.run import MUSDB_MANIFEST
from tapefool.io_audio import rms_dbfs, write_audio
from tapefool.loudness import normalize
from tapefool.provenance import set_global_seed, write_run_info
from tapefool.search.scoring import Scorer, rq2_detectors

log = logging.getLogger(__name__)

MUSDB_CONDITIONS = ("clean_musdb", "optuna_chain", "chowtape_plugin")
ANSWER_LABELS = {"tape": "Real tape", "effects": "Tape-like effects", "digital": "Digital"}


def fade(x: np.ndarray, sr: int, ms: float) -> np.ndarray:
    n = min(int(round(ms / 1000 * sr)), len(x) // 2)
    if n <= 0:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def raw_windows(
    path: Path,
    n: int,
    seconds: float,
    cfg: Config,
    rng: np.random.Generator,
    segments: list[tuple[float, float]] | None = None,
) -> list[np.ndarray]:
    """``n`` non-silent, non-overlapping windows at random places in one long recording."""
    sr = int(cfg.get_path("audio.base_sr"))
    frames = int(round(seconds * sr))
    silence = float(cfg.get_path("audio.silence_rms_dbfs"))
    with sf.SoundFile(str(path)) as f:
        total = int(f.frames * sr / f.samplerate)
        starts = np.arange(0, max(1, total - frames), frames)
        if segments:
            starts = np.array(
                [
                    s
                    for s in starts
                    if any(a * sr <= s and s + frames <= b * sr for a, b in segments)
                ],
                dtype=int,
            )
        rng.shuffle(starts)
        out = []
        for s in starts:
            x = read_window(f, int(s * f.samplerate / sr), frames, sr, audio_channel(cfg))
            if rms_dbfs(x) >= silence:
                out.append(x)
            if len(out) == n:
                break
    return out


def spread(
    paths: list[Path],
    n: int,
    seconds: float,
    cfg: Config,
    rng: np.random.Generator,
    segments: list[tuple[float, float]] | None = None,
):
    """``n`` windows spread as evenly as possible over several recordings."""
    if not paths:
        return []
    per = -(-n // len(paths))
    clips = [(p, x) for p in paths for x in raw_windows(p, per, seconds, cfg, rng, segments)]
    idx = rng.permutation(len(clips))[:n]
    return [clips[i] for i in idx]


def musdb_rows(cfg: Config, n_cond: int, per: int, rng: np.random.Generator) -> list[list[Any]]:
    """Disjoint MUSDB18 test excerpts for each condition, one song per clip where possible."""
    df = pd.read_parquet(cfg.path("work") / MUSDB_MANIFEST)
    df = df[df["split"] == "test"].sample(frac=1.0, random_state=int(rng.integers(2**31)))
    first = df.drop_duplicates("song")
    rest = df.drop(first.index)
    ordered = pd.concat([first, rest])
    need = n_cond * per
    if len(ordered) < need:
        raise RuntimeError(f"Need {need} MUSDB18 test excerpts, found {len(ordered)}")
    rows = list(ordered.head(need).itertuples())
    return [rows[k * per : (k + 1) * per] for k in range(n_cond)]


def build_clips(cfg: Config, rng: np.random.Generator) -> list[dict[str, Any]]:
    lc = cfg["listening"]
    sr = int(cfg.get_path("audio.base_sr"))
    seconds = float(lc["clip_seconds"])
    per = int(lc["clips_per_condition"])
    seed = int(cfg["seed"])
    conditions = list(lc["conditions"])
    clips: list[dict[str, Any]] = []

    musdb_conds = [c for c in conditions if c in MUSDB_CONDITIONS]
    groups = dict(zip(musdb_conds, musdb_rows(cfg, len(musdb_conds), per, rng), strict=True))
    stems_mode = cfg.get_path("chain.apply_mode") == "stems_then_bus"
    plugin = None
    if "chowtape_plugin" in groups:
        try:
            plugin = load_preset(preset(cfg, str(lc["plugin_preset"])))
        except (PluginUnavailableError, KeyError) as exc:
            log.warning("chowtape_plugin: %s; using Aalto CHOWTape test clips instead", exc)
    pairs = [p for p in find_pairs(cfg) if p.split == "test"]
    # Only the test window of the Test-folder recordings (aalto.split_mode: new_music); the
    # time offset of the tape output (a few hundred ms) is small next to the gap.
    t0 = test_segments(cfg, pd.read_parquet(cfg.path("work") / AALTO_MANIFEST))  # test ranges
    chain = None
    if "optuna_chain" in groups:
        best = cfg.path("outputs") / "rq2/best_chain.json"
        chain = json.loads(best.read_text(encoding="utf-8"))["chain"]

    for cond, rows in groups.items():
        if cond == "chowtape_plugin" and plugin is None:
            paths = [p.target for p in pairs if p.source == "chowtape"]
            for path, x in spread(paths, per, seconds, cfg, rng, t0):
                clips.append({"condition": cond, "origin": f"aalto:{path.parent.parent.name}",
                              "audio": x})  # fmt: skip
            continue
        for k, r in enumerate(rows):
            x = load_excerpt(r, cfg, seconds=seconds)
            if cond == "optuna_chain":
                stems = None
                if stems_mode:
                    names = list(cfg.get_path("musdb.stems"))
                    stems = [load_excerpt(r, cfg, s, seconds, normalized=False) for s in names]
                x = np.atleast_2d(apply_chain(x, sr, chain, cfg, seed + k, stems))[0]
            elif cond == "chowtape_plugin":
                x = np.atleast_2d(apply_preset(plugin, x, sr, cfg))[0]
            clips.append({"condition": cond, "origin": f"musdb:{r.excerpt_id}", "audio": x})

    for cond, role in (("akai_target", "target"), ("akai_input", "input")):
        if cond not in conditions:
            continue
        paths = [getattr(p, role) for p in pairs if p.source == "akai"]
        got = spread(paths, per, seconds, cfg, rng, t0)
        if len(got) < per:
            raise RuntimeError(f"Only {len(got)} non-silent {cond} windows in the Aalto test split")
        for path, x in got:
            clips.append({"condition": cond, "origin": f"aalto:{path.parent.parent.name}",
                          "audio": x})  # fmt: skip
    return clips


def detector_calls(cfg: Config, audio: list[np.ndarray]) -> tuple[str, np.ndarray, float]:
    """Search detector's P(tape) on the middle ``audio.clip_seconds`` of each clip."""
    name = rq2_detectors(cfg)[0]
    scorer = Scorer(cfg, name)
    sr = int(cfg.get_path("audio.base_sr"))
    n = int(round(float(cfg.get_path("audio.clip_seconds")) * sr))
    mids = []
    for x in audio:
        start = max(0, (len(x) - n) // 2)
        mids.append(np.pad(x[start : start + n], (0, max(0, n - len(x[start : start + n])))))
    return name, scorer.proba(mids), scorer.threshold


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tape listening test</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 16px;
background:#fafafa;color:#222}}
.clip{{border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0;background:#fff}}
.clip audio{{width:100%}}
.choices{{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.5rem}}
.choices label{{border:1px solid #bbb;border-radius:6px;padding:.6rem .9rem;cursor:pointer}}
.choices input{{margin-right:.4rem}}
button{{font-size:1rem;padding:.6rem 1.2rem;margin-top:1rem}}
#status{{margin-left:1rem}}
</style></head><body>
<h1>Real tape, tape-like effects or digital?</h1>
<p>Play each clip, then choose what it sounds like: <b>real tape</b> (recorded to an analog tape
machine), <b>tape-like effects</b> (digital audio processed to sound like tape) or <b>digital</b>
(plain digital audio). Listen at a comfortable, fixed volume, with headphones if you have them.
Every clip is {seconds:g} seconds and has the same loudness. When every clip has an answer, save
your answers and put the file in the <code>{responses}</code> folder.</p>
{rows}
<button id="save">Save answers (CSV)</button><span id="status"></span>
<script>
const ids = {ids};
const choices = {choices};
document.getElementById('save').onclick = () => {{
  const lines = ['clip,answer,choices'];
  let missing = 0;
  for (const id of ids) {{
    const c = document.querySelector('input[name="' + id + '"]:checked');
    if (!c) missing++;
    lines.push(id + ',' + (c ? c.value : '') + ',' + choices);
  }}
  document.getElementById('status').textContent =
    missing ? missing + ' clip(s) still need an answer.' : 'Saved.';
  if (missing) return;
  const blob = new Blob([lines.join('\\n') + '\\n'], {{type: 'text/csv'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'responses_' + new Date().toISOString().replace(/[:.]/g, '-') + '.csv';
  a.click();
}};
</script>
</body></html>
"""

ROW = """<div class="clip"><strong>Clip {n}</strong>
<audio controls preload="none" src="stimuli/{id}.wav"></audio>
<div class="choices">{options}</div></div>"""

OPTION = """<label><input type="radio" name="{id}" value="{value}">{label}</label>"""


def write_page(
    path: Path, ids: list[str], seconds: float, responses: str, answers: list[str]
) -> None:
    """Write ``listening_test.html``: one player and one radio group per clip."""
    rows = []
    for k, i in enumerate(ids):
        options = "\n".join(
            OPTION.format(id=html.escape(i), value=a, label=ANSWER_LABELS[a]) for a in answers
        )
        rows.append(ROW.format(n=k + 1, id=html.escape(i), options=options))
    page = PAGE.format(
        rows="\n".join(rows),
        ids=json.dumps(ids),
        choices=json.dumps("|".join(answers)),
        seconds=seconds,
        responses=html.escape(responses),
    )
    path.write_text(page, encoding="utf-8")


def run(cfg: Config) -> None:
    lc = cfg["listening"]
    responses = Path(str(lc["responses_dir"]))
    answers = list(lc["answers"])
    if set(answers) - set(ANSWER_LABELS):
        raise ValueError(f"listening.answers must be among {sorted(ANSWER_LABELS)}")
    kit = cfg.path("listening_kit")
    out = cfg.path("outputs") / "rq3"
    if responses.exists() and any(responses.glob("*.csv")):
        # Same clips and key as the existing sheets: only the page is rewritten.
        key = pd.read_csv(out / "key.csv").sort_values("position")
        ids = key["clip"].tolist()
        write_page(kit / "listening_test.html", ids, float(lc["clip_seconds"]),
                   str(responses), answers)  # fmt: skip
        print(f"Response sheets exist, so the {len(ids)} clips are kept; rewrote the page only.")
        return
    rng = set_global_seed(int(cfg["seed"]))
    sr = int(cfg.get_path("audio.base_sr"))
    target = float(cfg.get_path("loudness.target_lufs"))
    peak = float(cfg.get_path("loudness.max_peak_dbfs"))

    clips = build_clips(cfg, rng)
    for c in clips:
        c["audio"] = fade(normalize(c["audio"], sr, target, peak), sr, float(lc["fade_ms"]))
    order = rng.permutation(len(clips))
    clips = [clips[i] for i in order]
    ids = [f"clip_{k + 1:03d}_{rng.integers(16**6):06x}" for k in range(len(clips))]
    det, p, thr = detector_calls(cfg, [c["audio"] for c in clips])

    stim = kit / "stimuli"
    if stim.exists():
        shutil.rmtree(stim)
    stim.mkdir(parents=True)
    for i, c in zip(ids, clips, strict=True):
        write_audio(stim / f"{i}.wav", c["audio"], sr)
    write_page(kit / "listening_test.html", ids, float(lc["clip_seconds"]), str(responses),
               answers)  # fmt: skip
    responses.mkdir(parents=True, exist_ok=True)

    key = pd.DataFrame(
        {
            "clip": ids,
            "position": np.arange(1, len(ids) + 1),
            "condition": [c["condition"] for c in clips],
            "origin": [c["origin"] for c in clips],
            "detector": det,
            "detector_p_tape": p,
            "detector_tape": p >= thr,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    key.to_csv(out / "key.csv", index=False)
    write_run_info(out / "listening_kit_run", cfg, "listening-kit", {"clips": len(ids)})
    summary = key.groupby("condition").agg(
        clips=("clip", "size"), detector_tape_rate=("detector_tape", "mean")
    )
    print(f"Wrote {len(ids)} clips to {stim} and the key to {out / 'key.csv'}")
    print(summary.to_string())


__all__ = ["ANSWER_LABELS", "build_clips", "fade", "run", "write_page"]
