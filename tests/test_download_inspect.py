from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
import zipfile
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np
import pytest

from tapefool.config import load_config
from tapefool.data import download as dl
from tapefool.data import inspect as insp
from tapefool.fetch import ChecksumError, download
from tapefool.io_audio import write_audio


@pytest.fixture
def http_dir(tmp_path: Path):
    served = tmp_path / "served"
    served.mkdir()
    handler = partial(SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield served, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


def test_download_resumes(http_dir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_proxy(monkeypatch)
    served, base = http_dir
    payload = bytes(range(256)) * 1000
    (served / "f.bin").write_bytes(payload)
    dest = tmp_path / "out" / "f.bin"
    dest.parent.mkdir()
    (dest.parent / "f.bin.part").write_bytes(payload[:1000])  # interrupted earlier
    download(f"{base}/f.bin", dest, chunk_bytes=4096)
    assert dest.read_bytes() == payload


def _tar_with(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    arc = tmp_path / "evil.tar"
    arc.write_bytes(_tar_with({"../escape.txt": b"x"}))
    with pytest.raises(RuntimeError, match="escapes"):
        dl.extract(arc, tmp_path / "dest")


def _wav_bytes(tmp: Path, seconds: float, sr: int = 44100, ch: int = 1) -> bytes:
    p = tmp / "tmp.wav"
    write_audio(p, np.zeros((ch, int(seconds * sr)), np.float32), sr)
    return p.read_bytes()


def test_download_verify_extract_then_inspect(
    http_dir, clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_proxy(monkeypatch)
    served, base = http_dir
    w = _wav_bytes(clean_env, 1.0)
    sub = "ReelToReel_Dataset_MiniPulse100_AKAI_7.5IPS_Maxell"
    files = {
        f"neural-tape/{sub}/Train/input_1_.wav": w,
        f"neural-tape/{sub}/Train/target_1_.wav": w,
        f"neural-tape/{sub}/Val/input_2_.wav": w,
        f"neural-tape/{sub}/Val/target_2_.wav": w,
        f"neural-tape/{sub}/Test/input_3_.wav": w,  # unpaired
        "neural-tape/ReelToReel_Dataset_Mini192kHzPulse100_AKAI_x/Train/input_9_.wav": w,
    }
    akai = _tar_with(files)
    (served / "akai.tar").write_bytes(akai)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for stem in ("mixture", "drums", "bass", "other", "vocals"):
            zf.writestr(f"train/Song A/{stem}.wav", _wav_bytes(clean_env, 2.0, ch=2))
        zf.writestr("test/Song B/mixture.wav", _wav_bytes(clean_env, 2.0, ch=2))
    (served / "musdb.zip").write_bytes(zbuf.getvalue())

    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["aalto"]["url_template"] = base + "/{file}"
    cfg["aalto"]["archives"]["akai"] = {"file": "akai.tar", "md5": hashlib.md5(akai).hexdigest()}
    cfg["musdb"]["url_template"] = base + "/{file}"
    cfg["musdb"]["archive"] = {"file": "musdb.zip", "md5": hashlib.md5(zbuf.getvalue()).hexdigest()}
    cfg["download"]["datasets"] = ["aalto_akai", "musdb"]
    monkeypatch.setattr(dl, "fill_from_zenodo", lambda cfg, archives: None)

    dl.run(cfg)
    manifest = json.loads((clean_env / "data/MANIFEST.json").read_text())
    assert set(manifest["archives"]) == {"aalto_akai", "musdb"}
    assert all(a["md5_verified"] for a in manifest["archives"].values())
    dl.run(cfg)  # second run skips everything

    insp.run(cfg)
    report = json.loads((clean_env / "outputs/data_report.json").read_text())
    rows = {(r["split"]): r for r in report["aalto"]["subsets"]}
    assert set(rows) == {"train", "val", "test"}  # 192 kHz subset excluded
    assert rows["train"]["pairs"] == 1 and rows["train"]["tape_speed_ips"] == 7.5
    assert rows["test"]["pairs"] == 0 and rows["test"]["unpaired_inputs"] == ["3"]
    assert rows["train"]["input"]["sample_rates"] == [44100]
    musdb = report["musdb"]["splits"]
    assert musdb["train"]["songs"] == 1 and musdb["train"]["songs_missing_files"] == {}
    assert musdb["test"]["songs_missing_files"] == {"Song B": ["drums", "bass", "other", "vocals"]}
    assert "| train |" in (clean_env / "outputs/data_report.md").read_text()


def test_md5_mismatch_refuses(
    http_dir, clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_proxy(monkeypatch)
    served, base = http_dir
    (served / "akai.tar").write_bytes(_tar_with({"a.txt": b"a"}))
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["aalto"]["url_template"] = base + "/{file}"
    cfg["aalto"]["archives"]["akai"] = {"file": "akai.tar", "md5": "0" * 32}
    cfg["download"]["datasets"] = ["aalto_akai"]
    monkeypatch.setattr(dl, "fill_from_zenodo", lambda cfg, archives: None)
    with pytest.raises(ChecksumError):
        dl.run(cfg)
    assert not (clean_env / "data/raw/aalto").exists()


def test_disk_check_refuses_over_cap(tmp_path: Path) -> None:
    a = dl.Archive("x", 1, "x.tar", None, "u", tmp_path / "x", size=int(60e9))
    with pytest.raises(dl.DiskSpaceError, match="max_total_gb"):
        dl.check_disk(tmp_path, [a], max_total_gb=50)


class _FlakyHandler(SimpleHTTPRequestHandler):
    """Serves PAYLOAD with Range support; the first response is cut short mid-body."""

    payload = b""
    calls = 0

    def log_message(self, *a, **k):  # noqa: D401
        pass

    def do_GET(self):  # noqa: N802
        cls = type(self)
        cls.calls += 1
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        body = cls.payload[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.calls == 1:
            self.wfile.write(body[: len(body) // 3])  # drop the connection early
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


def test_truncated_connection_is_resumed_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_proxy(monkeypatch)
    monkeypatch.setattr("time.sleep", lambda s: None)
    payload = bytes(range(256)) * 4000
    _FlakyHandler.payload, _FlakyHandler.calls = payload, 0
    server = HTTPServer(("127.0.0.1", 0), _FlakyHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "f.tar"
        download(f"http://127.0.0.1:{server.server_port}/f.tar", dest, chunk_bytes=4096)
    finally:
        server.shutdown()
    assert dest.read_bytes() == payload
    assert _FlakyHandler.calls >= 2
    assert not (tmp_path / "f.tar.part").exists()


def test_short_final_file_from_old_version_is_resumed(
    http_dir, clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_proxy(monkeypatch)
    served, base = http_dir
    akai = _tar_with({"x/a.txt": b"hello" * 1000})
    (served / "akai.tar").write_bytes(akai)
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["aalto"]["url_template"] = base + "/{file}"
    cfg["aalto"]["archives"]["akai"] = {"file": "akai.tar", "md5": hashlib.md5(akai).hexdigest()}
    cfg["download"]["datasets"] = ["aalto_akai"]

    def fake_fill(cfg, archives):
        for a in archives:
            a.size = len(akai)

    monkeypatch.setattr(dl, "fill_from_zenodo", fake_fill)
    arch = clean_env / "data/archives"
    arch.mkdir(parents=True)
    (arch / "akai.tar").write_bytes(akai[:1000])  # truncated file under the final name
    dl.run(cfg)
    assert (arch / "akai.tar").read_bytes() == akai


def test_zenodo_unreachable_stops_instead_of_guessing(
    clean_env: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tapefool.config import ConfigError

    monkeypatch.setattr("time.sleep", lambda s: None)

    def down(api, rid):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr(dl, "zenodo_files", down)
    cfg = load_config(repo_root / "configs/default.yaml", env_file=None)
    cfg["download"]["datasets"] = ["aalto_akai"]
    with pytest.raises(ConfigError, match="after 5 tries"):
        dl.run(cfg)
