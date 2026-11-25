"""``cutscene doctor``: the report's rows, what counts as required, and the two flags that do more."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cutscene import doctor
from cutscene.config import explicit_config
from cutscene.errors import Unavailable
from cutscene.tools.registry import ToolContext
from cutscene.tools.table import TOOL_TABLE


@pytest.fixture
def report(tmp_path: Path) -> doctor.DoctorReport:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    return doctor.run_doctor(config)


def test_report_rows(report: doctor.DoctorReport) -> None:
    rows = {c.name: c for c in report.checks}
    for name in ("python", "ffmpeg", "Pillow", "config", "footage roots", "output root", "cache"):
        assert name in rows, name
    assert rows["python"].ok and rows["python"].required
    assert rows["Pillow"].required
    assert rows["drawtext"].ok and not rows["drawtext"].required
    assert "Pillow or Chrome" in rows["drawtext"].detail
    assert report.ok == all(c.ok for c in report.checks if c.required)
    assert set(report.tools) == {row.name for row in TOOL_TABLE}
    assert report.config["output_root"] == "out"


def test_required_ffmpeg_features_are_reported(report: doctor.DoctorReport) -> None:
    rows = {c.name: c for c in report.checks}
    if not rows["ffmpeg"].ok:
        pytest.skip("ffmpeg is not installed")
    features = rows["ffmpeg features"]
    assert features.required
    for name in ("libx264", "aac", "ffv1", "loudnorm", "ebur128", "sidechaincompress", "lut3d"):
        assert name in doctor.REQUIRED_FFMPEG
    assert "drawtext" not in doctor.REQUIRED_FFMPEG
    assert "zscale" not in doctor.REQUIRED_FFMPEG
    assert report.ffmpeg["version"]
    hdr = rows["HDR to SDR route"]
    assert not hdr.required
    assert hdr.ok == bool(report.ffmpeg["hdr_routes"])


def test_missing_output_root_is_a_required_failure(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], None, base_dir=tmp_path, env={})
    report = doctor.run_doctor(config)
    row = next(c for c in report.checks if c.name == "output root")
    assert not row.ok and row.required and "--out" in (row.fix or "")
    assert report.ok is False


def test_format_report_marks_rows(report: doctor.DoctorReport) -> None:
    text = doctor.format_report(report)
    assert text.splitlines()[0].startswith("cutscene ")
    assert "  ok   python" in text
    assert text.rstrip().splitlines()[-1].startswith(("Ready.", "1 required", "2 required"))
    failing = report.model_copy(
        update={
            "ok": False,
            "checks": [
                doctor.DoctorCheck(
                    name="ffmpeg", ok=False, required=True, detail="not found", fix="install it"
                )
            ],
        }
    )
    text = doctor.format_report(failing)
    assert "FAIL ffmpeg" in text and "fix: install it" in text
    assert "1 required item(s) missing: ffmpeg" in text


def test_find_chrome_prefers_the_configured_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "chrome"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(fake, 0o755)
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    assert doctor.find_chrome(config.model_copy(update={"chrome": str(fake)})) == str(fake)
    monkeypatch.setenv("CUTSCENE_CHROME", str(fake))
    assert doctor.find_chrome(config) == str(fake)


def test_offline_report_runs(tmp_path: Path) -> None:
    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    report = doctor.run_doctor(config, offline=True)
    assert any(c.name.startswith("speech recognition") for c in report.checks)


def test_fetch_and_ping_need_their_modules(tmp_path: Path) -> None:
    import importlib.util

    config = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    ctx = ToolContext.create(config)
    if importlib.util.find_spec("cutscene.core.transcribe") is None:
        with pytest.raises(Unavailable) as err:
            doctor.fetch_models(ctx)
        assert err.value.feature == "transcribe"
    if importlib.util.find_spec("cutscene.bench.isolation") is None:
        with pytest.raises(Unavailable) as err:
            doctor.ping(ctx)
        assert err.value.feature == "bench.isolation"


def test_install_hints_name_a_command_that_exists_for_this_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cutscene import errors

    # In a clone the extra comes from uv, kept inexact so earlier extras stay.
    monkeypatch.setattr(errors, "_in_checkout", lambda: True)
    assert errors.install_hint("asr") == "in the cutscene clone: uv sync --inexact --extra asr"
    assert errors.reinstall_hint() == "in the cutscene clone: uv sync --reinstall-package cutscene"
    # Anywhere else it is installed from the repository, since there is no PyPI release.
    monkeypatch.setattr(errors, "_in_checkout", lambda: False)
    assert errors.install_hint("otio") == (
        "pip install 'cutscene[otio] @ git+https://github.com/BryceOB13/cutscene'"
    )
    assert errors.reinstall_hint().endswith(
        "'cutscene @ git+https://github.com/BryceOB13/cutscene'"
    )
