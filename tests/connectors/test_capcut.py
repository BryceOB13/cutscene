"""Tests for the CapCut connector (module C3): the handoff, the experimental draft writer and read_draft.

The draft fixtures are written by these tests from the field layout a CapCut
draft file shows (``materials`` with ``videos``, ``audios``, ``texts`` and
``speeds``; ``tracks`` with ``segments`` that carry ``material_id``,
``source_timerange`` and ``target_timerange`` in microseconds, ``speed``,
``volume`` and ``extra_material_refs``; ``platform`` and
``last_modified_platform`` with ``app_version`` and ``os``). No CapCut file is
committed. The verified-version table ships empty, so tests that exercise the
writer add a row for the fixture's version with ``monkeypatch``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
import zipfile
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import cutscene.connectors as connectors_pkg
from cutscene.config import Config, data_dir
from cutscene.connectors import capcut
from cutscene.connectors._plan import fidelity_index, fidelity_parts
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.errors import InvalidInput, NotFound, Refused
from cutscene.safefs import WriteLog
from cutscene.schemas.export import ExportRequest, ExportResult

US = 1_000_000

pytestmark = pytest.mark.needs_ffmpeg


# ---------------------------------------------------------------- helpers


def example(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (data_dir("examples") / "edl" / f"{name}.json").read_text(encoding="utf-8")
    )
    return data


def make_request(
    config: Config,
    edit: str | dict[str, Any],
    *,
    options: dict[str, Any] | None = None,
    name: str | None = None,
    overwrite: bool = False,
) -> ExportRequest:
    from cutscene.core.probe import media_for_edl
    from cutscene.packs.load import pack_for

    data = example(edit) if isinstance(edit, str) else edit
    doc = e.load_edl(data)
    pack = pack_for(doc, config)
    media = media_for_edl(doc, config, pack)
    assert config.output_root is not None
    out = config.output_root / "export"
    out.mkdir(parents=True, exist_ok=True)
    return ExportRequest(
        edl=doc,
        target="capcut",
        out_dir=out,
        config=config,
        media=media,
        name=name or (edit if isinstance(edit, str) else "edit"),
        pack=pack,
        overwrite=overwrite,
        options=options or {},
    )


def assert_every_part_once(result: ExportResult, doc: e.Edl) -> None:
    index = fidelity_index(result.fidelity)
    for part in fidelity_parts(doc):
        assert len(index.get(part, [])) == 1, (part, index.get(part))


def _fmt_srt(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_srt_time(text: str) -> float:
    hms, ms = text.strip().split(",")
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms) / 1000


@pytest.fixture
def srt_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """C1's SRT module when it is present, else a small stand-in with the same two functions."""
    try:
        import cutscene.connectors.srt as real

        if hasattr(real, "cues_to_srt") and hasattr(real, "parse_srt"):
            return real
    except ImportError:
        pass
    fake = types.ModuleType("cutscene.connectors.srt")

    def cues_to_srt(cues: Sequence[e.Cue]) -> str:
        return "".join(
            f"{i}\n{_fmt_srt(c.from_)} --> {_fmt_srt(c.to)}\n{c.text}\n\n"
            for i, c in enumerate(cues, 1)
        )

    def parse_srt(text: str) -> list[e.Cue]:
        cues = []
        for block in text.strip().split("\n\n"):
            lines = block.splitlines()
            start, end = lines[1].split(" --> ")
            cues.append(
                e.Cue.model_validate(
                    {
                        "from": _parse_srt_time(start),
                        "to": _parse_srt_time(end),
                        "text": "\n".join(lines[2:]),
                    }
                )
            )
        return cues

    fake.cues_to_srt = cues_to_srt  # type: ignore[attr-defined]
    fake.parse_srt = parse_srt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutscene.connectors.srt", fake)
    monkeypatch.setattr(connectors_pkg, "srt", fake, raising=False)
    return fake


@pytest.fixture
def fake_render(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Replace M5's render_segment_files with one that writes small lavfi files of the planned length."""

    def install(*, wrong: str | None = None) -> None:
        import cutscene.core.render as render

        def fake(
            edl: e.Edl,
            out_dir: Path,
            *,
            config: Config,
            rendition: str | None = None,
            pack: object = None,
            log: WriteLog | None = None,
        ) -> list[Path]:
            lay = e.layout(edl)
            fps = lay.fps
            written = []
            for span in lay.spans:
                if span.frames <= 0:
                    continue
                frames = span.frames + (6 if span.id == wrong else 0)
                path = Path(out_dir) / f"{span.index + 1:02d}_{span.id}.mp4"
                seconds = float(Fraction(frames) / fps)
                ff.run_ffmpeg(
                    [
                        "-f",
                        "lavfi",
                        "-i",
                        f"testsrc=size=64x64:rate={e.format_fps(fps)}",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=48000:cl=stereo",
                        "-frames:v",
                        str(frames),
                        "-t",
                        f"{seconds:.6f}",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-y",
                        str(path),
                    ]
                )
                if log is not None:
                    log.record(path, os.lstat(path))
                written.append(path)
            return written

        monkeypatch.setattr(render, "render_segment_files", fake)

    return install


def _content(text: str) -> str:
    return json.dumps(
        {
            "text": text,
            "styles": [
                {
                    "range": [0, len(text)],
                    "size": 8.0,
                    "fill": {"content": {"solid": {"color": [1, 1, 1]}}},
                }
            ],
        }
    )


def draft_doc(
    *,
    clips: Sequence[dict[str, Any]],
    texts: Sequence[tuple[str, tuple[int, int]]] = (),
    audios: Sequence[tuple[str, tuple[int, int], tuple[int, int]]] = (),
    fps: float = 30.0,
    app_version: str = "5.9.0",
    os_name: str = "mac",
    duration: int | None = None,
) -> dict[str, Any]:
    """A draft timeline in the published field layout.

    ``clips`` entries: ``path``, ``tgt`` (start, duration), optional ``src``
    (start, duration), ``speed``, ``photo`` and ``track`` (0 is the main
    track). Every video segment refers to a speed material and a canvas
    material, as drafts do.
    """
    videos, speeds, canvases, text_mats, audio_mats = [], [], [], [], []
    tracks: dict[tuple[str, int], list[dict[str, Any]]] = {}
    end = 0
    for i, clip in enumerate(clips):
        mid, sid, cid = f"VID{i}", f"SPD{i}", f"CNV{i}"
        videos.append(
            {
                "id": mid,
                "type": "photo" if clip.get("photo") else "video",
                "path": clip["path"],
                "duration": PHOTO if clip.get("photo") else 60 * US,
                "width": 1920,
                "height": 1080,
                "material_name": Path(clip["path"]).name,
                "local_material_id": f"local{i}",
                "has_audio": True,
                "crop": {
                    "upper_left_x": 0.1,
                    "upper_left_y": 0.0,
                    "upper_right_x": 0.9,
                    "upper_right_y": 0.0,
                    "lower_left_x": 0.1,
                    "lower_left_y": 1.0,
                    "lower_right_x": 0.9,
                    "lower_right_y": 1.0,
                },
            }
        )
        speed = float(clip.get("speed", 1.0))
        speeds.append({"id": sid, "type": "speed", "mode": 0, "speed": speed, "curve_speed": None})
        canvases.append({"id": cid, "type": "canvas_color", "color": "", "blur": 0.0})
        tgt = clip["tgt"]
        src = clip.get("src", (0, round(tgt[1] * speed)))
        tracks.setdefault(("video", clip.get("track", 0)), []).append(
            {
                "id": f"SEG{i}",
                "material_id": mid,
                "source_timerange": {"start": src[0], "duration": src[1]},
                "target_timerange": {"start": tgt[0], "duration": tgt[1]},
                "speed": speed,
                "volume": 1.0,
                "visible": True,
                "extra_material_refs": [sid, cid],
                "clip": {
                    "alpha": 0.8,
                    "rotation": 5.0,
                    "scale": {"x": 1.2, "y": 1.2},
                    "transform": {"x": 0.1, "y": 0.0},
                    "flip": {"horizontal": False, "vertical": False},
                },
                "common_keyframes": [{"id": "K1"}],
            }
        )
        end = max(end, tgt[0] + tgt[1])
    for i, (text, tgt) in enumerate(texts):
        text_mats.append({"id": f"TXT{i}", "type": "text", "content": _content(text)})
        tracks.setdefault(("text", 0), []).append(
            {
                "id": f"TSEG{i}",
                "material_id": f"TXT{i}",
                "source_timerange": None,
                "target_timerange": {"start": tgt[0], "duration": tgt[1]},
                "extra_material_refs": [],
                "clip": {
                    "alpha": 1.0,
                    "scale": {"x": 1.0, "y": 1.0},
                    "transform": {"x": 0.0, "y": -0.7},
                },
            }
        )
        end = max(end, tgt[0] + tgt[1])
    for i, (path, src, tgt) in enumerate(audios):
        audio_mats.append(
            {
                "id": f"AUD{i}",
                "type": "extract_music",
                "path": path,
                "duration": 60 * US,
                "name": Path(path).name,
            }
        )
        tracks.setdefault(("audio", 0), []).append(
            {
                "id": f"ASEG{i}",
                "material_id": f"AUD{i}",
                "source_timerange": {"start": src[0], "duration": src[1]},
                "target_timerange": {"start": tgt[0], "duration": tgt[1]},
                "speed": 1.0,
                "volume": 0.5,
                "extra_material_refs": [],
            }
        )
        end = max(end, tgt[0] + tgt[1])
    return {
        "id": "DRAFT0",
        "name": "fixture",
        "duration": duration if duration is not None else end,
        "fps": fps,
        "version": 360000,
        "new_version": "110.0.0",
        "canvas_config": {"width": 1080, "height": 1920, "ratio": "original"},
        "platform": {"app_version": app_version, "os": os_name, "app_id": 359289},
        "last_modified_platform": {"app_version": app_version, "os": os_name, "app_id": 359289},
        "materials": {
            "videos": videos,
            "speeds": speeds,
            "canvases": canvases,
            "texts": text_mats,
            "audios": audio_mats,
            "effects": [],
        },
        "tracks": [
            {"id": f"TRK_{kind}_{lane}", "type": kind, "attribute": 0, "flag": 0, "segments": segs}
            for (kind, lane), segs in sorted(
                tracks.items(), key=lambda kv: ("vta".index(kv[0][0][0]), kv[0][1])
            )
        ],
    }


PHOTO = 10_800_000_000


def write_draft(
    folder: Path,
    doc: dict[str, Any],
    *,
    files: Sequence[str] = ("draft_content.json", "draft_meta_info.json"),
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, separators=(",", ":"))
    for name in files:
        if name == "draft_meta_info.json":
            meta = {
                "draft_fold_path": str(folder),
                "draft_name": folder.name,
                "draft_id": "META0",
                "tm_duration": doc["duration"],
                "draft_cover": "draft_cover.jpg",
            }
            (folder / name).write_text(json.dumps(meta), encoding="utf-8")
        else:
            (folder / name).write_text(payload, encoding="utf-8")
    (folder / "draft_cover.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (folder / "Resources").mkdir(exist_ok=True)
    (folder / "Resources" / "note.json").write_text("{}", encoding="utf-8")
    return folder


def template_folder(
    config: Config, synth_root: Path, *, text: bool = True, audio: bool = True, **kw: Any
) -> Path:
    assert config.output_root is not None
    doc = draft_doc(
        clips=[{"path": str(synth_root / "clips" / "talk.mp4"), "tgt": (0, 2 * US)}],
        texts=[("Template text", (0, 2 * US))] if text else (),
        audios=[(str(synth_root / "audio" / "music.wav"), (0, 2 * US), (0, 2 * US))]
        if audio
        else (),
        **kw,
    )
    return write_draft(config.output_root / "templates" / "tpl", doc)


def tree_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture
def verified(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    def add(
        version: str = "5.9.0",
        platform: str = "mac",
        files: Sequence[str] = ("draft_content.json", "draft_meta_info.json"),
    ) -> None:
        row = capcut.VerifiedCapcut(
            version, platform, tuple(sorted(files)), "test row, not a recorded import"
        )
        monkeypatch.setattr(capcut, "VERIFIED_VERSIONS", (row,))

    monkeypatch.setattr(capcut, "_capcut_running", lambda: False)
    yield add


# ---------------------------------------------------------------- handoff


def test_handoff_of_talking_head_matches_the_plan(
    tool_config: Config, srt_module: types.ModuleType
) -> None:
    request = make_request(tool_config, "talking_head")
    planned = capcut.planned_files(request)
    result = capcut.export(request)
    lay = e.layout(request.edl)
    dest = request.out_dir / "capcut"

    segment_files = sorted(dest.glob("*.mp4"))
    assert [p.name for p in segment_files] == [f"{s.index + 1:02d}_{s.id}.mp4" for s in lay.spans]
    from cutscene.core.probe import probe_file

    fps = lay.fps
    for path, span in zip(segment_files, lay.spans, strict=True):
        info = probe_file(path)
        assert info.duration_s is not None
        assert abs(info.duration_s - float(Fraction(span.frames) / fps)) <= float(1 / fps) + 1e-6
        assert abs(ff.count_frames(path) - span.frames) <= 1

    srt = dest / "captions.srt"
    assert srt.exists()
    cues = srt_module.parse_srt(srt.read_text(encoding="utf-8"))
    assert [c.text for c in cues] == [c.text for c in request.edl.captions.cues]  # type: ignore[union-attr]

    cutlist = json.loads((dest / "cutlist.json").read_text(encoding="utf-8"))
    assert [f["file"] for f in cutlist["files"]] == [p.name for p in segment_files]
    assert [f["frames"] for f in cutlist["files"]] == [s.frames for s in lay.spans]
    assert cutlist["frames"] == lay.total_frames
    assert cutlist["audio"][0]["bus"] == "music"
    assert [t["into"] for t in cutlist["transitions"]] == ["v5"]
    assert "README.txt" in {p.name for p in dest.iterdir()}

    assert result.round_trip.ok is True, result.round_trip.detail
    assert sorted(Path(f.path).name for f in result.files) == sorted(p.name for p in planned)
    assert all(len(f.sha256) == 64 for f in result.files)
    assert_every_part_once(result, request.edl)
    joined = " ".join(result.fidelity.kept)
    assert "segments v1, v2, v3, v4, v5" in joined
    assert any(line.startswith("transitions into v5") for line in result.fidelity.dropped)
    assert result.notes[0] == (
        "Put the 5 mp4 files on the main track in numeric order; README.txt lists the rest."
    )


def test_handoff_refuses_existing_files_without_overwrite(
    tool_config: Config, srt_module: types.ModuleType
) -> None:
    request = make_request(tool_config, "talking_head")
    dest = request.out_dir / "capcut"
    dest.mkdir(parents=True)
    (dest / "01_v1.mp4").write_bytes(b"old")
    with pytest.raises(Refused) as caught:
        capcut.export(request)
    assert caught.value.code == "exists"
    assert (dest / "01_v1.mp4").read_bytes() == b"old"


def test_handoff_fidelity_covers_every_part_of_the_pack_edit(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    fake_render()
    request = make_request(tool_config, "talking_head_pack")
    result = capcut.export(request)
    assert result.round_trip.ok is True, result.round_trip.detail
    assert_every_part_once(result, request.edl)
    # Everything the user places by hand shares one explanation, so a tool result folds it into one line.
    by_hand = [line for line in result.fidelity.dropped if line.endswith(capcut._BY_HAND)]
    heads = [line.split(": ", 1)[0] for line in by_hand]
    assert heads == [
        "transitions into v5",
        "overlays logo, broll, name",
        "audio ambience, music, sfx",
    ]
    from cutscene.connectors._plan import merge_lines

    merged = [
        line for line in merge_lines(result.fidelity.dropped) if line.endswith(capcut._BY_HAND)
    ]
    assert len(merged) == 1


def test_handoff_readback_catches_a_wrong_segment_length(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    fake_render(wrong="v3")
    result = capcut.export(make_request(tool_config, "talking_head"))
    assert result.round_trip.ok is False
    assert "03_v3.mp4" in result.round_trip.detail


def test_handoff_readback_does_not_read_captions_swapped_for_an_outside_link(
    tool_config: Config,
    srt_module: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """captions.srt replaced by a link after the write is read through the roots, so it is refused."""
    import cutscene.core.probe as probe_module

    outside = tmp_path / "outside" / "secret.srt"
    outside.parent.mkdir(parents=True)
    outside.write_text("1\n00:00:00,000 --> 00:00:01,000\nsecret outside text\n", "utf-8")
    real_probe = probe_module.probe_file
    swapped: list[Path] = []

    def swap_then_probe(path: Any, *args: Any, **kwargs: Any) -> Any:
        srt = Path(path).parent / "captions.srt"
        if not swapped and srt.exists():
            moved = srt.with_name("moved.srt")
            os.replace(srt, moved)
            os.symlink(outside, srt)
            swapped.append(moved)
        return real_probe(path, *args, **kwargs)

    monkeypatch.setattr(probe_module, "probe_file", swap_then_probe)
    reads: list[str] = []
    real_parse = srt_module.parse_srt
    monkeypatch.setattr(
        srt_module, "parse_srt", lambda text: reads.append(text) or real_parse(text)
    )
    with pytest.raises(Refused):
        capcut.export(make_request(tool_config, "talking_head"))
    assert swapped, "the readback never probed a segment"
    assert not any("secret outside text" in text for text in reads)


def test_handoff_with_a_named_rendition_and_stale_files(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    fake_render()
    earlier = example("talking_head")
    earlier["video"] = [*earlier["video"], {**earlier["video"][0], "id": "v9"}]
    capcut.export(make_request(tool_config, earlier, overwrite=True))
    request = make_request(
        tool_config, "talking_head", options={"rendition": "4x5"}, overwrite=True
    )
    dest = request.out_dir / "capcut"
    stale = sorted(p.name for p in dest.glob("06_v9.mp4"))
    assert stale == ["06_v9.mp4"]
    (dest / "09_mine.mp4").write_bytes(b"a person's own file")
    result = capcut.export(request)
    # The earlier handoff's extra segment goes; a file no export wrote stays.
    assert not (dest / "06_v9.mp4").exists()
    assert (dest / "09_mine.mp4").read_bytes() == b"a person's own file"
    assert any("renditions 4x5" in line for line in result.fidelity.kept)
    assert any("renditions 9x16" in line for line in result.fidelity.dropped)


def test_handoff_without_captions_removes_an_earlier_caption_file(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    fake_render()
    capcut.export(make_request(tool_config, "talking_head", overwrite=True))
    request = make_request(tool_config, "lineup", overwrite=True)
    dest = request.out_dir / "capcut"
    assert (dest / "captions.srt").exists()
    result = capcut.export(request)
    assert result.round_trip.ok is True, result.round_trip.detail
    assert not (dest / "captions.srt").exists()
    assert "captions.srt" not in {Path(f.path).name for f in result.files}


def test_handoff_with_overwrite_never_deletes_a_file_no_export_wrote(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    """A person's own numbered clip and captions in the handoff folder survive an overwrite."""
    fake_render()
    request = make_request(tool_config, "lineup", overwrite=True)
    dest = request.out_dir / "capcut"
    dest.mkdir(parents=True)
    (dest / "07_mine.mp4").write_bytes(b"mine")
    (dest / "captions.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nmine\n\n", "utf-8")
    capcut.export(request)
    capcut.export(request)
    assert (dest / "07_mine.mp4").read_bytes() == b"mine"
    assert "mine" in (dest / "captions.srt").read_text("utf-8")


def test_a_forged_handoff_manifest_deletes_nothing(
    tool_config: Config, srt_module: types.ModuleType, fake_render: Callable[..., None]
) -> None:
    """A manifest someone wrote by hand, listing a person's file with its real inode, is not trusted."""
    fake_render()
    request = make_request(tool_config, "lineup", overwrite=True)
    dest = request.out_dir / "capcut"
    dest.mkdir(parents=True)
    mine = dest / "07_mine.mp4"
    mine.write_bytes(b"mine")
    st = mine.stat()
    forged = {
        "schema": "cutscene.written/1",
        "files": [
            {
                "path": "07_mine.mp4",
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ino": st.st_ino,
            }
        ],
    }
    (dest / ".cutscene-written.json").write_text(json.dumps(forged), "utf-8")
    capcut.export(request)
    assert mine.read_bytes() == b"mine"


def test_options_are_checked(tool_config: Config) -> None:
    with pytest.raises(InvalidInput) as caught:
        capcut.planned_files(
            make_request(tool_config, "talking_head", options={"experimantal": True})
        )
    assert "experimantal" in caught.value.message
    with pytest.raises(InvalidInput):
        capcut.planned_files(make_request(tool_config, "talking_head", options={"mode": "project"}))
    with pytest.raises(InvalidInput) as bad:
        capcut.planned_files(
            make_request(tool_config, "talking_head", options={"rendition": "1x1"})
        )
    assert bad.value.fix is not None and "9x16" in bad.value.fix


# ---------------------------------------------------------------- draft mode refusals


def test_draft_mode_without_the_flag_is_refused(tool_config: Config, synth_set: Any) -> None:
    template = template_folder(tool_config, synth_set.root)
    request = make_request(
        tool_config, "talking_head", options={"mode": "draft", "template": str(template)}
    )
    for call in (capcut.planned_files, capcut.export):
        with pytest.raises(Refused) as caught:
            call(request)
        assert caught.value.code == "capcut_experimental"
    assert not (request.out_dir / "talking_head_capcut").exists()


def test_draft_mode_with_an_unknown_version_names_the_verified_ones(
    tool_config: Config, synth_set: Any, verified: Callable[..., None]
) -> None:
    template = template_folder(tool_config, synth_set.root, app_version="9.9.9")
    options = {"mode": "draft", "experimental": True, "template": str(template)}

    with pytest.raises(Refused) as shipped:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert shipped.value.code == "capcut_version_unverified"

    verified("5.9.0", "mac")
    with pytest.raises(Refused) as caught:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert caught.value.code == "capcut_version_unverified"
    assert "9.9.9" in caught.value.message
    assert "5.9.0 on mac" in caught.value.message
    assert caught.value.fix is not None and "handoff" in caught.value.fix
    assert not (tool_config.output_root / "export" / "talking_head_capcut").exists()  # type: ignore[operator]


def test_the_shipped_table_refuses_and_says_none_are_verified(
    tool_config: Config, synth_set: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capcut, "_capcut_running", lambda: False)
    monkeypatch.setattr(capcut, "VERIFIED_VERSIONS", ())
    template = template_folder(tool_config, synth_set.root)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    with pytest.raises(Refused) as caught:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert caught.value.code == "capcut_version_unverified"
    assert "none yet" in caught.value.message


def test_verified_rows_are_well_formed() -> None:
    for row in capcut.VERIFIED_VERSIONS:
        assert row.platform in ("mac", "windows")
        assert row.layout_files == tuple(sorted(row.layout_files))
        assert set(row.layout_files) <= set(capcut.LAYOUT_FILES)
        assert row.recorded.startswith("docs/interop.md")


def test_a_locked_draft_or_a_running_capcut_is_refused(
    tool_config: Config,
    synth_set: Any,
    verified: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verified()
    template = template_folder(tool_config, synth_set.root)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    (template / ".locked").write_text("", encoding="utf-8")
    with pytest.raises(Refused) as locked:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert locked.value.code == "capcut_busy"
    (template / ".locked").unlink()

    monkeypatch.setattr(capcut, "_capcut_running", lambda: True)
    with pytest.raises(Refused) as running:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert running.value.code == "capcut_busy"


def test_an_encrypted_template_is_refused(
    tool_config: Config, synth_set: Any, verified: Callable[..., None]
) -> None:
    verified()
    template = template_folder(tool_config, synth_set.root)
    (template / "draft_content.json").write_bytes(bytes(range(256)) * 4)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    with pytest.raises(Refused) as caught:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert caught.value.code == "capcut_version_unverified"
    assert "not plain JSON" in caught.value.message


def test_a_template_without_a_clip_is_refused(
    tool_config: Config, synth_set: Any, verified: Callable[..., None]
) -> None:
    verified()
    assert tool_config.output_root is not None
    doc = draft_doc(clips=[], texts=[("only text", (0, US))])
    template = write_draft(tool_config.output_root / "templates" / "empty", doc)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    with pytest.raises(InvalidInput) as caught:
        capcut.export(make_request(tool_config, "talking_head", options=options))
    assert caught.value.code == "capcut_template_empty"


# ---------------------------------------------------------------- draft mode writes


def test_draft_mode_writes_a_draft_that_reads_back(
    tool_config: Config, synth_set: Any, verified: Callable[..., None]
) -> None:
    verified()
    template = template_folder(tool_config, synth_set.root)
    before = tree_digest(template)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    request = make_request(tool_config, "talking_head", options=options)
    planned = capcut.planned_files(request)
    result = capcut.export(request)

    assert result.round_trip.ok is True, result.round_trip.detail
    assert tree_digest(template) == before
    dest = request.out_dir / "talking_head_capcut"
    backup = request.out_dir / "talking_head_capcut_template.zip"
    # The signed manifest beside the draft lists what this export wrote; it is not a draft file.
    written = [p for p in dest.rglob("*") if p.is_file() and p.name != ".cutscene-written.json"]
    assert sorted(planned) == sorted([*written, backup])
    # The timeline, the meta file and the backup lead the list, so a capped tool result shows them.
    assert [Path(f.path).name for f in result.files][:3] == [
        "draft_content.json",
        "draft_meta_info.json",
        "talking_head_capcut_template.zip",
    ]
    assert "the template is unchanged, the .zip is its backup" in result.notes[0]
    with zipfile.ZipFile(backup) as archive:
        names = set(archive.namelist())
    assert "tpl/draft_content.json" in names and "tpl/Resources/note.json" in names

    doc = json.loads((dest / "draft_content.json").read_text(encoding="utf-8"))
    lay = e.layout(request.edl)
    fps = lay.fps
    main = doc["tracks"][0]
    assert main["type"] == "video" and len(main["segments"]) == 4
    materials = {m["id"]: m for items in doc["materials"].values() for m in items}
    for seg, span in zip(main["segments"], lay.spans, strict=False):
        assert seg["target_timerange"]["start"] == round(Fraction(span.start_frame) * US / fps)
        mat = materials[seg["material_id"]]
        assert mat["path"].endswith("talk.mp4")
        assert mat["crop"]["upper_left_x"] == 0.0
        assert mat["local_material_id"] == ""
        assert seg["clip"]["scale"] == {"x": 1.0, "y": 1.0}
        assert seg["common_keyframes"] == []
        assert all(ref in materials for ref in seg["extra_material_refs"])
    ids = [m["id"] for items in doc["materials"].values() for m in items]
    assert len(ids) == len(set(ids))
    assert "VID0" not in materials and "CNV0" not in materials
    kinds = [t["type"] for t in doc["tracks"]]
    assert kinds.count("video") == 2  # the storyline and the cutaway
    texts = [
        capcut._text_of(materials[s["material_id"]]["content"])
        for t in doc["tracks"]
        if t["type"] == "text"
        for s in t["segments"]
    ]
    assert texts[:4] == [c.text for c in request.edl.captions.cues]  # type: ignore[union-attr]
    assert "Every frame has a receipt.\ncutscene" in texts and "Test speaker" in texts
    audio = [s for t in doc["tracks"] if t["type"] == "audio" for s in t["segments"]]
    assert len(audio) == 1 and abs(audio[0]["volume"] - 10 ** (-6 / 20)) < 1e-6
    assert audio[0]["source_timerange"]["start"] == 100_000
    meta = json.loads((dest / "draft_meta_info.json").read_text(encoding="utf-8"))
    assert meta["draft_name"] == "talking_head_capcut" and meta["tm_duration"] == doc["duration"]
    assert result.app_versions == {"capcut": "5.9.0", "capcut_platform": "mac"}

    back = capcut.read_draft(dest, config=tool_config)
    back_lay = e.layout(back)
    assert len(back.video) == 5 and isinstance(back.video[4], e.CardSegment)
    for got, span in zip(back_lay.spans, lay.spans, strict=True):
        assert (
            abs(got.start_frame - span.start_frame) <= 1
            and abs(got.end_frame - span.end_frame) <= 1
        )
    for got_seg, want in zip(back.video[:4], request.edl.video[:4], strict=True):
        assert isinstance(got_seg, e.ClipSegment) and isinstance(want, e.ClipSegment)
        assert abs(got_seg.in_ - want.in_) <= 1 / 30 and abs(got_seg.out - want.out) <= 1 / 30

    assert_every_part_once(result, request.edl)
    assert any(line.startswith("crops on") for line in result.fidelity.dropped)
    assert any(line.startswith("segments v5") for line in result.fidelity.approximated)
    not_written = [
        line.split(": ", 1)[0]
        for line in result.fidelity.dropped
        if line.endswith(capcut._DRAFT_NOT_WRITTEN)
    ]
    assert [h.split(" ", 1)[0] for h in not_written] == [
        "crops",
        "zoom",
        "looks",
        "transitions",
        "audio",
    ]

    first = (dest / "draft_content.json").read_bytes()
    again = capcut.export(
        make_request(tool_config, "talking_head", options=options, overwrite=True)
    )
    assert again.round_trip.ok is True
    assert (dest / "draft_content.json").read_bytes() == first


def test_draft_mode_splits_a_ramp_and_writes_every_timeline_file(
    tool_config: Config, synth_set: Any, verified: Callable[..., None]
) -> None:
    files = ("draft_info.json", "draft_meta_info.json", "template-2.tmp")
    verified(files=files)
    assert tool_config.output_root is not None
    doc = draft_doc(clips=[{"path": str(synth_set.root / "clips" / "wide.mp4"), "tgt": (0, US)}])
    template = write_draft(tool_config.output_root / "templates" / "info", doc, files=files)
    options = {"mode": "draft", "experimental": True, "template": str(template)}
    request = make_request(tool_config, "ramp", options=options)
    result = capcut.export(request)
    assert result.round_trip.ok is True, result.round_trip.detail
    dest = request.out_dir / "ramp_capcut"
    info = (dest / "draft_info.json").read_bytes()
    assert (dest / "template-2.tmp").read_bytes() == info
    assert not (dest / "draft_content.json").exists()
    main = json.loads(info)["tracks"][0]["segments"]
    assert len(main) > len(request.edl.video)
    speeds = {round(s["speed"], 3) for s in main}
    assert 0.25 in speeds and 1.0 in speeds
    assert any(line.startswith("speed on r1, r2") for line in result.fidelity.approximated)
    assert any(line.startswith("speed on r3") for line in result.fidelity.kept)
    assert_every_part_once(result, request.edl)
    # The template has no text or audio, so the music is dropped and no audio track is written.
    dropped_audio = [
        line.split(": ", 1)[0] for line in result.fidelity.dropped if line.startswith("audio ")
    ]
    assert any("music" in head and "voice" in head for head in dropped_audio)
    total = sum(s["target_timerange"]["duration"] for s in main)
    assert (
        abs(
            total
            - round(Fraction(e.layout(request.edl).total_frames) * US / e.layout(request.edl).fps)
        )
        <= 1
    )


# ---------------------------------------------------------------- read_draft


def test_read_draft_returns_the_right_ranges(tool_config: Config, synth_set: Any) -> None:
    assert tool_config.output_root is not None
    talk = str(synth_set.root / "clips" / "talk.mp4")
    wide = str(synth_set.root / "clips" / "wide.mp4")
    photo = str(synth_set.root / "photos" / "photo_landscape.jpg")
    doc = draft_doc(
        clips=[
            {"path": talk, "src": (267_000, 1_033_000), "tgt": (0, 1_033_000)},
            {
                "path": wide,
                "src": (500_000, 2_000_000),
                "tgt": (1_033_000, 1_000_000),
                "speed": 2.0,
            },
            {"path": photo, "photo": True, "src": (0, 800_000), "tgt": (2_533_000, 800_000)},
            {"path": talk, "src": (3_000_000, 500_000), "tgt": (3_333_000, 500_000)},
            {"path": wide, "src": (0, 400_000), "tgt": (0, 400_000), "track": 1},
        ],
        texts=[("first line", (0, 900_000)), ("second line", (1_000_000, 800_000))],
        fps=29.97002997,
    )
    folder = write_draft(tool_config.output_root / "drafts" / "read", doc)
    back = capcut.read_draft(folder, config=tool_config)

    assert back.timeline.fps == "30000/1001"
    assert (back.timeline.width, back.timeline.height) == (1080, 1920)
    kinds = [s.kind for s in back.video]
    assert kinds == ["clip", "clip", "card", "still", "clip"]
    first, second, gap, still, last = back.video
    assert isinstance(first, e.ClipSegment) and (first.in_, first.out) == (0.267, 1.3)
    assert isinstance(second, e.ClipSegment) and (second.in_, second.out, second.speed) == (
        0.5,
        2.5,
        2.0,
    )
    assert isinstance(gap, e.CardSegment) and gap.duration == 0.5
    assert isinstance(still, e.StillSegment) and still.duration == 0.8
    assert isinstance(last, e.ClipSegment) and (last.in_, last.out) == (3.0, 3.5)
    assert first.source == last.source and back.sources[first.source].path == talk
    assert back.captions is not None and [c.text for c in back.captions.cues] == [
        "first line",
        "second line",
    ]
    lay = e.layout(back)
    assert abs(lay.duration_s - 3.833) < 0.04


def test_read_draft_reads_draft_info_and_reports_bad_drafts(
    tool_config: Config, synth_set: Any
) -> None:
    assert tool_config.output_root is not None
    talk = str(synth_set.root / "clips" / "talk.mp4")
    doc = draft_doc(clips=[{"path": talk, "src": (1_000_000, 2_000_000), "tgt": (0, 2_000_000)}])
    info = write_draft(tool_config.output_root / "drafts" / "info", doc, files=("draft_info.json",))
    back = capcut.read_draft(info, config=tool_config)
    seg = back.video[0]
    assert isinstance(seg, e.ClipSegment) and (seg.in_, seg.out) == (1.0, 3.0)
    assert capcut.read_draft(info / "draft_info.json", config=tool_config).video[0] == seg

    locked = tool_config.output_root / "drafts" / "encrypted"
    locked.mkdir(parents=True)
    (locked / "draft_content.json").write_bytes(b"\x00\x93binary")
    with pytest.raises(InvalidInput) as caught:
        capcut.read_draft(locked, config=tool_config)
    assert caught.value.code == "capcut_draft_unreadable"

    broken = draft_doc(clips=[{"path": talk, "tgt": (0, US)}])
    broken["materials"]["videos"] = []
    folder = write_draft(tool_config.output_root / "drafts" / "broken", broken)
    with pytest.raises(InvalidInput) as missing:
        capcut.read_draft(folder, config=tool_config)
    assert missing.value.code == "capcut_draft_unreadable"

    empty = tool_config.output_root / "drafts" / "nothing"
    empty.mkdir(parents=True)
    with pytest.raises(NotFound):
        capcut.read_draft(empty, config=tool_config)


def test_read_draft_skips_a_segment_shorter_than_half_a_frame(
    tool_config: Config, synth_set: Any
) -> None:
    assert tool_config.output_root is not None
    talk = str(synth_set.root / "clips" / "talk.mp4")
    wide = str(synth_set.root / "clips" / "wide.mp4")
    doc = draft_doc(
        clips=[
            {"path": wide, "src": (0, 1), "tgt": (0, 1)},
            {"path": talk, "src": (0, US), "tgt": (1, US)},
        ]
    )
    folder = write_draft(tool_config.output_root / "drafts" / "sliver", doc)
    back = capcut.read_draft(folder, config=tool_config)
    assert [s.kind for s in back.video] == ["clip"]
    only = back.video[0]
    assert isinstance(only, e.ClipSegment) and back.sources[only.source].path == talk
    assert e.layout(back).total_frames == 30


def test_read_draft_trims_an_overlapping_main_track_segment(
    tool_config: Config, synth_set: Any
) -> None:
    assert tool_config.output_root is not None
    talk = str(synth_set.root / "clips" / "talk.mp4")
    wide = str(synth_set.root / "clips" / "wide.mp4")
    doc = draft_doc(
        clips=[
            {"path": talk, "src": (0, US), "tgt": (0, US)},
            {"path": wide, "src": (2 * US, 2 * US), "tgt": (US // 2, US), "speed": 2.0},
        ],
        duration=2 * US,
    )
    folder = write_draft(tool_config.output_root / "drafts" / "overlap", doc)
    back = capcut.read_draft(folder, config=tool_config)
    assert [s.kind for s in back.video] == ["clip", "clip", "card"]
    first, second, tail = back.video
    assert isinstance(first, e.ClipSegment) and (first.in_, first.out) == (0.0, 1.0)
    # 0.5 s of overlap at speed 2 moves the in-point 1 s forward; the clip keeps its out-point.
    assert isinstance(second, e.ClipSegment)
    assert (second.in_, second.out, second.speed) == (3.0, 4.0, 2.0)
    assert isinstance(tail, e.CardSegment) and tail.duration == 0.5
    lay = e.layout(back)
    assert [s.frames for s in lay.spans] == [30, 15, 15]
    assert lay.total_frames == 60


# ---------------------------------------------------------------- through the export tool


def _export_tool_loaded() -> bool:
    from cutscene.tools.registry import load_tools

    return "export" not in load_tools(["export"])


def test_export_tool_refuses_draft_mode_without_the_flag(tool_ctx: Any) -> None:
    if not _export_tool_loaded():
        pytest.skip("the export tool (C1) is not registered in this checkout")
    from cutscene.tools.registry import call_tool

    out = str(tool_ctx.config.output_root / "export")
    envelope = call_tool(
        "export",
        {
            "edl": example("talking_head"),
            "target": "capcut",
            "out_dir": out,
            "options": {"mode": "draft"},
        },
        tool_ctx,
    )
    assert envelope.status == "refused"
    assert envelope.error is not None and envelope.error.code == "capcut_experimental"
    assert envelope.exit_code() == 3


def _absolute_paths(value: Any, root: Path) -> Any:
    """``value`` with every string that names a file of the generated set made absolute."""
    if isinstance(value, dict):
        return {k: _absolute_paths(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_absolute_paths(v, root) for v in value]
    if isinstance(value, str) and "/" in value and (root / value).is_file():
        return str(root / value)
    return value


@pytest.mark.parametrize("mode", ["handoff", "draft"])
@pytest.mark.parametrize("layout", ["project", "outside"])
@pytest.mark.parametrize("edit", ["talking_head", "talking_head_pack"])
def test_export_tool_result_is_compact(
    edit: str,
    layout: str,
    mode: str,
    synth_set: Any,
    tool_config: Config,
    tmp_path: Path,
    srt_module: types.ModuleType,
    fake_render: Callable[..., None],
    verified: Callable[..., None],
) -> None:
    """The export result stays within the 350-token budget of docs/internals/contracts.md section 2, with the edit's own title.

    ``project``: the output root lies inside the project folder, so ``report``
    prints relative. ``outside``: ``tool_config``, whose output root lies
    outside ``base_dir``, so ``report`` prints as an absolute path. Every case
    is held to the budget as printed; C1's ``_output`` folds the draft folder's
    copied template files into one line, which keeps the absolute layout in.
    """
    if not _export_tool_loaded():
        pytest.skip("the export tool (C1) is not registered in this checkout")
    from cutscene.config import explicit_config
    from cutscene.tokens import json_tokens
    from cutscene.tools.registry import ToolContext, call_tool

    if layout == "project":
        config = explicit_config(
            [synth_set.root],
            tmp_path / "project" / "out",
            base_dir=tmp_path / "project",
            pack_dirs=list(tool_config.pack_dirs),
            env={},
        )
        out_dir = "out/export"
    else:
        config = tool_config
        assert config.output_root is not None
        out_dir = str(config.output_root / "export")
    assert config.output_root is not None
    doc = _absolute_paths(example(edit), synth_set.root)
    options: dict[str, Any] = {}
    if mode == "draft":
        verified()
        options = {
            "mode": "draft",
            "experimental": True,
            "template": str(template_folder(config, synth_set.root)),
        }
    fake_render()
    envelope = call_tool(
        "export",
        {"edl": doc, "target": "capcut", "out_dir": out_dir, "options": options},
        ToolContext.create(config, surface="test"),
    )
    assert envelope.status == "ok", envelope.error
    assert envelope.result is not None and envelope.result["round_trip"] is True
    compact = envelope.to_compact_dict()
    tokens = json_tokens(compact)
    assert tokens <= 350, (edit, layout, mode, tokens)
