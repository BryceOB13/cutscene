"""Tests for the renderer (M5): plan, segments, transitions, encode, verify, receipt and provenance.

Every render here runs on the generated test set at 360x640 or smaller. The
renderer calls modules other builders own (probe, loudness, beats, validate,
looks, text, overlays, audio, packs). When one of them is not installed yet,
:func:`_install_fakes` puts a small stand-in with the contract's signature in
its place, so these tests exercise the renderer alone; once the real module is
present it is used instead.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import types
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from cutscene.config import Config
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core import synth
from cutscene.core.looks import EXPRESSION_OPTIONS as _REAL_EXPRESSION_OPTIONS
from cutscene.core.looks import expression_problem as _real_expression_problem
from cutscene.errors import Contradiction, InvalidInput, Refused
from cutscene.safefs import WriteLog
from cutscene.schemas.audio import BeatGrid, LoudnessReport
from cutscene.schemas.media import AudioInfo, MediaInfo, VideoInfo
from cutscene.schemas.pack import Pack, PackBundle, resolve_asset
from cutscene.schemas.render import (
    AudioResult,
    OverlayLayers,
    PlacedCutaway,
    PlacedGraphic,
    StemOutput,
)
from cutscene.schemas.validation import ValidationReport
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "edl"

# ---------------------------------------------------------------- stand-ins for modules built in parallel


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fake_probe_file(
    path: Path, *, config: Config | None = None, hash: bool = False, loudness: bool = False
) -> MediaInfo:
    path = Path(path)
    data = ff.run_ffprobe_json(["-show_streams", "-show_format", str(path)])
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    size = path.stat().st_size
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff"):
        with Image.open(path) as img:
            orientation = img.getexif().get(274, 1)
            w, h = img.size
        rotation = {6: 270, 8: 90, 3: 180}.get(orientation, 0)
        dw, dh = (h, w) if rotation in (90, 270) else (w, h)
        return MediaInfo(
            path=str(path),
            kind="image",
            size_bytes=size,
            container=str(fmt.get("format_name", "image")),
            video=VideoInfo(
                codec=str(video.get("codec_name", "image")) if video else "image",
                stored_width=w,
                stored_height=h,
                width=dw,
                height=dh,
                rotation=rotation,  # type: ignore[arg-type]
            ),
        )
    vinfo = None
    if video is not None:
        rot = 0
        for side in video.get("side_data_list") or []:
            if "rotation" in side:
                rot = int(round(float(side["rotation"]))) % 360
        sw, sh = int(video["width"]), int(video["height"])
        dw, dh = (sh, sw) if rot in (90, 270) else (sw, sh)
        rate = video.get("avg_frame_rate") or "0/0"
        if rate.startswith("0/") or rate.endswith("/0"):
            rate = video.get("r_frame_rate") or "30/1"
        fps = Fraction(rate)
        duration = float(video.get("duration") or fmt.get("duration") or 0.0)
        frames = int(video["nb_frames"]) if video.get("nb_frames") else round(duration * fps)
        transfer = video.get("color_transfer")
        vinfo = VideoInfo(
            codec=str(video.get("codec_name")),
            pix_fmt=video.get("pix_fmt"),
            stored_width=sw,
            stored_height=sh,
            width=dw,
            height=dh,
            rotation=rot,  # type: ignore[arg-type]
            fps=f"{fps.numerator}/{fps.denominator}",
            frames=frames,
            color_primaries=video.get("color_primaries"),
            color_transfer=transfer,
            color_matrix=video.get("color_space"),
            color_range=video.get("color_range"),
            hdr=transfer in ("arib-std-b67", "smpte2084"),
        )
    ainfo = None
    if audio is not None:
        ainfo = AudioInfo(
            codec=str(audio.get("codec_name")),
            sample_rate=int(audio.get("sample_rate", 48000)),
            channels=int(audio.get("channels", 2)),
            duration_s=float(audio["duration"]) if audio.get("duration") else None,
        )
    kind = "video" if vinfo is not None else "audio"
    return MediaInfo(
        path=str(path),
        kind=kind,
        size_bytes=size,
        container=str(fmt.get("format_name", "")),
        duration_s=float(fmt["duration"]) if fmt.get("duration") else None,
        video=vinfo,
        audio=ainfo,
    )


def _fake_media_for_edl(
    edl: e.Edl, config: Config, pack: PackBundle | None = None, *, hash: bool = False
) -> dict[str, MediaInfo]:
    return {
        sid: _fake_probe_file(resolve_asset(src.path, config, pack), config=config)
        for sid, src in edl.sources.items()
    }


def _fake_fingerprint(path: Path, config: Config | None = None) -> tuple[str, str]:
    return _sha(path), "full"


def _fake_measure_loudness(path: ff.Arg) -> LoudnessReport:
    res = ff.run_ffmpeg(
        [
            "-nostats",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        quiet=False,
    )
    text = res.stderr
    lufs = lra = peak = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            lufs = float(s.split()[1])
        elif s.startswith("LRA:") and "LU" in s:
            lra = float(s.split()[1])
        elif s.startswith("Peak:") and "dBFS" in s:
            peak = float(s.split()[1])
    if lufs is not None and lufs < -69:
        lufs = None
    if peak is not None and peak == float("-inf"):
        peak = None
    return LoudnessReport(
        path=str(path),
        duration_s=0.0,
        integrated_lufs=lufs,
        loudness_range_lu=lra,
        true_peak_db=peak,
        digital_silence=lufs is None and peak is None,
    )


def _fake_beat_grid(track: Path, *, config: Config, **_: Any) -> BeatGrid:
    fixture = Path(track).parent.parent / "fixtures" / "music.beats.json"
    if fixture.is_file():
        return BeatGrid.model_validate_json(fixture.read_text(encoding="utf-8"))
    beats = [i * 0.5 for i in range(16)]
    return BeatGrid(
        source=str(track), duration_s=8.0, bpm=120.0, first_beat_s=0.0, period_s=0.5, beats=beats
    )


def _fake_validate(
    edl: Any, *, config: Config, pack: Any = None, media: Any = None, **_: Any
) -> ValidationReport:
    doc = e.load_edl(edl, config)
    lay = e.layout(doc)
    return ValidationReport(
        ok=True,
        summary="0 errors, 0 warnings",
        stages=["schema", "rules"],
        frames=lay.total_frames,
        duration_s=lay.duration_s,
    )


def _esc(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _fake_look_filters(look: e.Look, *, config: Config, pack: PackBundle | None) -> list[str]:
    out: list[str] = []
    if look.lut:
        out.append(f"lut3d=file={_esc(resolve_asset(look.lut, config, pack))}:interp=tetrahedral")
    for f in look.filters:
        args = ":".join(f"{k}={v}" for k, v in f.args.items())
        out.append(f"{f.name}={args}" if args else f.name)
    return out


def _text_png(text: str, width: int, size: int, out: Path, plate: bool = False) -> tuple[int, int]:
    font = ImageFont.load_default(size=max(size, 6))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    box = probe.textbbox((0, 0), text, font=font)
    w = max(min(width, box[2] - box[0] + 12), 2)
    h = max(box[3] - box[1] + 12, 2)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 160) if plate else (0, 0, 0, 0))
    ImageDraw.Draw(img).text((6 - box[0], 6 - box[1]), text, font=font, fill=(255, 255, 255, 255))
    img.save(out)
    return w, h


def _fake_render_card(
    seg: e.CardSegment, *, timeline: e.Timeline, pack: PackBundle | None, config: Config, out: Path
) -> Path:
    ground = seg.ground or timeline.background
    img = Image.new("RGB", (timeline.width, timeline.height), ground)
    font = ImageFont.load_default(size=max(timeline.width // 18, 8))
    draw = ImageDraw.Draw(img)
    draw.text(
        (timeline.width // 2, timeline.height // 2),
        seg.text or "",
        font=font,
        fill=seg.ink or "#FFFFFF",
        anchor="mm",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def _fake_build_layers(
    edl: e.Edl,
    plan: Any,
    rendition: Any,
    *,
    config: Config,
    pack: PackBundle | None,
    media: dict[str, MediaInfo],
    work_dir: Path,
) -> OverlayLayers:
    lay = e.layout(edl)
    cues = [c.from_ for c in edl.captions.cues] if edl.captions else []
    full = edl.rendition(rendition.id)
    gm = e.graphics_map(edl.timeline, full)
    s = plan.scale
    fps = lay.fps
    graphics: list[PlacedGraphic] = []
    cutaways: list[PlacedCutaway] = []
    work_dir.mkdir(parents=True, exist_ok=True)
    for i, ov in enumerate(edl.overlays):
        t0 = e.resolve_time(ov.from_, lay, beats=plan.beats_s, cue_starts=cues)
        t1 = e.resolve_time(ov.to, lay, beats=plan.beats_s, cue_starts=cues)
        f0, f1 = lay.frame_of(t0), lay.frame_of(t1)
        fin, fout = e.seconds_to_frame(ov.fade_in, fps), e.seconds_to_frame(ov.fade_out, fps)
        if isinstance(ov, e.ClipOverlay):
            info = media[ov.source]
            assert info.video is not None
            w = ov.w or edl.timeline.width
            shape = (ov.crop[2] / ov.crop[3]) if ov.crop else info.video.width / info.video.height
            h = ov.h or w / shape
            r = gm.rect(ov.x, ov.y, w, h)
            pw, ph = max(round(r.w * s), 2), max(round(r.h * s), 2)
            base = (
                e.Rect(*ov.crop)
                if ov.crop
                else e.default_crop(info.video.width, info.video.height, pw / ph)
            )
            crop = e.snap_crop(
                e.reframe_crop(base, info.video.width, info.video.height, pw / ph),
                info.video.width,
                info.video.height,
            )
            cutaways.append(
                PlacedCutaway(
                    ref=f"/overlays/{i}",
                    source_id=ov.source,
                    in_s=ov.in_,
                    speed=ov.speed,
                    crop=crop,
                    look=ov.look,
                    x=round(r.x * s),
                    y=round(r.y * s),
                    w=pw,
                    h=ph,
                    start_frame=f0,
                    end_frame=f1,
                    opacity=ov.opacity,
                    fade_in_frames=fin,
                    fade_out_frames=fout,
                )
            )
            continue
        png = work_dir / f"overlay_{i}.png"
        if isinstance(ov, e.ImageOverlay):
            src = resolve_asset(ov.image, config, pack)
            with Image.open(src) as img:
                w = ov.w or img.width
                h = ov.h or w * img.height / img.width
                r = gm.rect(ov.x, ov.y, w, h)
                pw, ph = max(round(r.w * s), 1), max(round(r.h * s), 1)
                img.convert("RGBA").resize((pw, ph)).save(png)
            role = "overlay"
            text = None
        else:
            assert isinstance(ov, e.TextOverlay)
            w = ov.w or edl.timeline.width - ov.x
            r = gm.rect(ov.x, ov.y, w, 10)
            pw, ph = _text_png(
                ov.text,
                max(round(r.w * s), 2),
                round(28 * gm.scale * s),
                png,
                plate=ov.style == "plate",
            )
            role = "text"
            text = ov.text
        graphics.append(
            PlacedGraphic(
                ref=f"/overlays/{i}",
                role=role,
                png=str(png),
                sha256=_sha(png),
                x=round(r.x * s),
                y=round(r.y * s),
                w=pw,
                h=ph,
                start_frame=f0,
                end_frame=f1,
                opacity=ov.opacity,
                fade_in_frames=fin,
                fade_out_frames=fout,
                text=text,
            )
        )
    if edl.captions and edl.captions.burn_in:
        for i, cue in enumerate(edl.captions.cues):
            png = work_dir / f"cue_{i}.png"
            width = round(rendition.width * 0.9)
            pw, ph = _text_png(cue.text, width, round(30 * gm.scale * s), png, plate=True)
            graphics.append(
                PlacedGraphic(
                    ref=f"/captions/cues/{i}",
                    role="caption",
                    png=str(png),
                    sha256=_sha(png),
                    x=(rendition.width - pw) // 2,
                    y=round(rendition.height * 0.72),
                    w=pw,
                    h=ph,
                    start_frame=lay.frame_of(cue.from_),
                    end_frame=lay.frame_of(cue.to),
                    text=cue.text,
                    lines=[cue.text],
                )
            )
    return OverlayLayers(rendition=rendition.id, graphics=graphics, cutaways=cutaways)


def _fake_render_audio(
    edl: e.Edl,
    plan: Any,
    *,
    config: Config,
    pack: PackBundle | None,
    media: Any,
    work_dir: Path,
    out_dir: Path,
    cutaways: Any = (),
    draft: bool = False,
    log: WriteLog | None = None,
) -> AudioResult:
    stems = config.make_dirs(Path(out_dir) / "stems", log=log)
    mix = stems / "mix.wav"
    samples = round(plan.total_frames * 48000 / Fraction(plan.fps))
    seconds = samples / 48000
    if edl.audio.music is not None:
        music = resolve_asset(edl.audio.music.file, config, pack)
        args = ["-ss", f"{edl.audio.music.in_:.6f}", "-i", str(music)]
    else:
        args = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    args += [
        "-af",
        f"aresample=48000,aformat=channel_layouts=stereo,volume=-12dB,apad,atrim=end_sample={samples}",
        "-c:a",
        "pcm_s16le",
        "-y",
    ]
    with config.staged_output(mix, log=log) as temp:
        ff.run_ffmpeg([*args, str(temp)])
    return AudioResult(
        mix=str(mix),
        duration_s=seconds,
        stems=[
            StemOutput(
                bus="mix", path=config.display_path(mix), sha256=_sha(mix), duration_s=seconds
            )
        ],
        loudness=_fake_measure_loudness(mix),
    )


def _build_fake_pack(root: Path) -> PackBundle:
    """A stand-in for the example pack with the files talking_head_pack.json names."""
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("looks", "logos", "templates", "captions", "sfx"):
        (root / sub).mkdir(exist_ok=True)
    lines = ["LUT_3D_SIZE 2"]
    for b in (0, 1):
        for g in (0, 1):
            for r in (0, 1):
                lines.append(f"{min(r * 1.0 + 0.04, 1.0):.4f} {g * 0.98:.4f} {b * 0.92:.4f}")
    (root / "looks" / "warm.cube").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Image.new("RGBA", (120, 60), (255, 200, 40, 255)).save(root / "logos" / "bug.png")
    (root / "templates" / "card.html").write_text(
        "<html><body>{{text}}</body></html>", encoding="utf-8"
    )
    (root / "captions" / "plate.json").write_text("{}", encoding="utf-8")
    for name in ("room_tone", "whoosh", "pop"):
        ff.run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "anoisesrc=d=1:a=0.05",
                "-ar",
                "48000",
                "-y",
                str(root / "sfx" / f"{name}.wav"),
            ]
        )
    return PackBundle(
        root=root.resolve(), pack=Pack(schema="pack/1", name="example-studio", version="test")
    )


_FAKES: dict[str, dict[str, Callable[..., Any]]] = {
    "cutscene.core.probe": {
        "media_for_edl": _fake_media_for_edl,
        "probe_file": _fake_probe_file,
        "file_fingerprint": _fake_fingerprint,
    },
    "cutscene.core.loudness": {"measure_loudness": _fake_measure_loudness},
    "cutscene.core.beats": {"beat_grid": _fake_beat_grid},
    "cutscene.core.validate": {"validate": _fake_validate},
    # The expression allowlist is pure data and one pure function, so the
    # stand-in carries M6's own (render refuses a frame-varying look with it).
    "cutscene.core.looks": {
        "look_filters": _fake_look_filters,
        "EXPRESSION_OPTIONS": _REAL_EXPRESSION_OPTIONS,
        "expression_problem": _real_expression_problem,
    },
    "cutscene.core.text": {"render_card": _fake_render_card},
    "cutscene.core.overlays": {"build_layers": _fake_build_layers},
    "cutscene.core.audio": {"render_audio": _fake_render_audio},
}


def _real(module: str, names: list[str]) -> bool:
    try:
        mod = __import__(module, fromlist=names)
    except ImportError:
        return False
    return all(hasattr(mod, n) for n in names)


def _install_fakes(mp: pytest.MonkeyPatch, pack_root: Path) -> dict[str, bool]:
    """Install the stand-ins. Returns {module: faked}.

    By default every seam is a stand-in, so these tests check the renderer on
    its own. With ``CUTSCENE_TEST_REAL_SEAMS=1`` in the environment, each real
    module that imports is used instead, which turns the tests into an
    integration run.
    """
    use_real = os.environ.get("CUTSCENE_TEST_REAL_SEAMS") == "1"
    faked: dict[str, bool] = {}
    for module, funcs in _FAKES.items():
        if use_real and _real(module, list(funcs)):
            faked[module] = False
            continue
        fake = types.ModuleType(module)
        for name, fn in funcs.items():
            setattr(fake, name, fn)
        mp.setitem(sys.modules, module, fake)
        faked[module] = True
    if use_real and _real("cutscene.packs.load", ["pack_for"]):
        faked["cutscene.packs.load"] = False
    else:
        bundle = _build_fake_pack(pack_root / "example-studio")
        fake = types.ModuleType("cutscene.packs.load")
        fake.pack_for = lambda edl, config: bundle if edl.pack else None  # type: ignore[attr-defined]
        mp.setitem(sys.modules, "cutscene.packs.load", fake)
        faked["cutscene.packs.load"] = True
    return faked


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def env(synth_set: Any, tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The generated set, a config whose output root is a module-wide folder, and the stand-ins."""
    mp = pytest.MonkeyPatch()
    base = tmp_path_factory.mktemp("render")
    faked = _install_fakes(mp, base / "packs")
    from cutscene.config import explicit_config

    config = explicit_config(
        [synth_set.root, base / "packs"],
        base / "out",
        base_dir=synth_set.root,
        cache_dir=base / "cache",
        pack_dirs=[REPO / "packs", base / "packs"],
        env={},
    )
    (base / "out").mkdir()
    yield {"set": synth_set, "config": config, "faked": faked, "base": base}
    mp.undo()


def _out(env: dict[str, Any], name: str) -> Path:
    """A folder inside the output root."""
    root = env["config"].output_root
    assert root is not None
    return Path(root) / name


def _one_clip() -> dict[str, Any]:
    """A one-second edit of one clip, for tests that only need some render to exist."""
    return {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [{"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.3}],
    }


def _example(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))


def _needs_template_chrome(env: dict[str, Any]) -> None:
    if not env["faked"]["cutscene.core.text"]:
        from cutscene.doctor import find_chrome

        if find_chrome(env["config"]) is None:
            pytest.skip("the card template needs Chrome and none is installed")


@pytest.fixture(scope="module")
def lineup_final(env: dict[str, Any]) -> Any:
    from cutscene.core.render import render

    return render(_example("lineup"), _out(env, "final_a"), config=env["config"], draft=False)


# ---------------------------------------------------------------- the feature list


def test_rendered_features_equal_the_edl_features() -> None:
    from cutscene.core.render import RENDERED_FEATURES

    missing = sorted(set(e.FEATURES) - RENDERED_FEATURES)
    extra = sorted(RENDERED_FEATURES - set(e.FEATURES))
    assert not missing and not extra, f"missing {missing}, unknown {extra}"


# ---------------------------------------------------------------- drafts of the examples


@pytest.mark.parametrize("name", ["talking_head", "lineup", "ramp", "talking_head_pack"])
def test_examples_render_as_drafts(env: dict[str, Any], name: str) -> None:
    from cutscene.core.provenance import count_rows
    from cutscene.core.render import load_receipt, render

    if name == "talking_head_pack":
        _needs_template_chrome(env)
    config = env["config"]
    t0 = time.monotonic()
    result = render(_example(name), _out(env, f"draft_{name}"), config=config)
    elapsed = time.monotonic() - t0
    if name == "talking_head":
        assert elapsed < 30.0, f"talking_head draft took {elapsed:.1f} s"
    plan = result.plan
    assert plan.draft and plan.scale == 0.5
    assert result.verified is not None and result.verified.decoded
    folder = config.output_root / f"draft_{name}" / "draft"  # type: ignore[operator]
    counts = count_rows(folder / "provenance.csv")
    for f in result.files:
        assert f.frames == plan.total_frames == counts[f.rendition]
        planned = next(r for r in plan.renditions if r.id == f.rendition)
        assert (f.width, f.height) == (planned.width, planned.height)
        assert f.width * 2 in (e.even_round(f.width * 2), f.width * 2)
    receipt = load_receipt(folder / "receipt.json")
    assert receipt.draft and receipt.edl_sha256 == plan.edl_sha256
    assert (folder / "edl.json").read_text(encoding="utf-8")
    assert hashlib.sha256((folder / "edl.json").read_bytes()).hexdigest() == plan.edl_sha256
    assert set(r.id for r in plan.renditions) == {f.rendition for f in result.files}
    first = config.resolve_read(result.files[0].path)
    tags = ff.run_ffprobe_json(
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=color_space,color_transfer,color_primaries,color_range,pix_fmt,profile",
            str(first),
        ]
    )["streams"][0]
    assert tags["color_space"] == tags["color_transfer"] == tags["color_primaries"] == "bt709"
    assert tags["color_range"] == "tv" and tags["pix_fmt"] == "yuv420p"
    assert tags["profile"] in ("Constrained Baseline", "Baseline")


# ---------------------------------------------------------------- frame-exact provenance


def _frames_at(path: Path, width: int, height: int, wanted: set[int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for i, data in enumerate(ff.iter_raw_frames(path, width, height, autorotate=False)):
        if i in wanted:
            out[i] = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()
        if len(out) == len(wanted):
            break
    return out


def _read_code(frame: np.ndarray, transform: dict[str, Any], source_size: tuple[int, int]) -> int:
    """Read the frame id of an output frame, cropping around where the source's code lands."""
    try:
        return synth.read_frame_id(frame)
    except synth.FrameIdNotFound:
        pass
    sw, sh = source_size
    left, top, cell = synth.code_box(sw, sh)
    side = cell * synth.CODE_CELLS
    cx, cy = left + side / 2, top + side / 2
    x, y, w, h = transform["crop"]
    ow, oh = transform["size"]
    sx, sy = ow / w, oh / h
    px, py = (cx - x) * sx, (cy - y) * sy
    half = side * max(sx, sy) * 0.9
    box = (
        max(int(px - half), 0),
        max(int(py - half), 0),
        min(int(px + half), frame.shape[1]),
        min(int(py + half), frame.shape[0]),
    )
    return synth.read_frame_id(frame[box[1] : box[3], box[0] : box[2]])


def test_final_lineup_rows_match_decoded_frames_and_frame_ids(
    env: dict[str, Any], lineup_final: Any
) -> None:
    from cutscene.core.provenance import count_rows, read_provenance
    from cutscene.core.render import load_receipt

    config = env["config"]
    sset = env["set"]
    folder = config.output_root / "final_a"
    receipt = load_receipt(folder / "receipt.json")
    counts = count_rows(folder / "provenance.csv")
    for out in receipt.outputs:
        decoded = ff.count_frames(config.resolve_read(out.path))
        assert decoded == counts[out.rendition] == receipt.plan.total_frames
        tags = ff.run_ffprobe_json(
            [
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=profile,color_transfer",
                str(config.resolve_read(out.path)),
            ]
        )["streams"][0]
        assert tags["profile"] == "High" and tags["color_transfer"] == "bt709"
    clip_index = {f.id: f.clip_index for f in sset.files}
    sizes = {f.id: (f.width, f.height) for f in sset.files}
    rows = [
        r
        for r in read_provenance(folder / "provenance.csv")
        if r.kind == "clip" and "op" not in receipt.transforms[r.transform_id]
    ]
    assert len(rows) >= 10
    step = len(rows) / 10
    sample = [rows[int(i * step)] for i in range(10)]
    out = receipt.outputs[0]
    frames = _frames_at(
        config.resolve_read(out.path), out.width, out.height, {r.out_frame for r in sample}
    )
    for row in sample:
        ref = row.sources[0]
        code = _read_code(
            frames[row.out_frame], receipt.transforms[row.transform_id], sizes[ref.source_id]
        )
        clip, frame = synth.split_frame_id(code)
        assert clip == clip_index[ref.source_id], f"frame {row.out_frame}"
        assert frame == ref.frame, f"frame {row.out_frame}: shows {frame}, row says {ref.frame}"


def test_slow_motion_is_frame_selection(env: dict[str, Any]) -> None:
    from cutscene.core.provenance import read_provenance
    from cutscene.core.render import render

    doc = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"slowmo": {"path": "clips/slowmo.mp4"}},
        "video": [
            {"id": "s1", "kind": "clip", "source": "slowmo", "in": 0.5, "out": 1.0, "speed": 0.25}
        ],
    }
    result = render(doc, _out(env, "slowmo"), config=env["config"], draft=False)
    assert result.plan.total_frames == 60
    assert result.plan.segments[0].min_real_fps == 30.0
    folder = env["config"].output_root / "slowmo"
    rows = list(read_provenance(folder / "provenance.csv"))
    assert len({r.sources[0].frame for r in rows}) == 60
    out = result.files[0]
    frames = _frames_at(
        env["config"].resolve_read(out.path), out.width, out.height, set(range(0, 60, 6))
    )
    for i, frame in frames.items():
        _, shown = synth.split_frame_id(synth.read_frame_id(frame))
        assert shown == rows[i].sources[0].frame == 60 + i


def test_two_final_renders_have_identical_pixels(env: dict[str, Any], lineup_final: Any) -> None:
    from cutscene.core.render import render

    again = render(_example("lineup"), _out(env, "final_b"), config=env["config"], draft=False)
    first = {f.rendition: f.framemd5_sha256 for f in lineup_final.files}
    second = {f.rendition: f.framemd5_sha256 for f in again.files}
    assert first == second
    assert all(first.values())


def test_reference_frame_matches_the_render(env: dict[str, Any], lineup_final: Any) -> None:
    from cutscene.core.provenance import read_provenance
    from cutscene.core.render import load_receipt, reference_frame

    config = env["config"]
    folder = config.output_root / "final_a"
    receipt = load_receipt(folder / "receipt.json")
    rows = [
        r
        for r in read_provenance(folder / "provenance.csv")
        if r.kind == "clip" and "op" not in receipt.transforms[r.transform_id] and r.out_frame > 70
    ]
    row = rows[len(rows) // 2]
    out = receipt.outputs[0]
    shown = _frames_at(config.resolve_read(out.path), out.width, out.height, {row.out_frame})[
        row.out_frame
    ]

    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)

    ref = reference_frame(receipt, out.rendition, row.out_frame, config=config)
    assert ref.shape == shown.shape and ref.dtype == np.uint8
    same = psnr(ref, shown)
    assert same > 35.0
    k = row.sources[0].frame
    neighbor = reference_frame(
        receipt, out.rendition, row.out_frame, config=config, source_frame=k + 2
    )
    assert psnr(neighbor, shown) < same - 1.0
    plain = reference_frame(receipt, out.rendition, row.out_frame, config=config, look=False)
    assert plain.shape == ref.shape


def test_reference_frame_rebuilds_a_dissolve(env: dict[str, Any]) -> None:
    from cutscene.core.provenance import read_provenance
    from cutscene.core.render import load_receipt, reference_frame, render

    config = env["config"]
    doc = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320, "background": "#101418"},
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [
            {"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.0},
            {"id": "b", "kind": "clip", "source": "talk", "in": 2.0, "out": 2.7},
            {"id": "v5", "kind": "card", "duration": 0.6, "text": "End"},
        ],
        "transitions": [
            {"into": "b", "kind": "dissolve", "duration": 0.2},
            {"into": "v5", "kind": "dissolve", "duration": 0.3},
        ],
    }
    render(doc, _out(env, "dissolve"), config=config, draft=False)
    folder = config.output_root / "dissolve"
    receipt = load_receipt(folder / "receipt.json")
    blends = [r for r in read_provenance(folder / "provenance.csv") if r.kind == "blend"]
    dissolve = [r for r in blends if receipt.transforms[r.transform_id].get("op") == "dissolve"]
    assert len(dissolve) == 6 + 9, "both dissolves have blend rows"
    row = dissolve[len(dissolve) // 2]
    assert row.sources[0].source_id == "talk" and row.sources[1].source_id == "v5"
    out = receipt.outputs[0]
    shown = _frames_at(config.resolve_read(out.path), out.width, out.height, {row.out_frame})[
        row.out_frame
    ]
    ref = reference_frame(receipt, out.rendition, row.out_frame, config=config)
    mse = float(np.mean((ref.astype(np.float64) - shown.astype(np.float64)) ** 2))
    assert 10 * math.log10(255.0**2 / max(mse, 1e-9)) > 35.0


# ---------------------------------------------------------------- refusals and readback


def test_final_render_refuses_to_overwrite(env: dict[str, Any], lineup_final: Any) -> None:
    from cutscene.core.render import render

    with pytest.raises(Refused) as caught:
        render(_example("lineup"), _out(env, "final_a"), config=env["config"], draft=False)
    assert caught.value.code == "exists"


def test_out_dir_outside_the_output_root_is_refused(env: dict[str, Any], tmp_path: Path) -> None:
    from cutscene.core.render import render
    from cutscene.errors import PathRefused

    with pytest.raises(PathRefused):
        render(_example("lineup"), tmp_path / "elsewhere", config=env["config"], plan_only=True)


def test_truncated_output_raises_contradiction(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutscene.core.render as render_mod

    original = render_mod.verify_outputs

    def truncating(outputs: Any, **kwargs: Any) -> Any:
        for _, path in outputs:
            data = Path(path).read_bytes()
            Path(path).write_bytes(data[: len(data) // 2])
        return original(outputs, **kwargs)

    monkeypatch.setattr(render_mod, "verify_outputs", truncating)
    doc = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [{"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.3}],
    }
    with pytest.raises(Contradiction) as caught:
        render_mod.render(doc, _out(env, "truncated"), config=env["config"], draft=False)
    assert caught.value.result is not None
    assert caught.value.verified is not None
    assert not (
        caught.value.verified["decoded"] and caught.value.verified["frames_match_provenance"]
    )


def test_invalid_edit_raises_with_every_issue(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutscene.core.render as render_mod
    from cutscene.schemas.validation import Issue

    def failing(edl: Any, **_: Any) -> ValidationReport:
        issue = Issue(
            path="/video/0/out",
            rule="span_inside_source",
            message="out 99 is past 7.3",
            fix="set out to 7.3",
        )
        return ValidationReport(ok=False, errors=[issue], summary="1 error")

    fake = types.ModuleType("cutscene.core.validate")
    fake.validate = failing  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutscene.core.validate", fake)
    with pytest.raises(InvalidInput) as caught:
        render_mod.render(_example("lineup"), _out(env, "invalid"), config=env["config"])
    assert caught.value.details["issues"][0]["rule"] == "span_inside_source"


# ---------------------------------------------------------------- plan only


def test_plan_reports_beats_without_rendering(env: dict[str, Any]) -> None:
    from cutscene.core.render import render

    result = render(
        _example("lineup"), _out(env, "plan_only"), config=env["config"], plan_only=True
    )
    folder = env["config"].output_root / "plan_only" / "draft"
    assert (folder / "plan.json").is_file()
    assert not list(folder.glob("*.mp4"))
    plan = result.plan
    assert len(plan.beats_s) >= 13
    assert all(s.beat_offset_s is not None and abs(s.beat_offset_s) < 0.07 for s in plan.segments)
    assert "cuts on a beat" in plan.text
    assert [t.kind for t in plan.transitions] == ["spin", "dip"]
    spin = plan.transitions[0]
    assert spin.cut_frame == 60 and spin.start_frame == 54 and spin.end_frame == 66


# ---------------------------------------------------------------- per-segment files and proxies


def test_render_segment_files(env: dict[str, Any]) -> None:
    from cutscene.core.render import render_segment_files

    doc = e.load_edl(_example("talking_head"))
    files = render_segment_files(doc, _out(env, "segments"), config=env["config"], rendition="4x5")
    assert [p.name for p in files] == [
        "01_v1.mp4",
        "02_v2.mp4",
        "03_v3.mp4",
        "04_v4.mp4",
        "05_v5.mp4",
    ]
    lay = e.layout(doc)
    for path, span in zip(files, lay.spans, strict=True):
        assert ff.count_frames(path) == span.frames
        data = ff.run_ffprobe_json(["-show_entries", "stream=codec_type,width,height", str(path)])
        kinds = {s["codec_type"] for s in data["streams"]}
        assert kinds == {"video", "audio"}
        video = next(s for s in data["streams"] if s["codec_type"] == "video")
        assert (video["width"], video["height"]) == (360, 450)


def test_ensure_proxy_makes_a_cached_small_copy(env: dict[str, Any]) -> None:
    from cutscene.core.render import ensure_proxy

    config = env["config"]
    # Inside a footage root: a proxy is made only for a file the configuration may read.
    big = env["base"] / "packs" / "big.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=30:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-y",
            str(big),
        ]
    )
    info = _fake_probe_file(big)
    proxy = ensure_proxy(big, info, config)
    assert proxy != big and proxy.is_file()
    data = ff.run_ffprobe_json(
        ["-select_streams", "v:0", "-show_entries", "stream=width,height", str(proxy)]
    )
    assert (data["streams"][0]["width"], data["streams"][0]["height"]) == (1706, 960)
    assert ff.count_frames(proxy) == ff.count_frames(big) == 30
    mtime = proxy.stat().st_mtime_ns
    assert ensure_proxy(big, info, config) == proxy
    assert proxy.stat().st_mtime_ns == mtime
    small = env["set"].path("wide")
    assert ensure_proxy(small, _fake_probe_file(small), config) == small


def test_two_threads_asking_for_one_proxy_share_it(env: dict[str, Any]) -> None:
    """Two source ids may name one file; their segments then ask for the same proxy at once."""
    from concurrent.futures import ThreadPoolExecutor

    from cutscene.config import explicit_config
    from cutscene.core.render import ensure_proxy

    base = env["base"]
    config = explicit_config(
        [base], base / "out", base_dir=base, cache_dir=base / "cache_race", env={}
    )
    big = base / "big_race.mp4"
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x1080:rate=30:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-y",
            str(big),
        ]
    )
    info = _fake_probe_file(big)
    with ThreadPoolExecutor(max_workers=3) as pool:
        proxies = list(pool.map(lambda _i: ensure_proxy(big, info, config), range(3)))
    assert len(set(proxies)) == 1 and proxies[0] != big
    assert ff.count_frames(proxies[0]) == 30
    assert not list(proxies[0].parent.glob("*.partial.mp4"))


def _hlg_clip(path: Path) -> Path:
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=1",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc,format=yuv420p10le",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
            "-tag:v",
            "hvc1",
            "-y",
            str(path),
        ]
    )
    return path


def test_hdr_source_renders_through_the_hdr_route(env: dict[str, Any]) -> None:
    from cutscene.core.render import load_receipt, render

    caps = ff.capabilities()
    if not caps.hdr_routes or not caps.has_encoder("libx265"):
        pytest.skip("this ffmpeg build has no HDR route or no x265 to make an HLG test clip")
    clip = _hlg_clip(env["set"].root / "hlg_test.mp4")
    try:
        doc = {
            "schema": "edl/1",
            "timeline": {"fps": "30/1", "width": 180, "height": 320},
            "sources": {"hlg": {"path": "hlg_test.mp4"}},
            "video": [{"id": "h1", "kind": "clip", "source": "hlg", "in": 0.0, "out": 0.5}],
        }
        result = render(doc, _out(env, "hdr"), config=env["config"], draft=False)
        route = caps.hdr_routes[0]
        assert result.plan.segments[0].hdr_route == route
        receipt = load_receipt(env["config"].output_root / "hdr" / "receipt.json")
        assert receipt.routes["hdr"] == route
        assert receipt.sources[0].hdr_route == route
        assert result.files[0].frames == 15
    finally:
        clip.unlink()


def test_cancel_stops_the_render(env: dict[str, Any]) -> None:
    from cutscene.core.render import render
    from cutscene.errors import Cancelled

    with pytest.raises(Cancelled):
        render(
            _example("lineup"), _out(env, "cancelled"), config=env["config"], cancelled=lambda: True
        )


# ---------------------------------------------------------------- the tool


def _ctx(env: dict[str, Any]) -> ToolContext:
    return ToolContext.create(env["config"], surface="test")


def test_tool_result_fits_its_budget(env: dict[str, Any]) -> None:
    """The draft result of talking_head (two renditions) is at most 300 tokens when the output folder sits in the project folder.

    The project folder here holds the output root, as the default
    configuration does (``./out``). Paths in a result are relative to the
    project folder, so a layout with the output root elsewhere prints
    absolute paths, which cost about 45 tokens each on this machine.
    """
    from cutscene.config import explicit_config

    project = env["base"]
    config = explicit_config(
        [env["set"].root],
        project / "out",
        base_dir=project,
        cache_dir=project / "cache",
        pack_dirs=[REPO / "packs"],
        env={},
    )
    doc = _example("talking_head")
    for src in doc["sources"].values():
        src["path"] = str(env["set"].root / src["path"])
    doc["audio"]["music"]["file"] = str(env["set"].root / doc["audio"]["music"]["file"])
    ctx = ToolContext.create(config, surface="test")
    envelope = call_tool("render", {"edl": doc, "out_dir": "out/tool_draft"}, ctx)
    assert envelope.status == "ok", envelope.error
    result = envelope.result or {}
    assert result["draft"] is True and result["cuts"] == 4 and len(result["files"]) == 2
    assert result["plan"] == "out/tool_draft/draft/plan.json"
    assert envelope.receipt == "out/tool_draft/draft/receipt.json"
    assert envelope.verified and envelope.verified["decoded"]
    tokens = json_tokens(envelope.to_compact_dict())
    assert tokens <= 300, tokens


def test_tool_plan_only(env: dict[str, Any]) -> None:
    envelope = call_tool(
        "render",
        {"edl": _example("ramp"), "out_dir": str(_out(env, "tool_plan")), "plan": True},
        _ctx(env),
    )
    assert envelope.status == "ok", envelope.error
    result = envelope.result or {}
    assert "files" not in result and result["plan"].endswith("plan.json")
    assert result["frames"] == 225


def test_tool_refused_when_outputs_exist(env: dict[str, Any]) -> None:
    payload = {"edl": _one_clip(), "out_dir": str(_out(env, "tool_final")), "draft": False}
    first = call_tool("render", payload, _ctx(env))
    assert first.status == "ok", first.error
    second = call_tool("render", payload, _ctx(env))
    assert second.status == "refused" and second.error is not None and second.error.code == "exists"
    third = call_tool("render", {**payload, "overwrite": True}, _ctx(env))
    assert third.status == "ok", third.error


def test_tool_error_for_a_bad_edit(env: dict[str, Any]) -> None:
    bad = _example("lineup")
    bad["video"][0]["speed"] = 0
    envelope = call_tool("render", {"edl": bad, "out_dir": str(_out(env, "tool_bad"))}, _ctx(env))
    assert envelope.status == "error" and envelope.error is not None
    assert envelope.error.code == "invalid_input"


def test_tool_unavailable_without_the_audio_module(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cutscene.core.audio", None)
    envelope = call_tool(
        "render", {"edl": _example("lineup"), "out_dir": str(_out(env, "tool_noaudio"))}, _ctx(env)
    )
    assert envelope.status == "unavailable", envelope.error


def test_tool_contradiction(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import cutscene.core.render as render_mod

    original = render_mod.verify_outputs

    def dropping(outputs: Any, **kwargs: Any) -> Any:
        kwargs["provenance_rows"] = {k: v - 1 for k, v in kwargs["provenance_rows"].items()}
        return original(outputs, **kwargs)

    monkeypatch.setattr(render_mod, "verify_outputs", dropping)
    doc = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"talk": {"path": "clips/talk.mp4"}},
        "video": [{"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.0}],
    }
    envelope = call_tool(
        "render", {"edl": doc, "out_dir": str(_out(env, "tool_contra"))}, _ctx(env)
    )
    assert envelope.status == "contradiction", envelope.error
    assert envelope.verified is not None and envelope.verified["frames_match_provenance"] is False
    assert envelope.result is not None and envelope.result["frames"] == 21


# ---------------------------------------------------------------- frame maps, transitions and readback helpers


def test_handles_continue_the_frame_map() -> None:
    from cutscene.core.render.video import extended_frames

    seg = e.ClipSegment.model_validate(
        {"id": "c", "kind": "clip", "source": "s", "in": 1.0, "out": 2.0}
    )
    frames = extended_frames(
        seg,
        body=30,
        head=3,
        tail=3,
        timeline_fps=Fraction(30),
        source_fps=Fraction(30),
        source_frames=300,
    )
    assert frames == [27, 28, 29, *range(30, 60), 60, 61, 62]
    ramp = e.ClipSegment.model_validate(
        {
            "id": "r",
            "kind": "clip",
            "source": "s",
            "in": 0.0,
            "out": 1.5,
            "speed": [[0, 1], [0.5, 0.25], [1, 0.25]],
        }
    )
    lay_frames = round(e.natural_duration(1.5, ramp.speed) * 30)
    mapped = extended_frames(
        ramp,
        body=lay_frames,
        head=0,
        tail=4,
        timeline_fps=Fraction(30),
        source_fps=Fraction(120),
        source_frames=240,
    )
    assert mapped == sorted(mapped)
    assert mapped[:lay_frames] == e.frame_map(
        ramp,
        out_frames=lay_frames,
        timeline_fps=Fraction(30),
        source_fps=Fraction(120),
        source_frames=240,
    )
    assert mapped[-1] <= 239


def test_spin_crosses_over_its_middle_third() -> None:
    from cutscene.core.render.video import cover_zoom, spin_params

    out0, in0, a0 = spin_params(0, 6, 6, 40.0)
    assert out0 is not None and in0 is None and a0 == 0.0
    out_last, in_last, a_last = spin_params(11, 6, 6, 40.0)
    assert out_last is None and in_last is not None and a_last == 1.0
    mid_out, mid_in, mid_a = spin_params(6, 6, 6, 40.0)
    assert mid_out is not None and mid_in is not None and 0.0 < mid_a < 1.0
    assert cover_zoom(0.0, 1080, 1920) == 1.0
    assert cover_zoom(40.0, 1080, 1920) > 1.5


def test_one_decode_gives_the_count_and_the_digest(env: dict[str, Any], lineup_final: Any) -> None:
    from cutscene.core.render.verify import decoded_digest

    path = env["config"].resolve_read(lineup_final.files[0].path)
    frames, digest = decoded_digest(path)
    assert frames == ff.count_frames(path)
    assert digest == ff.framemd5_sha256(path)


def test_a_cutaway_that_hides_the_storyline_lists_only_its_own_frames(env: dict[str, Any]) -> None:
    from cutscene.core.provenance import read_provenance
    from cutscene.core.render import load_receipt, reference_frame, render

    config = env["config"]
    doc = {
        "schema": "edl/1",
        "timeline": {"fps": "30/1", "width": 180, "height": 320},
        "sources": {"talk": {"path": "clips/talk.mp4"}, "wide": {"path": "clips/wide.mp4"}},
        "video": [{"id": "a", "kind": "clip", "source": "talk", "in": 0.3, "out": 1.3}],
        "overlays": [
            {
                "kind": "clip",
                "source": "wide",
                "in": 1.0,
                "from": 0.2,
                "to": 0.6,
                "x": -10,
                "y": -10,
                "w": 200,
                "h": 340,
                "crop": [128, 0, 106, 180],
            }
        ],
    }
    render(doc, _out(env, "cover"), config=config, draft=False)
    folder = config.output_root / "cover"
    receipt = load_receipt(folder / "receipt.json")
    rows = list(read_provenance(folder / "provenance.csv"))
    covered = [r for r in rows if r.sources[0].source_id == "wide"]
    assert len(covered) == 12
    assert all(r.kind == "clip" and len(r.sources) == 1 for r in covered)
    assert all(receipt.transforms[r.transform_id]["op"] == "place" for r in covered)
    row = covered[6]
    out = receipt.outputs[0]
    shown = _frames_at(config.resolve_read(out.path), out.width, out.height, {row.out_frame})[
        row.out_frame
    ]

    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return 10 * math.log10(255.0**2 / max(mse, 1e-9))

    ref = reference_frame(receipt, out.rendition, row.out_frame, config=config, look=False)
    k = row.sources[0].frame
    other = reference_frame(
        receipt, out.rendition, row.out_frame, config=config, source_frame=k + 3
    )
    assert psnr(ref, shown) > 28.0
    assert psnr(ref, shown) > psnr(other, shown) + 1.0


def test_draft_reads_proxies_frame_for_frame(env: dict[str, Any]) -> None:
    """A source over 960 pixels on its short side is drafted from a proxy that keeps every frame index."""
    from cutscene.core.provenance import read_provenance
    from cutscene.core.render import load_receipt, render

    config = env["config"]
    big = env["set"].root / "wide_big.mp4"
    ff.run_ffmpeg(
        [
            "-i",
            str(env["set"].path("wide")),
            "-frames:v",
            "56",
            "-map",
            "0:v:0",
            "-vf",
            "scale=1920:1080:flags=neighbor",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(big),
        ]
    )
    try:
        doc = {
            "schema": "edl/1",
            "timeline": {"fps": "30/1", "width": 360, "height": 640},
            "sources": {"big": {"path": "wide_big.mp4"}},
            "video": [
                {
                    "id": "a",
                    "kind": "clip",
                    "source": "big",
                    "in": 0.5,
                    "out": 1.5,
                    "audio": "none",
                },
                {
                    "id": "b",
                    "kind": "clip",
                    "source": "big",
                    "in": 1.0,
                    "out": 1.6,
                    "audio": "none",
                    "crop": [[0, [636, 0, 608, 1080]], [1, [676, 0, 608, 1080]]],
                },
            ],
        }
        render(doc, _out(env, "proxied"), config=config)
        folder = config.output_root / "proxied" / "draft"
        receipt = load_receipt(folder / "receipt.json")
        assert receipt.sources[0].proxy is not None
        rows = [r for r in read_provenance(folder / "provenance.csv") if r.kind == "clip"]
        assert {receipt.transforms[r.transform_id]["scaler"] for r in rows} == {"ffmpeg", "pillow"}
        out = receipt.outputs[0]
        assert (out.width, out.height) == (180, 320)
        sample = rows[::4]
        frames = _frames_at(
            config.resolve_read(out.path), out.width, out.height, {r.out_frame for r in sample}
        )
        for row in sample:
            transform = receipt.transforms[row.transform_id]
            code = _read_code(frames[row.out_frame], transform, (1706, 960))
            assert synth.split_frame_id(code)[1] == row.sources[0].frame
    finally:
        big.unlink()
