"""Module M2: transcribe, the speech engines, the silence pass, the energy gate and timeline words.

Every test runs offline with the ``fixture`` engine or a scripted engine
registered for the test; none downloads or loads model weights.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cutscene.config import Config, explicit_config
from cutscene.core import asr
from cutscene.core import edl as edlmod
from cutscene.core import ffmpeg as ff
from cutscene.core import transcribe as tr
from cutscene.core.asr import faster_whisper as fw_engine
from cutscene.core.asr import mlx_whisper as mlx_engine
from cutscene.core.asr import whisper_cpp
from cutscene.core.synth import SynthSet
from cutscene.errors import InvalidInput, NotFound, Unavailable
from cutscene.schemas.tools import TranscribeOutput
from cutscene.schemas.transcript import (
    EngineStatus,
    SilentSpan,
    Transcript,
    TranscriptIndex,
    TranscriptSegment,
    Word,
)
from cutscene.tokens import count_tokens, estimate_tokens, json_tokens
from cutscene.tools.registry import ToolContext, call_tool

pytestmark = pytest.mark.needs_ffmpeg

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- helpers


class ScriptedEngine:
    """A recognizer that returns fixed phrases and counts its calls."""

    default_model: str | None = None
    last_language: str | None = "en"

    def __init__(self, name: str, segments: Sequence[TranscriptSegment]) -> None:
        self.name = name
        self.segments = list(segments)
        self.calls = 0

    def installed(self) -> bool:
        return True

    def status(self, *, model: str | None, offline: bool, config: Config) -> EngineStatus:
        return EngineStatus(engine=self.name, available=True)

    def transcribe(
        self,
        audio: Path,
        *,
        model: str | None,
        language: str | None,
        config: Config,
        progress: Callable[[float], None] | None = None,
    ) -> list[TranscriptSegment]:
        self.calls += 1
        return [s.model_copy(deep=True) for s in self.segments]

    def fetch(self, model: str | None, *, config: Config) -> EngineStatus:
        return self.status(model=model, offline=True, config=config)


def _seg(i: int, words: Sequence[tuple[str, float, float]], prob: float = 0.9) -> TranscriptSegment:
    ws = [Word(word=w, start=s, end=e, probability=prob) for w, s, e in words]
    return TranscriptSegment(
        id=i, start=ws[0].start, end=ws[-1].end, text=" ".join(w.word for w in ws), words=ws
    )


def _fixture_words(synth_set: SynthSet) -> list[dict[str, Any]]:
    doc = json.loads((synth_set.root / "fixtures" / "talk.words.json").read_text())
    return [w for seg in doc["segments"] for w in seg["words"]]


@pytest.fixture
def tone_then_silence(tmp_path: Path) -> Path:
    """5 s: a 220 Hz tone for 2 s, then 3 s of digital zero (ffmpeg lavfi)."""
    out = tmp_path / "media" / "tone_gap.wav"
    out.parent.mkdir(parents=True)
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=48000:duration=2",
            "-af",
            "apad=whole_dur=5",
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
    )
    return out


@pytest.fixture
def media_config(tmp_path: Path) -> Config:
    return explicit_config([tmp_path / "media"], tmp_path / "out", base_dir=tmp_path, env={})


# ---------------------------------------------------------------- the contract's tests


def test_talk_clip_matches_fixture_after_energy_gate(
    synth_set: SynthSet, tool_config: Config
) -> None:
    t = tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="fixture")
    expected = _fixture_words(synth_set)
    words = t.all_words()
    assert len(words) == 14 == len(expected)
    assert len(t.segments) == 4
    assert t.timing == "energy_gate"
    assert not t.no_speech
    for got, want in zip(words, expected, strict=True):
        assert got.word == want["word"]
        assert abs(got.start - want["start"]) <= 0.020, (got.word, got.start, want["start"])
        assert abs(got.end - want["end"]) <= 0.020, (got.word, got.end, want["end"])
    moved = [w for w in words if w.asr_start is not None]
    for w in moved:
        assert w.asr_start is not None and w.asr_end is not None
    assert t.source == "clips/talk.mp4"
    assert t.language == "en"


def test_silent_clip_is_no_speech_and_runs_no_recognizer(
    synth_set: SynthSet, tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ScriptedEngine("scripted", [_seg(0, [("Thank", 0.2, 0.5), ("you.", 0.5, 0.8)])])
    monkeypatch.setitem(asr.ENGINES, engine.name, engine)
    t = tr.transcribe_file(synth_set.path("silent"), config=tool_config, engine=engine.name)
    assert t.no_speech
    assert t.segments == []
    assert engine.calls == 0
    assert [f.kind for f in t.review_flags] == ["no_speech"]
    assert t.silent_spans and t.silent_spans[0].kind == "digital_silence"
    assert t.silent_spans[0].end == pytest.approx(t.duration_s, abs=0.05)
    text, cut = tr.pack_text([t])
    assert "no speech (digital silence)" in text and not cut


def test_segment_over_silence_is_dropped_and_flagged(
    tone_then_silence: Path, media_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ScriptedEngine(
        "scripted",
        [
            _seg(0, [("hello", 0.10, 0.60), ("there", 0.70, 1.90)]),
            _seg(1, [("Thank", 2.80, 3.10), ("you.", 3.10, 3.40)]),
        ],
    )
    monkeypatch.setitem(asr.ENGINES, engine.name, engine)
    t = tr.transcribe_file(tone_then_silence, config=media_config, engine=engine.name)
    assert engine.calls == 1
    assert [w.word for w in t.all_words()] == ["hello", "there"]
    assert len(t.segments) == 1
    kinds = [f.kind for f in t.review_flags]
    assert "in_silence" in kinds
    assert t.extra["dropped_in_silence"] == 2
    digital = [s for s in t.silent_spans if s.kind == "digital_silence"]
    assert digital and digital[0].start == pytest.approx(2.0, abs=0.01)
    # The tone starts at 0 s: the gate moves "hello" from 0.10 s to the onset.
    first = t.all_words()[0]
    assert first.start == pytest.approx(0.0, abs=0.02)
    assert first.asr_start == pytest.approx(0.10)


def test_hallucination_over_sound_is_flagged_not_dropped(
    tone_then_silence: Path, media_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = ScriptedEngine(
        "scripted", [_seg(0, [("Thank", 0.5, 0.9), ("you.", 0.9, 1.4)], prob=0.3)]
    )
    monkeypatch.setitem(asr.ENGINES, engine.name, engine)
    t = tr.transcribe_file(tone_then_silence, config=media_config, engine=engine.name)
    kinds = sorted(f.kind for f in t.review_flags)
    assert kinds == ["hallucination", "low_confidence"]
    assert len(t.all_words()) == 2


def test_packed_text_fits_budget_and_marks_truncation(
    synth_set: SynthSet, tool_config: Config
) -> None:
    t = tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="fixture")
    full, cut = tr.pack_text([t])
    assert not cut
    lines = full.splitlines()
    # The decoded length depends on the AAC encoder and decoder of the ffmpeg build
    # (7.32 s with ffmpeg 8.1 on this Mac, 7.30 s on the macOS CI runner).
    head = re.match(r"## clips/talk\.mp4  (\d+\.\d\d) s  14 words$", lines[0])
    assert head is not None, lines[0]
    assert abs(float(head.group(1)) - t.duration_s) < 0.006
    assert abs(t.duration_s - 7.3) <= 0.05
    assert len(lines) == 5
    first = re.match(r"\[(\d+\.\d\d)-(\d+\.\d\d)\] every frame has$", lines[1])
    assert first is not None and abs(float(first.group(1)) - 0.30) <= 0.02
    many = [t.model_copy(update={"source": f"clips/take_{i:02d}.mp4"}) for i in range(30)]
    text, cut = tr.pack_text(many, budget_tokens=200)
    assert cut
    assert estimate_tokens(text) <= 200
    assert text.endswith("\n") or text.endswith("captions")
    whole, cut_none = tr.pack_text(many)
    assert not cut_none and whole.startswith(text.rstrip("\n"))


def test_tool_truncates_within_budget(synth_set: SynthSet, tool_config: Config) -> None:
    ctx = ToolContext.create(tool_config, surface="test")
    paths = ["clips/talk.mp4", "audio/speech.wav"]
    env = call_tool("transcribe", {"paths": paths, "engine": "fixture", "budget_tokens": 200}, ctx)
    assert env.status == "ok", env.error
    # The packed text of two files is about 150 tokens, so 200 is not cut.
    out = env.result_as(TranscribeOutput)
    assert not out.truncated
    assert json_tokens(env.to_compact_dict()) <= 200 + 250


def test_tool_marks_truncation_on_a_long_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:sample_rate=16000:duration=60",
            "-c:a",
            "pcm_s16le",
            str(media / "long.wav"),
        ]
    )
    words = [(f"word{i}", i * 0.25, i * 0.25 + 0.2) for i in range(240)]
    segs = [_seg(k, words[k * 8 : (k + 1) * 8]) for k in range(30)]
    engine = ScriptedEngine("scripted", segs)
    monkeypatch.setitem(asr.ENGINES, engine.name, engine)
    config = explicit_config([media], tmp_path / "out", base_dir=tmp_path, env={})
    ctx = ToolContext.create(config, surface="test")
    env = call_tool(
        "transcribe", {"paths": ["media"], "engine": "scripted", "budget_tokens": 200}, ctx
    )
    assert env.status == "ok", env.error
    out = env.result_as(TranscribeOutput)
    assert out.truncated
    assert out.words == 240
    assert estimate_tokens(out.text) <= 200
    assert json_tokens(env.to_compact_dict()) <= 200 + 250
    packed = Path(out.packed) if Path(out.packed).is_absolute() else tmp_path / out.packed
    assert packed.read_text(encoding="utf-8").count("\n[") == 30


def test_second_call_is_served_from_cache(
    synth_set: SynthSet, tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = ToolContext.create(tool_config, surface="test")
    payload = {"paths": ["clips/talk.mp4", "clips/silent.mov"], "engine": "fixture"}
    first = call_tool("transcribe", payload, ctx)
    assert first.status == "ok", first.error
    assert "cached" not in (first.result or {})
    started = time.perf_counter()
    second = call_tool("transcribe", payload, ctx)
    assert time.perf_counter() - started < 1.0
    assert second.status == "ok"
    out = second.result_as(TranscribeOutput)
    assert out.cached == 2
    assert out.text == first.result_as(TranscribeOutput).text
    # transcribe_file answers from the same cache without calling the engine.
    fixture = asr.ENGINES["fixture"]
    calls: list[Path] = []
    original = fixture.transcribe

    def counting(audio: Path, **kw: object) -> list[TranscriptSegment]:
        calls.append(audio)
        return original(audio, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(fixture, "transcribe", counting)
    tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="fixture")
    assert calls == []
    tr.transcribe_file(
        synth_set.path("talk"), config=tool_config, engine="fixture", use_cache=False
    )
    assert len(calls) == 1


def test_engine_not_installed_raises_unavailable_with_install_command(
    tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fw_engine, "module_present", lambda name: False)
    with pytest.raises(Unavailable) as info:
        asr.pick_engine("faster-whisper", tool_config)
    assert info.value.feature == "asr"
    assert info.value.fix == "pip install 'cutscene[asr]'"

    monkeypatch.setattr(whisper_cpp, "binary", lambda: None)
    with pytest.raises(Unavailable) as info:
        asr.pick_engine("whisper.cpp", tool_config)
    assert "whisper" in (info.value.fix or "")

    monkeypatch.setattr(mlx_engine, "module_present", lambda name: False)
    monkeypatch.delenv(asr.ENV_ASR_ENGINE, raising=False)
    with pytest.raises(Unavailable) as info:
        asr.pick_engine(None, tool_config)
    assert "pip install 'cutscene[asr" in (info.value.fix or "")

    ctx = ToolContext.create(tool_config, surface="test")
    env = call_tool("transcribe", {"paths": ["clips/talk.mp4"], "engine": "faster-whisper"}, ctx)
    assert env.status == "unavailable"
    assert env.error is not None and env.error.fix == "pip install 'cutscene[asr]'"
    assert env.exit_code() == 4


def test_missing_weights_raise_unavailable_with_fetch_command(
    synth_set: SynthSet, tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fw_engine, "module_present", lambda name: True)
    monkeypatch.setattr(fw_engine, "hf_snapshot", lambda repo, required=(): None)
    with pytest.raises(Unavailable) as info:
        tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="faster-whisper")
    assert info.value.feature == "asr-model"
    assert info.value.fix == "cutscene doctor --fetch-models"
    st = asr.ENGINES["faster-whisper"].status(model=None, offline=True, config=tool_config)
    assert st.available and st.model_cached is False
    assert st.fix == "cutscene doctor --fetch-models"


def test_engine_choice_order(tool_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(asr.ENV_ASR_ENGINE, "fixture")
    assert asr.pick_engine(None, tool_config).name == "fixture"
    assert asr.pick_engine("fixture", tool_config).name == "fixture"
    configured = tool_config.model_copy(update={"asr_engine": "fixture"})
    monkeypatch.delenv(asr.ENV_ASR_ENGINE)
    assert asr.pick_engine(None, configured).name == "fixture"
    with pytest.raises(InvalidInput):
        asr.pick_engine("no-such-engine", tool_config)
    default = asr.default_engine_name()
    assert default != "fixture"
    rows = tr.engine_status(config=tool_config, offline=True)
    assert [r.engine for r in rows] == ["mlx-whisper", "faster-whisper", "whisper.cpp"]
    assert sum(1 for r in rows if r.default) <= 1
    if default is not None:
        assert next(r for r in rows if r.default).engine == default


def test_fetch_models_rejects_unknown_engine(tool_config: Config) -> None:
    with pytest.raises(InvalidInput):
        tr.fetch_models("no-such-engine", config=tool_config)
    rows = tr.fetch_models("fixture", config=tool_config)
    assert rows[0].engine == "fixture" and rows[0].available


def test_timeline_words_on_talking_head_example(synth_set: SynthSet, tool_config: Config) -> None:
    edl = edlmod.load_edl(json.loads((REPO / "examples" / "edl" / "talking_head.json").read_text()))
    lay = edlmod.layout(edl)
    t = tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="fixture")
    words = tr.timeline_words(edl, {"talk": t}, lay)
    assert len(words) == 14
    assert not any(w.clipped for w in words)
    assert edl.captions is not None
    cues = edl.captions.cues
    for w in words:
        holding = [c for c in cues if c.from_ - 1e-6 <= w.start and w.end <= c.to + 1e-6]
        assert len(holding) == 1, (w.word, w.start, w.end)
        assert w.word.lower() in holding[0].text.lower()
    assert [w.start for w in words] == sorted(w.start for w in words)


def test_timeline_words_marks_a_cut_inside_a_word() -> None:
    edl = edlmod.load_edl(
        {
            "schema": "edl/1",
            "timeline": {"fps": "30/1", "width": 360, "height": 640},
            "sources": {"a": {"path": "a.mp4"}},
            "video": [{"id": "v1", "kind": "clip", "source": "a", "in": 1.0, "out": 2.0}],
        }
    )
    t = Transcript(
        source="a.mp4",
        engine="fixture",
        duration_s=3.0,
        segments=[_seg(0, [("one", 0.8, 1.2), ("two", 1.4, 1.6), ("three", 1.9, 2.3)])],
    )
    words = tr.timeline_words(edl, {"a": t}, edlmod.layout(edl))
    assert [(w.word, w.clipped) for w in words] == [("one", True), ("two", False), ("three", True)]
    assert words[0].start == pytest.approx(0.0)
    assert words[1].start == pytest.approx(0.4)
    assert words[2].end == pytest.approx(1.0)


# ---------------------------------------------------------------- tool statuses and size


def test_transcribe_result_size_on_generated_set(synth_set: SynthSet, tool_config: Config) -> None:
    ctx = ToolContext.create(tool_config, surface="test")
    env = call_tool(
        "transcribe",
        {"paths": ["clips/talk.mp4", "clips/silent.mov", "audio/speech.wav"], "engine": "fixture"},
        ctx,
    )
    assert env.status == "ok", env.error
    out = env.result_as(TranscribeOutput)
    assert out.count == 3 and out.words == 28 and out.engine == "fixture"
    assert out.flags == ["clips/silent.mov: no speech (digital silence)"]
    assert json_tokens(env.to_compact_dict()) <= 4000 + 250
    assert count_tokens(out.text) <= 4000
    detail = Path(out.detail) if Path(out.detail).is_absolute() else synth_set.root / out.detail
    index = TranscriptIndex.from_json(detail.read_text())
    assert [e.path for e in index.files] == sorted(e.path for e in index.files)
    one = Path(index.files[-1].transcript)
    one = one if one.is_absolute() else synth_set.root / one
    assert Transcript.from_json(one.read_text()).schema_ == "transcript/1"


def test_tool_statuses(synth_set: SynthSet, tool_config: Config, tmp_path: Path) -> None:
    ctx = ToolContext.create(tool_config, surface="test")
    bad = call_tool("transcribe", {"paths": []}, ctx)
    assert bad.status == "error" and bad.error is not None
    assert bad.error.code == "invalid_input"

    photos = call_tool(
        "transcribe", {"paths": ["photos/photo_landscape.jpg"], "engine": "fixture"}, ctx
    )
    assert photos.status == "error" and photos.error is not None
    assert photos.error.code == "no_audio"

    outside = tmp_path / "elsewhere.wav"
    outside.write_bytes(b"")
    refused = call_tool("transcribe", {"paths": [str(outside)], "engine": "fixture"}, ctx)
    assert refused.status == "refused" and refused.exit_code() == 3

    missing = call_tool("transcribe", {"paths": ["clips/*.nothing"], "engine": "fixture"}, ctx)
    assert missing.status == "error" and missing.error is not None
    assert missing.error.code == "not_found"

    no_fixture = call_tool("transcribe", {"paths": ["clips/wide.mp4"], "engine": "fixture"}, ctx)
    assert no_fixture.status == "error" and no_fixture.error is not None
    assert no_fixture.error.code == "not_found"

    mixed = call_tool(
        "transcribe", {"paths": ["clips/talk.mp4", "clips/wide.mp4"], "engine": "fixture"}, ctx
    )
    assert mixed.status == "ok"
    out = mixed.result_as(TranscribeOutput)
    assert out.count == 1
    assert any(f.startswith("clips/wide.mp4: failed:") for f in out.flags)


def test_folder_and_glob_expansion_skips_files_without_audio(
    synth_set: SynthSet, tool_config: Config
) -> None:
    files = tr._expand(["clips", "audio/*.wav"], tool_config)
    names = sorted(p.name for p in files)
    assert "talk.mp4" in names and "speech.wav" in names and "music.wav" in names
    assert all(p.suffix.lower() in tr.MEDIA_SUFFIXES for p in files)


# ---------------------------------------------------------------- pieces


def test_spelling_sets_display_and_packed_text_uses_it(
    synth_set: SynthSet, tool_config: Config
) -> None:
    t = tr.transcribe_file(
        synth_set.path("talk"),
        config=tool_config,
        engine="fixture",
        spelling=["CAPTIONS", "Music Sits"],
    )
    shown = {w.word: w.display for w in t.all_words() if w.display}
    assert shown == {"captions": "CAPTIONS", "music": "Music", "sits": "Sits"}
    text, _ = tr.pack_text([t])
    assert "voice so CAPTIONS" in text and "Music Sits" in text
    plain = tr.transcribe_file(synth_set.path("talk"), config=tool_config, engine="fixture")
    assert all(w.display is None for w in plain.all_words())


def test_fixture_engine_matches_also_matches(synth_set: SynthSet, tool_config: Config) -> None:
    found = asr.fixture.find_fixture(synth_set.path("speech"), tool_config)
    assert found is not None and found[0].name == "talk.words.json"
    with pytest.raises(NotFound):
        asr.ENGINES["fixture"].transcribe(
            synth_set.path("wide"), model=None, language=None, config=tool_config
        )


def test_gate_moves_an_early_word_to_the_onset() -> None:
    words = [
        Word(word="first", start=1.36, end=1.60),
        Word(word="second", start=1.70, end=2.10),
        Word(word="far", start=9.0, end=9.3),
    ]
    out, gated = tr.gate_words(words, [(1.735, 2.4), (4.0, 5.0)])
    assert gated == 2
    assert out[0].start == pytest.approx(1.735)
    assert out[0].asr_start == pytest.approx(1.36)
    assert out[0].end > out[0].start
    assert out[1].end == pytest.approx(2.4)
    assert out[2].start == 9.0 and out[2].asr_start is None


def test_silent_spans_find_digital_zero_and_low_level() -> None:
    sr = 16000
    rng = np.random.default_rng(0)
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    quiet = 10 ** (-80 / 20) * rng.standard_normal(2 * sr)
    zeros = np.zeros(sr // 2)
    samples = np.concatenate([tone, quiet, zeros, tone]).astype(np.float32)
    spans = tr.silent_spans(samples, sr)
    kinds = [(s.kind, round(s.start, 1), round(s.end, 1)) for s in spans]
    assert ("digital_silence", 3.0, 3.5) in kinds
    below = [s for s in spans if s.kind == "below_floor"]
    assert below and below[0].start <= 1.25 and below[0].end >= 2.75
    assert all(isinstance(s, SilentSpan) for s in spans)
    band = tr.speech_band_db(samples, sr)
    assert band.max() > tr.FLOOR_DB


def test_whisper_cpp_json_is_parsed_into_phrases() -> None:
    doc = {
        "result": {"language": "en"},
        "transcription": [
            {
                "offsets": {"from": 0, "to": 400},
                "text": " Hello",
                "tokens": [{"text": " Hello", "p": 0.9}],
            },
            {
                "offsets": {"from": 400, "to": 900},
                "text": " world.",
                "tokens": [{"text": " world", "p": 0.8}, {"text": "[_TT_45]", "p": 0.1}],
            },
            {
                "offsets": {"from": 2500, "to": 2900},
                "text": " Again",
                "tokens": [{"text": " Again", "p": 0.7}],
            },
        ],
    }
    segments, language = whisper_cpp.parse_full_json(doc)
    assert language == "en"
    assert [s.text for s in segments] == ["Hello world.", "Again"]
    assert segments[0].words[1].probability == pytest.approx(0.8)
    assert segments[1].start == pytest.approx(2.5)


def test_load_and_cached_transcript(synth_set: SynthSet, tool_config: Config) -> None:
    assert tr.cached_transcript(synth_set.path("speech"), tool_config) is None
    t = tr.transcribe_file(synth_set.path("speech"), config=tool_config, engine="fixture")
    hit = tr.cached_transcript(synth_set.path("speech"), tool_config)
    assert hit is not None and hit.all_words() == t.all_words()
    relative = tr.cached_transcript(Path("audio/speech.wav"), tool_config)
    assert relative is not None and relative.source == "audio/speech.wav"
    fixture = tr.load_transcript(synth_set.root / "fixtures" / "talk.words.json")
    assert len(fixture.all_words()) == 14 and fixture.source == "clips/talk.mp4"
    with pytest.raises(NotFound):
        tr.load_transcript(synth_set.root / "fixtures" / "missing.json")


def test_no_audio_file_raises_no_audio(synth_set: SynthSet, tool_config: Config) -> None:
    with pytest.raises(InvalidInput) as info:
        tr.transcribe_file(synth_set.path("photo_landscape"), config=tool_config, engine="fixture")
    assert info.value.code == "no_audio"


def test_flag_lines_share_the_budget_over_many_flagged_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    ff.run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:sample_rate=16000:duration=1",
            "-c:a",
            "pcm_s16le",
            str(media / "take_with_a_long_descriptive_name_00.wav"),
        ]
    )
    for i in range(1, 30):
        (media / f"take_with_a_long_descriptive_name_{i:02d}.wav").write_bytes(
            (media / "take_with_a_long_descriptive_name_00.wav").read_bytes()
        )
    engine = ScriptedEngine("scripted", [_seg(0, [("Thank", 0.1, 0.4), ("you.", 0.4, 0.8)], 0.2)])
    monkeypatch.setitem(asr.ENGINES, engine.name, engine)
    config = explicit_config([media], tmp_path / "out", base_dir=tmp_path, env={})
    ctx = ToolContext.create(config, surface="test")
    env = call_tool(
        "transcribe", {"paths": ["media"], "engine": "scripted", "budget_tokens": 200}, ctx
    )
    assert env.status == "ok", env.error
    out = env.result_as(TranscribeOutput)
    assert out.count == 30
    assert out.flags and "more file(s) need a look" in out.flags[-1]
    assert len(out.flags) <= 20
    assert json_tokens(env.to_compact_dict()) <= 200 + 250


def test_unreadable_files_are_not_media(synth_set: SynthSet, tool_config: Config) -> None:
    junk = synth_set.root / "clips" / "junk.mp4"
    junk.write_bytes(b"\x00\x01not a media file" * 64)
    try:
        ctx = ToolContext.create(tool_config, surface="test")
        env = call_tool("transcribe", {"paths": ["clips/junk.mp4"], "engine": "fixture"}, ctx)
        assert env.status == "error" and env.error is not None
        assert env.error.code == "not_media"
        mixed = call_tool(
            "transcribe", {"paths": ["clips/junk.mp4", "clips/talk.mp4"], "engine": "fixture"}, ctx
        )
        assert mixed.status == "ok"
        assert any("ffprobe cannot read" in w for w in mixed.warnings)
    finally:
        junk.unlink()


def test_faster_whisper_folder_without_tokenizer_is_not_on_disk(
    synth_set: SynthSet, tool_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "fw-model"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"0")
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(fw_engine, "module_present", lambda name: True)
    with pytest.raises(Unavailable) as info:
        tr.transcribe_file(
            synth_set.path("talk"), config=tool_config, engine="faster-whisper", model=str(folder)
        )
    assert info.value.feature == "asr-model"
    (folder / "tokenizer.json").write_text("{}")
    assert fw_engine._local_folder(str(folder)) == folder


def test_cancelled_call_returns_cancelled(synth_set: SynthSet, tool_config: Config) -> None:
    ctx = ToolContext.create(tool_config, surface="test", cancelled=lambda: True)
    env = call_tool("transcribe", {"paths": ["clips/talk.mp4"], "engine": "fixture"}, ctx)
    assert env.status == "error" and env.error is not None
    assert env.error.code == "cancelled"


def test_an_mlx_import_that_fails_is_unavailable_not_internal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # B1 contract note 13: inside macOS's sandbox MLX finds no Metal device and
    # its import raises; the engine must say unavailable, not internal.
    import sys

    from cutscene.core.asr import mlx_whisper as engine_mod
    from cutscene.errors import Unavailable

    monkeypatch.setattr(engine_mod.MlxWhisperEngine, "installed", lambda self: True)
    monkeypatch.setattr(engine_mod, "_local_folder", lambda model: tmp_path)
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    cfg = explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    with pytest.raises(Unavailable) as caught:
        engine_mod.MlxWhisperEngine().transcribe(
            tmp_path / "a.wav", model=None, language=None, config=cfg
        )
    assert caught.value.feature == "asr" and "faster-whisper" in (caught.value.fix or "")
