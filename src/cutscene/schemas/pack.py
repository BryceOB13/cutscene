"""pack/1: a context pack's files as models.

A pack is a folder (DESIGN.md section 9)::

    packs/<name>/
      pack.toml        Pack: name, version, brand, caption, audio, edit and copy rules
      style.json       StyleTargets: numeric targets from past edits, each with a tolerance
      rules.md         house rules in plain words
      assets.json      AssetManifest: every file below with its sha256, license and source
      fonts/  logos/  looks/  templates/  music/  sfx/
      captions/        text styles: <name>.json, each a PackCaptions object
      references/      past timelines and reference renders
      notes/           past review notes in notes/1

Text styles. ``captions.style`` and a text overlay's ``style`` in edl/1 name a
style: ``plain`` and ``plate`` are built in, and ``pack:captions/<name>`` is
the file ``captions/<name>.json`` in the pack, a :class:`PackCaptions` object
whose keys override the pack's ``[captions]`` table. A style may name an HTML
``template`` that draws the text in place of the built-in renderer.

Pixel values in a pack are measured on the pack's ``canvas`` (1080 x 1920 by
default). When an edit's master has another size, every pixel value scales by
``timeline.width / canvas.width``; :meth:`PackBundle.scale_for` gives the
factor.

Module M10 loads a pack into a :class:`PackBundle`. The renderer, the caption
code and the audio graph resolve ``pack:`` paths with :meth:`PackBundle.resolve`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from cutscene.errors import InvalidInput, NotFound, PathRefused
from cutscene.schemas.base import HexColor, JsonObject, Model, Sha256
from cutscene.schemas.base import unit as _u
from cutscene.schemas.notes import Notes

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "STYLE_TARGETS",
    "AssetEntry",
    "AssetManifest",
    "Pack",
    "PackAudio",
    "PackBrand",
    "PackBundle",
    "PackCanvas",
    "PackCaptions",
    "PackCopy",
    "PackEdit",
    "PackEmphasis",
    "PackLogo",
    "PackPlate",
    "PackSafeArea",
    "PackShadow",
    "StyleSource",
    "StyleTarget",
    "StyleTargets",
    "resolve_asset",
]

_PIXELS = _u("pixels")
_PATH = _u("path")
_TEXT = _u("text")
_ENUM = _u("enum")
_COLOR = _u("hex color or brand color name")

STYLE_TARGETS: dict[str, str] = {
    "duration_s": "seconds",
    "shot_length_median_s": "seconds",
    "shot_length_iqr_s": "seconds",
    "shot_length_min_s": "seconds",
    "shot_length_max_s": "seconds",
    "cuts_per_minute": "cuts per minute",
    "cuts_on_beat_share": "fraction",
    "speed_change_share": "fraction",
    "slow_motion_share": "fraction",
    "dissolve_share": "fraction",
    "transition_length_median_s": "seconds",
    "end_card_length_s": "seconds",
    "punch_in_median": "ratio",
    "integrated_lufs": "LUFS",
    "loudness_range_lu": "LU",
    "true_peak_db": "dBTP",
    "music_under_voice_db": "dB",
    "tempo_bpm": "beats per minute",
    "opening_luma": "fraction",
    "first_word_s": "seconds",
    "caption_chars_per_line_median": "characters",
    "caption_cue_length_median_s": "seconds",
    "caption_coverage_share": "fraction",
    "pause_max_s": "seconds",
    "punch_in_share": "fraction",
    "hard_cut_share": "fraction",
    "dip_share": "fraction",
    "other_transition_share": "fraction",
    "captions_present": "boolean",
    "caption_words_per_cue_median": "words",
    "caption_gap_median_s": "seconds",
    "caption_center_y_share": "fraction",
    "caption_center_x_share": "fraction",
    "caption_line_height_share": "fraction",
    "caption_lines_per_cue_median": "lines",
    "caption_emphasis_share": "fraction",
    "graphic_present": "boolean",
    "graphic_x_share": "fraction",
    "graphic_y_share": "fraction",
    "graphic_w_share": "fraction",
    "face_center_y_share": "fraction",
    "face_height_share": "fraction",
    "luma_p5": "fraction",
    "luma_p50": "fraction",
    "luma_p95": "fraction",
    "chroma_mean": "C*ab",
    "neutral_a": "a*",
    "neutral_b": "b*",
    "music_present": "boolean",
    "time_to_first_cut_s": "seconds",
    "caption_on_first_frame": "boolean",
    "graphic_on_first_frame": "boolean",
    "end_card_present": "boolean",
    "last_word_to_end_card_s": "seconds",
}
"""Names and units of the style targets cutscene knows how to measure.

``packs.derive`` (from past timelines) and ``reference`` (from a reference
video) both write these names, so a target means the same thing whichever
produced it. The first 23 come from edit lists and renders; the rest are the
names of REFERENCE_EDITS.md section 3.3 that the reference analyzer measures on
a rendered file. A pack may carry other names; they are reported and not checked.
"""


class PackCanvas(Model):
    """The frame the pack's pixel values are measured on."""

    width: int = Field(
        default=1080, ge=16, description="Canvas width.", examples=[1080], json_schema_extra=_PIXELS
    )
    height: int = Field(
        default=1920,
        ge=16,
        description="Canvas height.",
        examples=[1920],
        json_schema_extra=_PIXELS,
    )


class PackLogo(Model):
    """The logo bug and where it sits."""

    file: str = Field(
        description="The logo image, relative to the pack folder.",
        examples=["logos/bug.png"],
        json_schema_extra=_PATH,
    )
    x: float = Field(
        description="Left edge on the canvas.", examples=[60], json_schema_extra=_PIXELS
    )
    y: float = Field(
        description="Top edge on the canvas.", examples=[350], json_schema_extra=_PIXELS
    )
    w: float = Field(
        gt=0,
        description="Width on the canvas. Height follows the image's shape.",
        examples=[180],
        json_schema_extra=_PIXELS,
    )
    on_screen: Literal["always", "never"] = Field(
        default="always",
        description="always: the logo must be on screen for the whole edit, and the logo check enforces it.",
        examples=["always"],
        json_schema_extra=_ENUM,
    )


class PackSafeArea(Model):
    """The part of the canvas that platform controls do not cover. Captions and text stay inside it."""

    top: float = Field(
        default=0.0,
        ge=0,
        description="Top edge of the safe area on the canvas.",
        examples=[220],
        json_schema_extra=_PIXELS,
    )
    bottom: float | None = Field(
        default=None,
        gt=0,
        description="Bottom edge of the safe area. Omitted: the canvas bottom.",
        examples=[1500],
        json_schema_extra=_PIXELS,
    )
    left: float = Field(
        default=0.0,
        ge=0,
        description="Left edge of the safe area.",
        examples=[60],
        json_schema_extra=_PIXELS,
    )
    right: float | None = Field(
        default=None,
        gt=0,
        description="Right edge of the safe area. Omitted: the canvas right edge.",
        examples=[1020],
        json_schema_extra=_PIXELS,
    )


class PackBrand(Model):
    """Colors, fonts, the logo and the safe area."""

    colors: dict[str, HexColor] = Field(
        default_factory=dict,
        description="Named colors. accent, ink and ground are the names the caption and card code look for.",
        examples=[{"accent": "#F2C14E", "ink": "#FFFFFF", "ground": "#000000"}],
        json_schema_extra=_u("hex color"),
    )
    fonts: dict[str, str] = Field(
        default_factory=dict,
        description="Named font files, relative to the pack folder. caption and card are the names the text code looks for.",
        examples=[{"caption": "fonts/Inter-SemiBold.ttf"}],
        json_schema_extra=_PATH,
    )
    logo: PackLogo | None = Field(
        default=None,
        description="The logo bug.",
        examples=[{"file": "logos/bug.png", "x": 60, "y": 350, "w": 180}],
        json_schema_extra=_u("none"),
    )
    safe_area: PackSafeArea = Field(
        default_factory=PackSafeArea,
        description="Where text may sit.",
        examples=[{"top": 220, "bottom": 1500}],
        json_schema_extra=_u("none"),
    )


class PackEmphasis(Model):
    """How emphasized caption words are drawn."""

    color: str = Field(
        default="accent",
        description="A brand color name or a hex color.",
        examples=["accent"],
        json_schema_extra=_COLOR,
    )
    max_per_cue: int = Field(
        default=1,
        ge=0,
        description="Most emphasized words or phrases one cue may carry.",
        examples=[1],
        json_schema_extra=_u("count"),
    )


class PackPlate(Model):
    """A filled box behind caption text."""

    color: str = Field(
        default="ground",
        description="A brand color name or a hex color.",
        examples=["ground"],
        json_schema_extra=_COLOR,
    )
    opacity: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Opacity of the box.",
        examples=[0.6],
        json_schema_extra=_u("fraction"),
    )
    pad_x: float = Field(
        default=24.0,
        ge=0,
        description="Space left and right of the text.",
        examples=[24],
        json_schema_extra=_PIXELS,
    )
    pad_y: float = Field(
        default=14.0,
        ge=0,
        description="Space above and below the text.",
        examples=[14],
        json_schema_extra=_PIXELS,
    )
    radius: float = Field(
        default=12.0, ge=0, description="Corner radius.", examples=[12], json_schema_extra=_PIXELS
    )


class PackShadow(Model):
    """A soft shadow under caption text. Offsets and blur are fractions of the text size, so the shadow scales with it."""

    color: str = Field(
        default="ground",
        description="A brand color name or a hex color.",
        examples=["ground"],
        json_schema_extra=_COLOR,
    )
    opacity: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Opacity of the shadow where the text is solid.",
        examples=[0.6],
        json_schema_extra=_u("fraction"),
    )
    dx: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Offset to the right, as a fraction of the text size. Negative moves it left.",
        examples=[0.0],
        json_schema_extra=_u("fraction of text size"),
    )
    dy: float = Field(
        default=0.04,
        ge=-1.0,
        le=1.0,
        description="Offset downward, as a fraction of the text size. Negative moves it up.",
        examples=[0.04],
        json_schema_extra=_u("fraction of text size"),
    )
    blur: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Gaussian blur radius, as a fraction of the text size. 0: a hard shadow.",
        examples=[0.1],
        json_schema_extra=_u("fraction of text size"),
    )


class PackCaptions(Model):
    """The caption style. Also the default style of text overlays."""

    font: str = Field(
        default="caption",
        description="A name from brand.fonts, or a font file relative to the pack folder.",
        examples=["caption"],
        json_schema_extra=_PATH,
    )
    size_px: float = Field(
        default=46.0,
        gt=0,
        description="Text size on the canvas.",
        examples=[46],
        json_schema_extra=_PIXELS,
    )
    center_y: float = Field(
        default=1350.0,
        ge=0,
        description="Vertical center of the caption block on the canvas.",
        examples=[1350],
        json_schema_extra=_PIXELS,
    )
    max_chars_per_line: int = Field(
        default=30,
        ge=4,
        description="Longest line allowed.",
        examples=[30],
        json_schema_extra=_u("characters"),
    )
    max_lines: int = Field(
        default=2,
        ge=1,
        le=4,
        description="Most lines one cue may take.",
        examples=[2],
        json_schema_extra=_u("lines"),
    )
    case: Literal["sentence", "upper", "lower", "as_written"] = Field(
        default="sentence",
        description="How cue text is cased when drawn.",
        examples=["sentence"],
        json_schema_extra=_ENUM,
    )
    ink: str = Field(
        default="ink",
        description="Text color: a brand color name or a hex color.",
        examples=["ink"],
        json_schema_extra=_COLOR,
    )
    outline_px: float = Field(
        default=0.0,
        ge=0,
        description="Width of an outline around each letter. 0: none.",
        examples=[0],
        json_schema_extra=_PIXELS,
    )
    outline_color: str = Field(
        default="ground",
        description="Color of the outline: a brand color name or a hex color.",
        examples=["ground"],
        json_schema_extra=_COLOR,
    )
    shadow: PackShadow | Literal["auto"] | None = Field(
        default="auto",
        description='A soft shadow under the text. "auto": a shadow in the ground color at 0.6 opacity, offset down by 0.04 of the text size and blurred by 0.10 of it, drawn only when the style has no plate. null: no shadow. An object: that shadow, with or without a plate.',
        examples=["auto", {"color": "ground", "opacity": 0.8, "dx": 0.0, "dy": 0.06, "blur": 0.0}],
        json_schema_extra=_u("none"),
    )
    align: Literal["center", "left", "right"] = Field(
        default="center",
        description="Captions: how lines sit against each other and where the block sits across the safe area (centered, against its left edge, or against its right edge). A text overlay sets its own align.",
        examples=["center"],
        json_schema_extra=_ENUM,
    )
    line_height: float = Field(
        default=1.2,
        ge=1.0,
        le=3.0,
        description="Distance from one baseline to the next, as a multiple of the text size. Never less than the font's own ascent plus descent, so lines do not overlap.",
        examples=[1.2],
        json_schema_extra=_u("multiple of text size"),
    )
    plate: PackPlate | None = Field(
        default=None,
        description="A filled box behind the text. Omitted: no box.",
        examples=[{"color": "ground", "opacity": 0.6}],
        json_schema_extra=_u("none"),
    )
    emphasis: PackEmphasis = Field(
        default_factory=PackEmphasis,
        description="How emphasized words are drawn.",
        examples=[{"color": "accent", "max_per_cue": 1}],
        json_schema_extra=_u("none"),
    )
    template: str | None = Field(
        default=None,
        description="An HTML file, relative to the pack folder, that draws the text in place of the built-in renderer. Its {{text}} placeholder receives the words; the outline, shadow and line height come from its own CSS, and it receives them as the {{outline_color}}, {{outline_px}}, {{shadow}} and {{line_height}} placeholders. Needs Chrome.",
        examples=["templates/caption-plate.html"],
        json_schema_extra=_PATH,
    )


class PackAudio(Model):
    """Loudness and mix rules."""

    lufs: float = Field(
        default=-14.0,
        ge=-40,
        le=-5,
        description="Integrated loudness target.",
        examples=[-14.0],
        json_schema_extra=_u("LUFS"),
    )
    true_peak_db: float = Field(
        default=-1.0,
        ge=-20,
        le=0,
        description="True-peak ceiling.",
        examples=[-1.0],
        json_schema_extra=_u("dBTP"),
    )
    music_under_voice_db: float = Field(
        default=12.0,
        ge=0,
        le=40,
        description="How far the music sits under the voice during speech.",
        examples=[12],
        json_schema_extra=_u("dB"),
    )
    voice_highpass_hz: float = Field(
        default=80.0,
        ge=0,
        le=400,
        description="High-pass corner on the voice.",
        examples=[80],
        json_schema_extra=_u("Hz"),
    )


class PackEdit(Model):
    """Editing rules."""

    open_on_first_word: bool = Field(
        default=False,
        description="A talking cut starts on the speaker's first word, with no silent look before it.",
        examples=[True],
        json_schema_extra=_u("boolean"),
    )
    jump_cut_punch_in: tuple[float, float] | None = Field(
        default=None,
        description="The zoom range a jump cut on one source should use, as [least, most].",
        examples=[[1.08, 1.12]],
        json_schema_extra=_u("ratio"),
    )


class PackCopy(Model):
    """Wording rules. The longer voice rules live in rules.md."""

    banned_words: list[str] = Field(
        default_factory=list,
        description="Words that may not appear in cards, overlays or captions.",
        examples=[["synergy"]],
        json_schema_extra=_TEXT,
    )
    spelling: list[str] = Field(
        default_factory=list,
        description="Names and brand words in their correct spelling. Transcripts map what was heard onto these for display.",
        examples=[["Okafor", "cutscene"]],
        json_schema_extra=_TEXT,
    )


class Pack(Model):
    """``pack.toml``: the rules of one person's or one studio's edits."""

    schema_: Literal["pack/1"] = Field(
        alias="schema",
        description="Format name and major version.",
        examples=["pack/1"],
        json_schema_extra=_ENUM,
    )
    name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$",
        description="The pack's name, which is its folder's name.",
        examples=["example-studio"],
        json_schema_extra=_u("id"),
    )
    version: str = Field(
        min_length=1,
        max_length=40,
        description="The pack's version. A date works.",
        examples=["2026.11.23"],
        json_schema_extra=_TEXT,
    )
    description: str | None = Field(
        default=None,
        max_length=400,
        description="One or two sentences on whose style this is.",
        examples=["House style of a synthetic studio, for the demo and the tests."],
        json_schema_extra=_TEXT,
    )
    canvas: PackCanvas = Field(
        default_factory=PackCanvas,
        description="The frame the pack's pixel values are measured on.",
        examples=[{"width": 1080, "height": 1920}],
        json_schema_extra=_u("none"),
    )
    brand: PackBrand = Field(
        default_factory=PackBrand,
        description="Colors, fonts, logo and safe area.",
        examples=[{"colors": {"accent": "#F2C14E"}}],
        json_schema_extra=_u("none"),
    )
    captions: PackCaptions = Field(
        default_factory=PackCaptions,
        description="The caption style.",
        examples=[{"size_px": 46, "center_y": 1350}],
        json_schema_extra=_u("none"),
    )
    audio: PackAudio = Field(
        default_factory=PackAudio,
        description="Loudness and mix rules.",
        examples=[{"lufs": -14.0}],
        json_schema_extra=_u("none"),
    )
    edit: PackEdit = Field(
        default_factory=PackEdit,
        description="Editing rules.",
        examples=[{"open_on_first_word": True}],
        json_schema_extra=_u("none"),
    )
    copy_: PackCopy = Field(
        default_factory=PackCopy,
        alias="copy",
        description="Wording rules.",
        examples=[{"banned_words": []}],
        json_schema_extra=_u("none"),
    )

    @property
    def label(self) -> str:
        """``name@version``, as receipts and run records store it."""
        return f"{self.name}@{self.version}"


class StyleTarget(Model):
    """One number a past edit shows, with how far a new edit may sit from it."""

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,59}$",
        description="What is measured. Names in STYLE_TARGETS are checked; others are reported.",
        examples=["shot_length_median_s"],
        json_schema_extra=_u("id"),
    )
    value: float = Field(
        description="The target.", examples=[2.4], json_schema_extra=_u("see unit")
    )
    tolerance: float = Field(
        ge=0,
        description="How far a new edit may be from the target, either way, and still pass.",
        examples=[0.8],
        json_schema_extra=_u("see unit"),
    )
    unit: str = Field(
        description="Unit of value and tolerance.", examples=["seconds"], json_schema_extra=_TEXT
    )
    n: int = Field(
        default=1,
        ge=1,
        description="The observations behind the value, or the member references once styles merge.",
        examples=[3],
        json_schema_extra=_u("count"),
    )
    hard: bool = Field(
        default=False,
        description="True makes the compiled check a hard check.",
        examples=[False],
        json_schema_extra=_u("boolean"),
    )
    method: str | None = Field(
        default=None,
        description="How the value was measured, such as hard_cuts/shot_lengths. None for a target from a past timeline.",
        examples=["hard_cuts/shot_lengths"],
        json_schema_extra=_TEXT,
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="How far the measurement can be trusted, 0 to 1. Under 0.3 it makes no rule. None counts as 1.0.",
        examples=[0.9],
        json_schema_extra=_u("fraction"),
    )


class StyleSource(Model):
    """One file style targets were derived from."""

    file: str = Field(
        description="The file, relative to the pack folder, or a label for a file kept elsewhere.",
        examples=["references/episode_12.otio"],
        json_schema_extra=_PATH,
    )
    kind: Literal["otio", "fcpxml", "capcut", "srt", "render", "edl"] = Field(
        description="What kind of file it is.", examples=["otio"], json_schema_extra=_ENUM
    )
    sha256: Sha256 | None = Field(
        default=None,
        description="sha256 of the file.",
        examples=["3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b"],
        json_schema_extra=_u("sha256 hex"),
    )


class StyleTargets(Model):
    """``style.json``: numeric targets from past edits or from a reference video."""

    schema_: Literal["style/1"] = Field(
        default="style/1",
        alias="schema",
        description="Format name and major version.",
        examples=["style/1"],
        json_schema_extra=_ENUM,
    )
    targets: list[StyleTarget] = Field(
        default_factory=list,
        description="The targets.",
        examples=[
            [
                {
                    "name": "shot_length_median_s",
                    "value": 2.4,
                    "tolerance": 0.8,
                    "unit": "seconds",
                    "n": 3,
                }
            ]
        ],
        json_schema_extra=_u("none"),
    )
    sources: list[StyleSource] = Field(
        default_factory=list,
        description="The files the targets came from.",
        examples=[[{"file": "references/episode_12.otio", "kind": "otio"}]],
        json_schema_extra=_u("none"),
    )

    def get(self, name: str) -> StyleTarget | None:
        """The target with this name, when the file has one."""
        for target in self.targets:
            if target.name == name:
                return target
        return None


class AssetEntry(Model):
    """One file of a pack, with where it came from and the license it is used under."""

    path: str = Field(
        description="The file, relative to the pack folder, with forward slashes.",
        examples=["sfx/whoosh_01_air.wav"],
        json_schema_extra=_PATH,
    )
    sha256: Sha256 = Field(
        description="sha256 of the file.",
        examples=["4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c"],
        json_schema_extra=_u("sha256 hex"),
    )
    role: Literal[
        "font",
        "logo",
        "look",
        "template",
        "caption_style",
        "music",
        "sfx",
        "reference",
        "note",
        "other",
    ] = Field(description="What the file is for.", examples=["sfx"], json_schema_extra=_ENUM)
    license: str = Field(
        min_length=1,
        description="The license the file is used under, as an SPDX id where one exists.",
        examples=["CC0-1.0"],
        json_schema_extra=_TEXT,
    )
    source: str = Field(
        min_length=1,
        description="Where the file came from: a URL, or how it was made.",
        examples=["Generated by cutscene from a seed."],
        json_schema_extra=_TEXT,
    )
    hit_s: float | None = Field(
        default=None,
        ge=0,
        description="For a sound effect: the hit point inside the file.",
        examples=[0.18],
        json_schema_extra=_u("seconds"),
    )
    start_gain_db: float | None = Field(
        default=None,
        description="For a sound: the gain to start from.",
        examples=[-7.0],
        json_schema_extra=_u("dB"),
    )
    bpm: float | None = Field(
        default=None,
        gt=0,
        description="For music: the tempo.",
        examples=[108.0],
        json_schema_extra=_u("beats per minute"),
    )
    notes: str = Field(
        default="",
        description="Anything else a user of the file should know.",
        examples=["Air whoosh, 0.6 s."],
        json_schema_extra=_TEXT,
    )


class AssetManifest(Model):
    """``assets.json``: every asset file of a pack. A file that is not listed here may not be used."""

    schema_: Literal["assets/1"] = Field(
        default="assets/1",
        alias="schema",
        description="Format name and major version.",
        examples=["assets/1"],
        json_schema_extra=_ENUM,
    )
    assets: list[AssetEntry] = Field(
        default_factory=list,
        description="The files.",
        examples=[
            [
                {
                    "path": "logos/bug.png",
                    "sha256": "4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c",
                    "role": "logo",
                    "license": "CC0-1.0",
                    "source": "Drawn by cutscene.",
                }
            ]
        ],
        json_schema_extra=_u("none"),
    )


class PackBundle(Model):
    """A pack loaded from disk: its folder and everything parsed from it. Built by ``cutscene.packs.load.load_pack``."""

    root: Path = Field(description="The pack's folder, as a real absolute path.")
    pack: Pack = Field(description="pack.toml.")
    style: StyleTargets = Field(
        default_factory=StyleTargets, description="style.json, or empty when the pack has none."
    )
    assets: list[AssetEntry] = Field(default_factory=list, description="assets.json.")
    rules_md: str = Field(default="", description="rules.md as text.")
    notes: list[Notes] = Field(default_factory=list, description="Every notes/1 file under notes/.")
    extra: JsonObject = Field(
        default_factory=dict, description="Anything else the loader wants to keep."
    )

    @property
    def label(self) -> str:
        return self.pack.label

    def scale_for(self, master_width: int) -> float:
        """Factor that maps the pack's pixel values onto a master of the given width."""
        return master_width / float(self.pack.canvas.width)

    def asset(self, rel_path: str) -> AssetEntry | None:
        """The manifest entry for a file, by its path relative to the pack folder."""
        wanted = rel_path.replace("\\", "/").lstrip("./")
        for entry in self.assets:
            if entry.path == wanted:
                return entry
        return None

    def color(self, name_or_hex: str, default: str = "#FFFFFF") -> str:
        """Resolve a brand color name or a hex color to ``#RRGGBB``."""
        if name_or_hex.startswith("#") and len(name_or_hex) == 7:
            return name_or_hex
        return self.pack.brand.colors.get(name_or_hex, default)

    def resolve(self, ref: str, *, must_exist: bool = True) -> Path:
        """The real path of a ``pack:<path>`` reference or a path relative to the pack folder.

        Symlinks are resolved first. A reference that leaves the pack folder
        raises :class:`cutscene.errors.PathRefused`; a missing file raises
        :class:`cutscene.errors.NotFound`.
        """
        rel = ref[len("pack:") :] if ref.startswith("pack:") else ref
        if not rel or rel.startswith(("/", "\\")) or "\x00" in rel:
            raise PathRefused(
                f"{ref} is not a path inside the pack",
                fix="write pack:<folder>/<file>, relative to the pack folder",
            )
        root = self.root.resolve()
        real = (root / rel).resolve(strict=False)
        if real != root and root not in real.parents:
            raise PathRefused(
                f"{ref} resolves outside pack {self.pack.name}",
                fix="use a file inside the pack folder",
            )
        if must_exist and not real.exists():
            raise NotFound(
                f"{ref} does not exist in pack {self.pack.name}",
                details={"pack": self.pack.name, "path": rel},
            )
        return real


def resolve_asset(ref: str, config: Config, pack: PackBundle | None = None) -> Path:
    """The real path of a file reference from an edit list or a post.

    ``pack:<path>`` resolves inside ``pack`` (:meth:`PackBundle.resolve`) and
    raises :class:`cutscene.errors.InvalidInput` when no pack is loaded. Any
    other reference is a path that goes through ``config.resolve_read``, so it
    must be inside an allowed root. The validator, the renderer, the caption
    and audio code and the connectors all resolve files through this one
    function. Raises :class:`PathRefused` or :class:`NotFound` as those do.
    """
    if ref.startswith("pack:"):
        if pack is None:
            raise InvalidInput(
                f"{ref} needs a context pack and the document names none",
                code="pack_missing",
                fix='add "pack": "<pack name>" at the top of the document',
            )
        return pack.resolve(ref)
    return config.resolve_read(ref, kind="file")
