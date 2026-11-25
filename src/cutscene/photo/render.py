"""Validate and render post/1 carousels.

A slide is made in four steps: the source photo is opened upright and in sRGB
(:func:`cutscene.photo.decode.open_image`), cropped in display orientation to
the slide's crop (snapped with ``edl.snap_crop``), resized to the post's size
with Lanczos, and graded through M6's ``apply_look``. The grade runs at the
post's size, the order the video renderer uses, so grain and sharpening read
at the size the slide is seen. Each slide is written as an sRGB JPEG with an
embedded ICC profile at quality 92 with 4:4:4 chroma, named
``NN_<slide id>.jpg`` (``NN`` is its 1-based place, two digits).

Beside the slides go ``post.json`` (the post with every crop filled in),
``receipt.json`` (format ``cutscene.photo-receipt/1``: source fingerprints,
crops, looks, output hashes) and one ``<look id>.cube`` per look the slides
use, so a reel cut from the same shoot can carry the grade. A render first
validates the post and writes nothing when it has errors. It refuses to
replace existing files without ``overwrite``; with it, slides from an earlier
render that are no longer in the post are deleted. Every file is read back
before the call returns.

Validation rules (``Issue`` shape, pointers into the post): ``unique_ids``,
``source_exists``, ``asset_exists``, ``asset_inside_roots``, ``source_kind``,
``sha256_matches``, ``crop_inside_source``, ``crop_aspect``, ``look_exists``,
``look_options``, ``cover_exists``, ``alt_text`` and the warning ``upscale``;
with a spec, ``spec_size``, ``spec_slide_count``, ``spec_caption``,
``spec_hashtags`` and ``spec_storyboard``. Odd crop values fail the schema
stage with ``crop_even_for_420``.

Error codes: ``invalid_input`` (the post does not parse, or validation found
errors), ``exists`` (a file is in the way and ``overwrite`` is false),
``readback_mismatch`` (a written file does not read back as written),
``not_media`` (a source is not a readable image), ``look_failed`` (from M6).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError

from cutscene.core.edl import Look, LookFilter, Rect, snap_crop
from cutscene.errors import (
    Contradiction,
    CutsceneError,
    InvalidInput,
    NotFound,
    PathRefused,
    Refused,
)
from cutscene.photo.decode import file_sha256, image_size, open_image, srgb_icc
from cutscene.schemas.base import Model, pointer
from cutscene.schemas.issues import issues_from_error
from cutscene.schemas.post import Post, Slide
from cutscene.schemas.task import PhotoSpec
from cutscene.schemas.tools import ISSUE_LIMIT
from cutscene.schemas.validation import Issue, ValidationReport

if TYPE_CHECKING:
    from PIL import Image

    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "COLOR_FILTERS",
    "CUBE_SIZE",
    "JPEG_QUALITY",
    "RECEIPT_SCHEMA",
    "LookReceipt",
    "PhotoReceipt",
    "PhotoRenderOutput",
    "PostResult",
    "SlideReceipt",
    "aspect_ok",
    "export_cube",
    "fit_crop",
    "load_post",
    "load_receipt",
    "pack_for_post",
    "render_post",
    "slide_crop",
    "slide_file_name",
    "slide_image",
    "validate_post",
]

JPEG_QUALITY = 92
"""JPEG quality of every slide."""

CUBE_SIZE = 33
"""Lattice points per side of an exported .cube LUT."""

RECEIPT_SCHEMA = "cutscene.photo-receipt/1"
"""Format name of a photo render's ``receipt.json``. An internal format, like the probe cache entries."""

COLOR_FILTERS: frozenset[str] = frozenset(
    {"eq", "curves", "colorbalance", "colortemperature", "hue", "vibrance"}
)
"""Look filters that change color only, the ones a .cube LUT can hold. unsharp, vignette, noise and gblur depend on a pixel's neighbors or position."""

ALT_TEXT_MIN_CHARS = 10
"""Fewest characters, not counting spaces, that alt text must have."""

READBACK_MAX_ERROR = 2.0
"""Most mean absolute difference, in 8-bit levels, between the 8x8 block means of a slide as graded and as decoded from its JPEG.

Block means are what JPEG keeps: grain from a ``noise`` look at strength 20
decodes about 4.8 levels off per pixel at quality 92 but within 0.3 levels per
block, while a picture shifted by one block or swapped for another is off by
several levels. The per-pixel figure is still reported as ``jpeg_error_max``.
"""

_PARALLEL_SLIDES = 4
_SLIDE_FILE = re.compile(r"^[0-9]{2}_[A-Za-z][A-Za-z0-9_]{0,63}\.jpg$")


# ---------------------------------------------------------------- models


class SlideReceipt(Model):
    """One rendered slide: where it came from and what was written."""

    index: int = Field(ge=1, description="1-based place in the carousel.")
    id: str = Field(description="The slide's id.")
    file: str = Field(description="The slide's file name inside the output folder.")
    source: str = Field(description="Id of the source photo.")
    source_path: str = Field(description="The source as the configuration displays it.")
    source_sha256: str = Field(description="sha256 of the source file at render time.")
    source_size: tuple[int, int] = Field(
        description="Display size of the source: width, height after EXIF orientation."
    )
    crop: tuple[int, int, int, int] = Field(
        description="The crop applied: [x, y, w, h] in source pixels in display orientation."
    )
    look: str | None = Field(default=None, description="Id of the look applied, if any.")
    sha256: str = Field(description="sha256 of the written JPEG.")
    width: int = Field(description="Width of the slide.")
    height: int = Field(description="Height of the slide.")


class LookReceipt(Model):
    """One look as applied."""

    id: str = Field(description="The look's id in the post.")
    intent: str = Field(description="The look's intent.")
    lut: str | None = Field(default=None, description="The LUT the look names, if any.")
    filters: list[str] = Field(
        default_factory=list, description="The ffmpeg filter strings applied, in order."
    )
    cube: str | None = Field(default=None, description="File name of the exported .cube LUT.")
    cube_leaves_out: list[str] = Field(
        default_factory=list,
        description="Filters the .cube cannot hold because they depend on position or neighbors.",
    )


class PhotoReceipt(Model):
    """What a photo render did, written as ``receipt.json`` beside the slides."""

    schema_: Literal["cutscene.photo-receipt/1"] = Field(
        default="cutscene.photo-receipt/1", alias="schema", description="Format name."
    )
    post_sha256: str = Field(description="sha256 of post.json as written.")
    title: str | None = Field(default=None, description="The post's title.")
    width: int = Field(description="Slide width.")
    height: int = Field(description="Slide height.")
    quality: int = Field(description="JPEG quality.")
    icc: str = Field(description="The color profile embedded in every slide.")
    cutscene_version: str = Field(description="The cutscene version that rendered.")
    ffmpeg_version: str = Field(description="The ffmpeg that applied the looks.")
    slides: list[SlideReceipt] = Field(description="Every slide, in order.")
    looks: list[LookReceipt] = Field(default_factory=list, description="Every look the slides use.")


class PostResult(Model):
    """What :func:`render_post` wrote."""

    out_dir: Path = Field(description="The output folder.")
    slides: list[Path] = Field(description="Slide files, in order.")
    cube: Path | None = Field(
        default=None,
        description="The .cube of the look most slides use; None when no slide has a look.",
    )
    cubes: dict[str, Path] = Field(
        default_factory=dict, description="Every exported .cube by look id."
    )
    post_json: Path = Field(description="post.json.")
    receipt: Path = Field(description="receipt.json.")
    verified: dict[str, Any] = Field(
        default_factory=dict, description="What the readback measured."
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Validation warnings, such as slides enlarged past their crop.",
    )


class PhotoRenderOutput(Model):
    """The compact result of ``cutscene photo render``. File names are relative to ``out_dir``."""

    out_dir: str = Field(description="The output folder.")
    slides: int = Field(ge=0, description="Slides written.")
    files: list[str] = Field(
        default_factory=list, description="Slide files in order, at most LINE_LIMIT."
    )
    files_left_out: int = Field(default=0, ge=0, description="Slide files not listed here.")
    cube: str | None = Field(default=None, description="The .cube LUT of the look most slides use.")
    cubes: int = Field(
        default=0,
        ge=0,
        description="How many .cube files were written, when there are more than one.",
    )
    post: str = Field(description="post.json, with every crop filled in.")


# ---------------------------------------------------------------- loading


def load_post(ref: str | Mapping[str, Any] | Post, config: Config | None = None) -> Post:
    """Load a post from a path, an inline object or a model.

    A string is a path, read through ``config.resolve_read`` when a config is
    given. Raises :class:`InvalidInput` when the file is not JSON or does not
    match post/1; ``details["issues"]`` then lists every problem with its
    pointer and fix.
    """
    if isinstance(ref, Post):
        return ref
    if isinstance(ref, str):
        path = config.resolve_read(ref, kind="file") if config is not None else Path(ref)
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise InvalidInput(f"cannot read the post {ref}: {exc.strerror or exc}") from None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InvalidInput(
                f"the post {ref} is not valid JSON: {exc}",
                fix="write the file as one JSON object with schema post/1",
            ) from None
    else:
        data = dict(ref)
    try:
        return Post.model_validate(data)
    except ValidationError as exc:
        issues = issues_from_error(Post, data, exc)
        first = issues[0] if issues else None
        raise InvalidInput(
            f"the post does not match post/1: {len(issues)} problem(s)"
            + (f"; first: {first.path or '/'} {first.message}" if first else ""),
            fix=first.fix if first else "run cutscene photo validate for the full list",
            details={"issues": [i.to_json_dict() for i in issues[:ISSUE_LIMIT]]},
        ) from None


def pack_for_post(post: Post, config: Config) -> PackBundle | None:
    """The pack the post names, loaded through M10; ``None`` when it names none."""
    if post.pack is None:
        return None
    from cutscene.packs.load import pack_for

    return pack_for(post, config)


def load_receipt(path: Path) -> PhotoReceipt:
    """Read a photo render's ``receipt.json``. Raises :class:`InvalidInput` when it does not parse."""
    try:
        return PhotoReceipt.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInput(f"cannot read the photo receipt {path}: {exc}") from None


# ---------------------------------------------------------------- crops


def aspect_ok(w: float, h: float, aspect: float) -> bool:
    """True when a crop is at a shape within 1 px: its width or height is within 1 px of what the other implies."""
    return min(abs(w - h * aspect), abs(h - w / aspect)) <= 1.0 + 1e-9


def fit_crop(rect: Rect, source_w: int, source_h: int, aspect: float) -> tuple[int, int, int, int]:
    """The nearest crop inside the source and at ``aspect``, snapped with ``edl.snap_crop``.

    The crop keeps its center; the side that is too long for the shape is
    shortened. A crop larger than the source is scaled down about its center
    until it fits and then shifted the shortest distance into the frame. Width
    and height are even, and the height is the even number nearest to what
    the width implies that fits and stays within 1 px of the shape, so the
    result passes ``crop_aspect``. This is the rule the video validator uses
    for its fixes.
    """
    sw, sh = int(source_w), int(source_h)
    max_w, max_h = sw - sw % 2, sh - sh % 2
    w, h = float(rect.w), float(rect.h)
    if h <= 0 or w <= 0:
        w, h = float(max_w), float(max_h)
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    scale = min(1.0, max_w / w, max_h / h)
    w, h = w * scale, h * scale
    ew, eh = 2, 2
    found = False
    for start in sorted(
        {2 * math.ceil(w / 2), 2 * math.floor(w / 2)}, key=lambda c: (abs(c - w), -c)
    ):
        cand = max(min(start, max_w), 2)
        while not found and cand >= 2:
            exact = cand / aspect
            heights = sorted(
                {2 * math.floor(exact / 2), 2 * math.ceil(exact / 2)},
                key=lambda c: (abs(c - exact), -c),
            )
            fitting = [c for c in heights if 2 <= c <= max_h and aspect_ok(cand, c, aspect)]
            if fitting:
                ew, eh, found = cand, fitting[0], True
            else:
                cand -= 2
        if found:
            break
    return snap_crop(Rect(rect.cx - ew / 2.0, rect.cy - eh / 2.0, ew, eh), sw, sh)


def slide_crop(
    slide: Slide, source_w: int, source_h: int, width: int, height: int
) -> tuple[int, int, int, int]:
    """The crop a slide shows: its own crop, or the largest centered rectangle of the post's shape."""
    if slide.crop is not None:
        x, y, w, h = (int(v) for v in slide.crop)
        return x, y, w, h
    return fit_crop(
        Rect(0.0, 0.0, float(source_w), float(source_h)), source_w, source_h, width / height
    )


def slide_file_name(index: int, slide: Slide) -> str:
    """``NN_<slide id>.jpg`` for the slide at 1-based place ``index``."""
    return f"{index:02d}_{slide.id}.jpg"


def _fmt_crop(crop: Sequence[float]) -> str:
    return "[" + ", ".join(str(int(v)) for v in crop) + "]"


# ---------------------------------------------------------------- validation


class _Rules:
    def __init__(self) -> None:
        self.errors: list[Issue] = []
        self.warnings: list[Issue] = []

    def error(self, path: str, rule: str, message: str, fix: str) -> None:
        self.errors.append(Issue(path=path, rule=rule, message=message, fix=fix))

    def warning(self, path: str, rule: str, message: str, fix: str) -> None:
        self.warnings.append(
            Issue(path=path, rule=rule, message=message, fix=fix, severity="warning")
        )


def _resolve_source(
    rules: _Rules, post: Post, source_id: str, config: Config, pack: PackBundle | None
) -> Path | None:
    from cutscene.schemas.pack import resolve_asset

    ref = post.sources[source_id].path
    where = pointer("sources", source_id, "path")
    try:
        return resolve_asset(ref, config, pack)
    except PathRefused as exc:
        rules.error(
            where,
            "asset_inside_roots",
            f"{ref} resolves outside the allowed roots: {exc.message}",
            exc.fix or "use a file inside a footage root, or add its folder with --root",
        )
    except NotFound:
        rules.error(
            where,
            "asset_exists",
            f"{ref} does not exist",
            f"put the photo at {ref}, or set path to a photo that exists",
        )
    except CutsceneError as exc:
        rules.error(
            where,
            "asset_exists",
            f"{ref} cannot be read: {exc.message}",
            exc.fix or "use a photo that exists",
        )
    return None


def _source_facts(
    rules: _Rules, post: Post, config: Config, pack: PackBundle | None
) -> dict[str, tuple[Path, int, int]]:
    """Path and display size of every source that resolves and reads."""
    used = {s.source for s in post.slides if s.source in post.sources}
    facts: dict[str, tuple[Path, int, int]] = {}
    for sid in sorted(used):
        path = _resolve_source(rules, post, sid, config, pack)
        if path is None:
            continue
        try:
            w, h = image_size(path)
        except InvalidInput as exc:
            rules.error(
                pointer("sources", sid, "path"),
                "source_kind",
                f"{post.sources[sid].path} is not a photo: {exc.message}",
                "use a JPEG, PNG, TIFF, WebP, HEIC or raw photo",
            )
            continue
        pinned = post.sources[sid].sha256
        if pinned is not None:
            actual = file_sha256(path)
            if actual.lower() != pinned.lower():
                rules.error(
                    pointer("sources", sid, "sha256"),
                    "sha256_matches",
                    f"{post.sources[sid].path} has sha256 {actual[:12]}..., not the {pinned[:12]}... the post pins",
                    "restore the file that was hashed, or remove sha256 to accept the file as it is now",
                )
                continue
        facts[sid] = (path, w, h)
    return facts


def _check_crop(
    rules: _Rules, index: int, slide: Slide, sw: int, sh: int, width: int, height: int
) -> None:
    if slide.crop is None:
        crop = slide_crop(slide, sw, sh, width, height)
    else:
        crop = tuple(int(v) for v in slide.crop)  # type: ignore[assignment]
    x, y, w, h = crop
    aspect = width / height
    path = pointer("slides", index, "crop")
    inside = x + w <= sw and y + h <= sh
    shaped = aspect_ok(w, h, aspect)
    if slide.crop is not None and not (inside and shaped):
        fixed = _fmt_crop(fit_crop(Rect(float(x), float(y), float(w), float(h)), sw, sh, aspect))
        if not inside:
            parts = []
            if x + w > sw:
                parts.append(f"{x + w - sw} px past the right edge")
            if y + h > sh:
                parts.append(f"{y + h - sh} px past the bottom")
            rules.error(
                path,
                "crop_inside_source",
                f"crop {_fmt_crop(crop)} runs {' and '.join(parts)} of the {sw}x{sh} photo",
                f"set crop to {fixed}",
            )
        if not shaped:
            rules.error(
                path,
                "crop_aspect",
                f"crop {_fmt_crop(crop)} is {w / h:.4f} wide per unit of height; the post's {width}x{height} is {aspect:.4f}",
                f"set crop to {fixed}",
            )
        return
    if w < width:
        rules.warning(
            path,
            "upscale",
            f"slide {slide.id} is enlarged {width / w:.2f}x from a {w}x{h} crop to {width}x{height}, so it will look soft",
            f"use a crop at least {width} px wide, or accept the softer slide",
        )


def _check_looks(rules: _Rules, post: Post, config: Config, pack: PackBundle | None) -> None:
    from cutscene.core.looks import check_look
    from cutscene.schemas.pack import resolve_asset

    used = {s.look for s in post.slides if s.look is not None}
    for look_id in sorted(post.looks):
        look = post.looks[look_id]
        problems = check_look(look)
        for rel, problem in problems:
            rel = rel if rel.startswith("/") or not rel else "/" + rel
            fix = (
                "convert the LUT to a .cube file and point lut at it"
                if rel == "/lut"
                else "remove the option, or set it to a value the message allows"
            )
            rules.error(pointer("looks", look_id) + rel, "look_options", problem, fix)
        if look.lut is not None and look_id in used and not problems:
            try:
                resolve_asset(str(look.lut), config, pack)
            except CutsceneError as exc:
                rules.error(
                    pointer("looks", look_id, "lut"),
                    "asset_exists",
                    f"the LUT {look.lut} cannot be read: {exc.message}",
                    exc.fix or "point lut at a .cube file inside the pack or a footage root",
                )


def validate_post(
    post: Post,
    *,
    config: Config,
    spec: PhotoSpec | None = None,
    pack: PackBundle | None = None,
) -> ValidationReport:
    """Every problem with a post in one pass: the rules stage, then the spec stage when a spec is given.

    Each problem is an :class:`Issue` with a pointer into the post, the rule
    and a fix that holds a value that would pass. The schema stage is
    :func:`load_post`; a :class:`Post` instance has passed it already.
    Raises :class:`cutscene.errors.Unavailable` when a source needs a decoder
    that is not installed (HEIC, raw).
    """
    rules = _Rules()
    stages: list[Literal["schema", "rules", "spec"]] = ["schema", "rules"]
    seen: dict[str, int] = {}
    for i, slide in enumerate(post.slides):
        if slide.id in seen:
            rules.error(
                pointer("slides", i, "id"),
                "unique_ids",
                f"slide id {slide.id} is used by slides {seen[slide.id]} and {i}",
                f'set id to "{slide.id}_{i + 1}"',
            )
        else:
            seen[slide.id] = i
        if slide.source not in post.sources:
            known = ", ".join(sorted(post.sources)) or "none"
            rules.error(
                pointer("slides", i, "source"),
                "source_exists",
                f"slide {slide.id} names source {slide.source}, which is not in sources",
                f"set source to one of: {known}",
            )
        if slide.look is not None and slide.look not in post.looks:
            known = ", ".join(sorted(post.looks)) or "none"
            rules.error(
                pointer("slides", i, "look"),
                "look_exists",
                f"slide {slide.id} names look {slide.look}, which is not in looks",
                f"set look to one of: {known}, or add a look named {slide.look}",
            )
        if len("".join(slide.alt.split())) < ALT_TEXT_MIN_CHARS:
            rules.error(
                pointer("slides", i, "alt"),
                "alt_text",
                f"slide {slide.id} has alt text of {len(slide.alt.strip())} characters; it must say what the image shows",
                f"write at least {ALT_TEXT_MIN_CHARS} characters describing the photo",
            )
    if post.cover is not None and post.cover not in seen:
        rules.error(
            "/cover",
            "cover_exists",
            f"cover names slide {post.cover}, which is not in slides",
            f'set cover to "{post.slides[0].id}" or another slide id',
        )
    _check_looks(rules, post, config, pack)
    facts = _source_facts(rules, post, config, pack)
    for i, slide in enumerate(post.slides):
        if slide.source in facts:
            _, sw, sh = facts[slide.source]
            _check_crop(rules, i, slide, sw, sh, post.width, post.height)
    if spec is not None:
        stages.append("spec")
        _spec_stage(rules, post, spec)
    errors = rules.errors
    warnings = rules.warnings
    first = f" First: {errors[0].path or '/'} {errors[0].rule}" if errors else ""
    summary = (
        f"{len(errors)} error{'s' if len(errors) != 1 else ''}, "
        f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''}.{first}"
    )
    return ValidationReport(
        ok=not errors, errors=errors, warnings=warnings, summary=summary, stages=stages
    )


def _hashtag_count(post: Post) -> int:
    tags = {t.lstrip("#").lower() for t in post.hashtags}
    tags |= {t.lower() for t in re.findall(r"#(\w+)", post.caption)}
    return len(tags)


def _spec_stage(rules: _Rules, post: Post, spec: PhotoSpec) -> None:
    if (post.width, post.height) != (spec.width, spec.height):
        rules.error(
            "/width",
            "spec_size",
            f"the post is {post.width}x{post.height}; the task asks for {spec.width}x{spec.height}",
            f"set width to {spec.width} and height to {spec.height}, and reshape the crops",
        )
    count = len(post.slides)
    if not spec.slides_min <= count <= spec.slides_max:
        want = spec.slides_min if count < spec.slides_min else spec.slides_max
        rules.error(
            "/slides",
            "spec_slide_count",
            f"the post has {count} slides; the task allows {spec.slides_min} to {spec.slides_max}",
            f"{'add' if count < want else 'remove'} {abs(want - count)} slide(s)",
        )
    length = len(post.caption)
    if length < 1 or length > spec.caption_max_chars:
        rules.error(
            "/caption",
            "spec_caption",
            f"the caption has {length} characters; the task allows 1 to {spec.caption_max_chars}",
            "write a caption"
            if length < 1
            else f"cut the caption to {spec.caption_max_chars} characters",
        )
    tags = _hashtag_count(post)
    if tags > spec.hashtags_max:
        rules.error(
            "/hashtags",
            "spec_hashtags",
            f"the post has {tags} hashtags, counting the caption's; the task allows {spec.hashtags_max}",
            f"keep at most {spec.hashtags_max} hashtags",
        )
    beats = len(post.storyboard)
    if beats < spec.storyboard_min_beats:
        rules.error(
            "/storyboard",
            "spec_storyboard",
            f"the storyboard has {beats} lines; the task asks for {spec.storyboard_min_beats} or more",
            f"write {spec.storyboard_min_beats - beats} more line(s), one per beat of the sequence",
        )


# ---------------------------------------------------------------- pixels


def slide_image(
    source: Image.Image,
    crop: Sequence[int],
    size: tuple[int, int],
    look: Look | None,
    *,
    config: Config,
    pack: PackBundle | None,
) -> Image.Image:
    """One slide in memory: crop the upright sRGB source, resize to ``size`` with Lanczos, then grade."""
    from PIL import Image as PILImage

    from cutscene.core.looks import apply_look

    x, y, w, h = (int(v) for v in crop)
    cut = source.crop((x, y, x + w, y + h))
    if cut.size != size:
        cut = cut.resize(size, PILImage.Resampling.LANCZOS, reducing_gap=3.0)
    if look is not None and (look.lut is not None or look.filters):
        cut = apply_look(cut, look, config=config, pack=pack)
    return cut.convert("RGB")


def _encode_jpeg(image: Image.Image, *, optimize: bool) -> bytes:
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=JPEG_QUALITY,
        subsampling=0,
        optimize=optimize,
        icc_profile=srgb_icc(),
    )
    return buffer.getvalue()


def _jpeg_bytes(image: Image.Image) -> bytes:
    """The slide as JPEG bytes, with optimized Huffman tables when they fit.

    Pillow gives the optimizing encoder a buffer of one byte per pixel at
    quality 92, and libjpeg fails ("Suspension not allowed here", printed on
    stderr) when the coded picture needs more, which a slide with heavy grain
    or fine texture at 4:4:4 can. So the slide is first coded with the
    standard tables, which stream without that buffer. Optimized tables never
    make a file larger, so when the standard file fits the buffer with 64 KiB
    to spare the optimized one is coded and returned; otherwise the standard
    one is. Both carry the same pixels, and the choice depends only on the
    picture, so renders stay byte-identical.
    """
    standard = _encode_jpeg(image, optimize=False)
    width, height = image.size
    if len(standard) + (64 << 10) <= width * height:
        return _encode_jpeg(image, optimize=True)
    return standard


def _block_error(a: Any, b: Any, block: int = 8) -> float:
    """Mean absolute difference of the ``block`` x ``block`` means of two equal-size RGB arrays."""
    import numpy as np

    h = (a.shape[0] // block) * block
    w = (a.shape[1] // block) * block
    if h == 0 or w == 0:
        return float(np.abs(a.astype(np.float64) - b).mean())

    def means(x: Any) -> Any:
        return (
            x[:h, :w]
            .astype(np.float64)
            .reshape(h // block, block, w // block, block, -1)
            .mean(axis=(1, 3))
        )

    return float(np.abs(means(a) - means(b)).mean())


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _color_look(look: Look) -> tuple[Look, list[str]]:
    kept: list[LookFilter] = [f for f in look.filters if str(f.name) in COLOR_FILTERS]
    left = [str(f.name) for f in look.filters if str(f.name) not in COLOR_FILTERS]
    return look.model_copy(update={"filters": kept}), left


def export_cube(
    look: Look, path: Path, *, config: Config, pack: PackBundle | None, size: int = CUBE_SIZE
) -> Path:
    """Write a look as a 3D LUT in the .cube format and return the path.

    A lattice of ``size``\\ :sup:`3` colors is graded through ``apply_look``
    (each lattice point drawn as a 2x2 block, so chroma handling inside ffmpeg
    cannot mix neighbors) and the result is written with red changing
    fastest. Only the look's LUT and color filters go into the cube:
    ``unsharp``, ``vignette``, ``noise`` and ``gblur`` depend on a pixel's
    neighbors or position, so they are left out and named in a comment line.
    Lattice points are graded at the nearest 8-bit level, so each value sits
    within half an 8-bit level of an exact grade. ``path`` must already be a
    writable location (callers resolve it with ``Config.resolve_write``).
    """
    import numpy as np
    from PIL import Image as PILImage

    from cutscene.core.looks import apply_look

    if not 2 <= size <= 65:
        raise InvalidInput(f"a .cube LUT size must be from 2 to 65, not {size}", fix="use size 33")
    color, left = _color_look(look)
    levels = np.rint(np.arange(size) * (255.0 / (size - 1))).astype(np.uint8)
    b, g, r = np.meshgrid(levels, levels, levels, indexing="ij")
    lattice = np.stack([r, g, b], axis=-1).reshape(size, size * size, 3)
    blocks = lattice.repeat(2, axis=0).repeat(2, axis=1)
    image = PILImage.fromarray(np.ascontiguousarray(blocks), "RGB")
    graded = (
        apply_look(image, color, config=config, pack=pack)
        if (color.lut or color.filters)
        else image
    )
    arr = np.asarray(graded.convert("RGB"), dtype=np.float64)
    means = arr.reshape(size, 2, size * size, 2, 3).mean(axis=(1, 3)) / 255.0
    lines = [
        "# Written by cutscene from a post/1 look.",
        f"# Intent: {' '.join(look.intent.split())}",
    ]
    if left:
        lines.append("# Left out (they depend on position or neighbors): " + ", ".join(left))
    lines += [
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    flat = np.clip(means.reshape(-1, 3), 0.0, 1.0)
    lines += [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in flat]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, ("\n".join(lines) + "\n").encode("utf-8"))
    return path


def _cube_points(path: Path) -> int:
    count = 0
    declared = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("LUT_3D_SIZE"):
            declared = int(line.split()[1])
        elif line and (line[0].isdigit() or line[0] == "-"):
            count += 1
    return count if count == declared**3 else -count


# ---------------------------------------------------------------- render


def _planned(post: Post) -> list[tuple[int, Slide, str]]:
    return [(i + 1, s, slide_file_name(i + 1, s)) for i, s in enumerate(post.slides)]


def _main_look(post: Post) -> str | None:
    counts: dict[str, int] = {}
    order: list[str] = []
    for s in post.slides:
        if s.look is None:
            continue
        if s.look not in counts:
            order.append(s.look)
        counts[s.look] = counts.get(s.look, 0) + 1
    if not order:
        return None
    return max(order, key=lambda k: (counts[k], -order.index(k)))


def render_post(
    post: Post,
    out_dir: Path,
    *,
    config: Config,
    pack: PackBundle | None = None,
    overwrite: bool = False,
) -> PostResult:
    """Validate the post, render every slide, write post.json, the receipt and the cubes, and read them back.

    ``out_dir`` goes through ``config.resolve_write``. Raises
    :class:`InvalidInput` (with ``details["issues"]``) when validation finds
    errors, before anything is written; :class:`Refused` with code ``exists``
    when a file is in the way and ``overwrite`` is false; and
    :class:`Contradiction` when a written file does not read back as written.
    """
    import numpy as np
    from PIL import Image as PILImage

    from cutscene import __version__
    from cutscene.core import ffmpeg as ff
    from cutscene.core.looks import look_filters

    if pack is None:
        pack = pack_for_post(post, config)
    report = validate_post(post, config=config, pack=pack)
    if not report.ok:
        first = report.errors[0]
        raise InvalidInput(
            f"the post has {len(report.errors)} error(s); first: {first.path or '/'} {first.message}",
            fix=first.fix,
            details={"issues": [i.to_json_dict() for i in report.errors[:ISSUE_LIMIT]]},
        )
    out = config.resolve_write(out_dir)
    planned = _planned(post)
    used_looks = sorted({s.look for s in post.slides if s.look is not None})
    names = [name for _, _, name in planned] + ["post.json", "receipt.json"]
    names += [f"{look_id}.cube" for look_id in used_looks]
    if not overwrite:
        existing = [n for n in names if (out / n).exists()]
        if existing:
            raise Refused(
                f"{len(existing)} file(s) already exist in {config.display_path(out)}, such as {existing[0]}",
                code="exists",
                fix="pass overwrite (--overwrite) to replace them, or choose a new output folder",
                details={"files": existing[:8]},
            )
    out.mkdir(parents=True, exist_ok=True)
    if overwrite:
        keep = set(names)
        for stale in out.glob("*.jpg"):
            if _SLIDE_FILE.match(stale.name) and stale.name not in keep:
                stale.unlink()

    from cutscene.schemas.pack import resolve_asset

    size = (post.width, post.height)
    sources: dict[str, tuple[Path, str]] = {}
    for sid in sorted({s.source for s in post.slides}):
        path = resolve_asset(post.sources[sid].path, config, pack)
        sources[sid] = (path, file_sha256(path))

    def one(item: tuple[int, Slide, str]) -> tuple[SlideReceipt, float, float, bool]:
        index, slide, name = item
        path, sha = sources[slide.source]
        image = open_image(path)
        sw, sh = image.size
        crop = slide_crop(slide, sw, sh, *size)
        look = post.looks.get(slide.look) if slide.look is not None else None
        graded = slide_image(image, crop, size, look, config=config, pack=pack)
        del image
        data = _jpeg_bytes(graded)
        digest = hashlib.sha256(data).hexdigest()
        target = out / name
        _write_atomic(target, data)
        with PILImage.open(target) as back:
            back_ok = (
                back.format == "JPEG" and back.size == size and bool(back.info.get("icc_profile"))
            )
            decoded = np.asarray(back.convert("RGB"), dtype=np.int16)
        back_ok = back_ok and file_sha256(target) == digest
        wanted = np.asarray(graded, dtype=np.int16)
        error = float(np.abs(decoded - wanted).mean())
        block = _block_error(decoded, wanted)
        receipt = SlideReceipt(
            index=index,
            id=slide.id,
            file=name,
            source=slide.source,
            source_path=config.display_path(path),
            source_sha256=sha,
            source_size=(sw, sh),
            crop=crop,
            look=slide.look,
            sha256=digest,
            width=size[0],
            height=size[1],
        )
        return receipt, error, block, back_ok

    workers = max(1, min(_PARALLEL_SLIDES, len(planned)))
    if workers == 1:
        made = [one(item) for item in planned]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            made = list(pool.map(one, planned))
    slide_receipts = [m[0] for m in made]

    cubes: dict[str, Path] = {}
    look_receipts: list[LookReceipt] = []
    for look_id in used_looks:
        look = post.looks[look_id]
        cube_path = export_cube(look, out / f"{look_id}.cube", config=config, pack=pack)
        cubes[look_id] = cube_path
        _, left = _color_look(look)
        look_receipts.append(
            LookReceipt(
                id=look_id,
                intent=look.intent,
                lut=str(look.lut) if look.lut is not None else None,
                filters=look_filters(look, config=config, pack=pack),
                cube=cube_path.name,
                cube_leaves_out=left,
            )
        )

    filled = post.model_copy(
        update={
            "slides": [
                s.model_copy(update={"crop": r.crop})
                for s, r in zip(post.slides, slide_receipts, strict=True)
            ]
        }
    )
    post_text = filled.to_json()
    post_path = out / "post.json"
    _write_atomic(post_path, post_text.encode("utf-8"))
    try:
        ffmpeg_version = ff.capabilities().version
    except CutsceneError:
        ffmpeg_version = "unknown"
    receipt = PhotoReceipt(
        post_sha256=hashlib.sha256(post_text.encode("utf-8")).hexdigest(),
        title=post.title,
        width=post.width,
        height=post.height,
        quality=JPEG_QUALITY,
        icc="sRGB (LittleCMS built-in)",
        cutscene_version=__version__,
        ffmpeg_version=ffmpeg_version,
        slides=slide_receipts,
        looks=look_receipts,
    )
    receipt_path = out / "receipt.json"
    _write_atomic(receipt_path, receipt.to_json().encode("utf-8"))

    # Readback: every file parses and matches what was written.
    problems: list[str] = []
    errors = [m[1] for m in made]
    blocks = [m[2] for m in made]
    bad_files = [r.file for r, (_, _, _, ok) in zip(slide_receipts, made, strict=True) if not ok]
    if bad_files:
        problems.append(
            f"{len(bad_files)} slide(s) do not read back as the {size[0]}x{size[1]} JPEG with a profile that was written: {bad_files[0]}"
        )
    worst = max(errors) if errors else 0.0
    worst_block = max(blocks) if blocks else 0.0
    if worst_block > READBACK_MAX_ERROR:
        problems.append(
            f"a slide's 8x8 block means decode {worst_block:.1f} levels away from the graded picture"
        )
    try:
        reread = load_post(json.loads(post_path.read_text(encoding="utf-8")))
        if [s.crop for s in reread.slides] != [s.crop for s in filled.slides]:
            problems.append("post.json reads back with different crops")
    except (InvalidInput, ValueError, OSError) as exc:
        problems.append(f"post.json does not read back: {exc}")
    try:
        if len(load_receipt(receipt_path).slides) != len(slide_receipts):
            problems.append("receipt.json reads back with a different slide count")
    except InvalidInput as exc:
        problems.append(exc.message)
    bad_cubes = [p.name for p in cubes.values() if _cube_points(p) != CUBE_SIZE**3]
    if bad_cubes:
        problems.append(f"{bad_cubes[0]} does not hold {CUBE_SIZE**3} lattice points")
    verified: dict[str, Any] = {
        "slides": len(slide_receipts) - len(bad_files),
        "size": f"{size[0]}x{size[1]}",
        "icc": len(slide_receipts) - len(bad_files),
        "jpeg_error_max": round(worst, 2),
        "block_error_max": round(worst_block, 2),
        "cubes": len(cubes) - len(bad_cubes),
    }
    main = _main_look(post)
    result = PostResult(
        out_dir=out,
        slides=[out / r.file for r in slide_receipts],
        cube=cubes.get(main) if main is not None else None,
        cubes=cubes,
        post_json=post_path,
        receipt=receipt_path,
        verified=verified,
        warnings=[f"{w.path} {w.rule}: {w.message}" for w in report.warnings],
    )
    if problems:
        raise Contradiction(
            "the render finished but the readback disagrees: " + "; ".join(problems),
            result=result,
            verified=verified,
            fix="render again with overwrite; if it repeats, check free disk space and the Pillow install",
        )
    return result
