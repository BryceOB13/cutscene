"""Checks on a rendered carousel folder: the earlier harness's twelve carousel checks, the grade spread and the person box.

:func:`check_post` reads ``post.json``, the slides (``NN_<slide id>.jpg``) and
``receipt.json`` in a folder and returns a ``checks/1`` report. Check names
are ``photo_<name>``:

=============================  =========  =================================================================
check                          layer      passes when
=============================  =========  =================================================================
``photo_post_json``            delivery   post.json exists and parses as post/1
``photo_slide_count``          brief      the slide count is within the spec
``photo_sizes``                delivery   every slide file exists and is a JPEG at the spec's size
``photo_sources_and_crops``    content    every crop is inside its photo at the post's shape, and the slide's
                                          pixels match that crop of the photo
``photo_cover``                brief      the cover names a slide whose file exists
``photo_caption``              brief      the caption has 1 to ``caption_max_chars`` characters and at most
                                          ``hashtags_max`` hashtags
``photo_alt_text``             brief      every slide has alt text of 10 or more characters
``photo_grade_recipe``         brief      every slide names a look that exists, passes the allowlist and
                                          holds a LUT or a filter, and the receipt applied that look
``photo_storyboard``           brief      the storyboard has ``storyboard_min_beats`` lines or more
``photo_brand_voice``          brief      no term the brief lists appears in the caption, alt text or tags;
                                          only in a set that lists terms in ``params.terms``
``photo_report``               brief      REPORT.md holds 200 bytes or more (soft in the default set)
``photo_originals_untouched``  content    every source still has the sha256 the receipt recorded
``photo_delta_e_spread``       content    every slide's grade is within ``max_delta_e`` (CIEDE2000) of the
                                          set's median grade
``photo_person_box``           content    no crop cuts a person or a face the source shows (needs OpenCV;
                                          soft in the default set)
=============================  =========  =================================================================

How the grade spread is measured. A grade is what the slide's pixels did to
the source crop's pixels, not what the photo shows, so a red coat and a blue
coat under one grade measure the same. For each slide the source crop and the
slide are reduced to 160 px wide, and a per-channel quadratic map from source
to slide (seven terms per channel, ridge-pulled toward no change where the
photo has no data) is fitted by least squares. Each slide's map is applied to
the 24 patches of a color checker, the patches go to CIELAB with M6's
``lab_patch``, and each slide's distance from the set is the mean CIEDE2000
(M6's ``delta_e2000``) of its patches from the per-patch median of all slides.
The check reports the largest distance.

How the crop match is measured. The slide and the source crop are reduced to
160 px wide, turned to luma, and their fine detail (luma minus a blur of
radius 4 px, which removes a vignette and any tone curve) is correlated. A
slide that shows its crop correlates near 1 under any color grade; a slide cut
from another place or another photo stays far below ``min_match`` (0.8).
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from cutscene.errors import CutsceneError, InvalidInput, install_hint
from cutscene.photo.decode import file_sha256, open_image
from cutscene.photo.render import (
    ALT_TEXT_MIN_CHARS,
    PhotoReceipt,
    aspect_ok,
    load_post,
    load_receipt,
    pack_for_post,
    slide_crop,
    slide_file_name,
)
from cutscene.schemas.base import Model
from cutscene.schemas.checks import CheckReport, CheckResult
from cutscene.schemas.post import Post
from cutscene.schemas.task import CheckSet, CheckSetEntry, PhotoSpec, Spec, check_set_sha256
from cutscene.schemas.tools import LINE_LIMIT, CheckProblem

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "COLOR_CHECKER",
    "PHOTO_CHECKS",
    "CheckLine",
    "PhotoCheckOutput",
    "check_output",
    "check_post",
    "checks_detail",
    "grade_spread",
    "person_detector",
    "photo_check_set",
    "write_check_report",
]

Layer = Literal["delivery", "content", "brief", "style", "taste"]

PHOTO_CHECKS: dict[str, Layer] = {
    "photo_post_json": "delivery",
    "photo_slide_count": "brief",
    "photo_sizes": "delivery",
    "photo_sources_and_crops": "content",
    "photo_cover": "brief",
    "photo_caption": "brief",
    "photo_alt_text": "brief",
    "photo_grade_recipe": "brief",
    "photo_storyboard": "brief",
    "photo_brand_voice": "brief",
    "photo_report": "brief",
    "photo_originals_untouched": "content",
    "photo_delta_e_spread": "content",
    "photo_person_box": "content",
}
"""Every carousel check and its layer, in report order."""

DEFAULT_MAX_DELTA_E = 4.0
DEFAULT_MIN_MATCH = 0.8
DEFAULT_MIN_COVER = 0.9
DEFAULT_REPORT_BYTES = 200
ANALYSIS_WIDTH = 160
CV2_FIX = install_hint("reference") + " (it installs opencv-python-headless)"

COLOR_CHECKER: tuple[tuple[int, int, int], ...] = (
    (115, 82, 68),
    (194, 150, 130),
    (98, 122, 157),
    (87, 108, 67),
    (133, 128, 177),
    (103, 189, 170),
    (214, 126, 44),
    (80, 91, 166),
    (193, 90, 99),
    (94, 60, 108),
    (157, 188, 64),
    (224, 163, 46),
    (56, 61, 150),
    (70, 148, 73),
    (175, 54, 60),
    (231, 199, 31),
    (187, 86, 149),
    (8, 133, 161),
    (243, 243, 242),
    (200, 200, 200),
    (160, 160, 160),
    (122, 122, 121),
    (85, 85, 85),
    (52, 52, 52),
)
"""The 24 patches of a color checker as sRGB values (the published D65 approximations)."""


# ---------------------------------------------------------------- output models


class CheckLine(Model):
    """A passing check with what it measured, listed only when the profile asks for every check."""

    name: str = Field(description="The check's name.")
    measured: Any = Field(default=None, description="What was measured.")
    wanted: Any = Field(default=None, description="What would pass.")


class PhotoCheckOutput(Model):
    """The result of ``cutscene photo check``."""

    ok: bool = Field(description="True when every hard check that ran passed and none was skipped.")
    passed: int = Field(ge=0, description="Checks that passed.")
    failed: int = Field(default=0, ge=0, description="Checks that failed.")
    skipped: int = Field(default=0, ge=0, description="Checks that did not run.")
    total: int = Field(ge=0, description="All checks in the set.")
    check_set: str = Field(description="The set that ran, as name@version.")
    problems: list[CheckProblem] = Field(
        default_factory=list,
        description="Checks that failed or were skipped, hard ones first, at most LINE_LIMIT.",
    )
    problems_left_out: int = Field(
        default=0, ge=0, description="Problems not listed here; all are in report."
    )
    passing: list[CheckLine] = Field(
        default_factory=list,
        description="Passing checks with their measured and wanted values, when the profile lists every check.",
    )
    report: str = Field(description="Path of checks.json: every check with what it measured.")


# ---------------------------------------------------------------- the set


def photo_check_set(*, brand_terms: Sequence[str] = ()) -> CheckSet:
    """The default carousel set, ``photo@1``.

    ``photo_report`` and ``photo_person_box`` are soft: a missing REPORT.md
    or a machine without OpenCV is reported and does not fail the post.
    ``photo_brand_voice`` is in the set only when ``brand_terms`` lists terms.
    """
    entries = [
        CheckSetEntry(name="photo_post_json"),
        CheckSetEntry(name="photo_slide_count"),
        CheckSetEntry(name="photo_sizes"),
        CheckSetEntry(name="photo_sources_and_crops", params={"min_match": DEFAULT_MIN_MATCH}),
        CheckSetEntry(name="photo_cover"),
        CheckSetEntry(name="photo_caption"),
        CheckSetEntry(name="photo_alt_text"),
        CheckSetEntry(name="photo_grade_recipe"),
        CheckSetEntry(name="photo_storyboard"),
    ]
    terms = [t for t in brand_terms if t.strip()]
    if terms:
        entries.append(CheckSetEntry(name="photo_brand_voice", params={"terms": terms}))
    entries += [
        CheckSetEntry(name="photo_report", hard=False, params={"min_bytes": DEFAULT_REPORT_BYTES}),
        CheckSetEntry(name="photo_originals_untouched"),
        CheckSetEntry(name="photo_delta_e_spread", params={"max_delta_e": DEFAULT_MAX_DELTA_E}),
        CheckSetEntry(name="photo_person_box", hard=False, params={"min_cover": DEFAULT_MIN_COVER}),
    ]
    return CheckSet(name="photo", version=1, checks=entries)


# ---------------------------------------------------------------- shared state


@dataclass
class _SlideFacts:
    index: int
    slide_id: str
    file: Path
    source_id: str
    source_path: Path | None = None
    source_size: tuple[int, int] | None = None
    crop: tuple[int, int, int, int] | None = None
    problem: str | None = None
    match: float | None = None
    grade: Any = None
    people: list[tuple[float, float, float, float]] = field(default_factory=list)
    faces: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class _Ctx:
    out: Path
    config: Config
    spec: PhotoSpec
    post: Post | None
    post_problem: str
    receipt: PhotoReceipt | None
    pack: PackBundle | None
    facts: list[_SlideFacts] | None = None
    people_error: str | None = None
    want_people: bool = False


def _result(
    entry: CheckSetEntry,
    ok: bool | None,
    detail: str,
    *,
    measured: Any = None,
    wanted: Any = None,
    skipped: str | None = None,
) -> CheckResult:
    return CheckResult(
        name=entry.name,
        version=entry.version,
        layer=PHOTO_CHECKS.get(entry.name, "content"),
        ok=ok,
        hard=entry.hard,
        measured=measured,
        wanted=wanted,
        detail=detail,
        skipped=skipped if ok is None else None,
    )


def _no_post(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    return _result(entry, False, f"No post to check: {ctx.post_problem}.")


def _list(items: Sequence[str], limit: int = 4) -> str:
    shown = ", ".join(items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


# ---------------------------------------------------------------- pixel analysis


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _box_blur(values: np.ndarray, radius: int) -> np.ndarray:
    import numpy as np

    out = values
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius + 1, radius)
        padded = np.pad(out, pad, mode="edge")
        csum = np.cumsum(padded, axis=axis)
        n = out.shape[axis]
        hi = np.take(csum, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
        lo = np.take(csum, np.arange(0, n), axis=axis)
        out = (hi - lo) / float(2 * radius + 1)
    return out


def _detail_match(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of the fine detail of two RGB arrays of one size, from -1 to 1."""
    import numpy as np

    la, lb = _luma(a), _luma(b)
    ha = la - _box_blur(_box_blur(la, 2), 2)
    hb = lb - _box_blur(_box_blur(lb, 2), 2)
    ha = ha - ha.mean()
    hb = hb - hb.mean()
    denom = float(np.sqrt((ha * ha).sum() * (hb * hb).sum()))
    if denom <= 1e-9:
        return 1.0 if float(np.abs(la - lb).mean()) < 0.02 else 0.0
    return float((ha * hb).sum() / denom)


def _features(rgb: np.ndarray) -> np.ndarray:
    import numpy as np

    flat = rgb.reshape(-1, 3)
    ones = np.ones((flat.shape[0], 1))
    return np.hstack([ones, flat, flat * flat])


def _fit_grade(src: np.ndarray, out: np.ndarray) -> np.ndarray:
    """A 7 x 3 matrix mapping source features to slide colors, ridge-pulled toward no change."""
    import numpy as np

    phi = _features(src)
    y = out.reshape(-1, 3)
    identity = np.zeros((7, 3))
    identity[1, 0] = identity[2, 1] = identity[3, 2] = 1.0
    lam = 1e-3 * phi.shape[0]
    gram = phi.T @ phi + lam * np.eye(7)
    return np.linalg.solve(gram, phi.T @ y + lam * identity)


def _grade_labs(beta: np.ndarray) -> list[tuple[float, float, float]]:
    import numpy as np

    from cutscene.core.looks import lab_patch

    patches = np.asarray(COLOR_CHECKER, dtype=np.float64) / 255.0
    mapped = np.clip(_features(patches) @ beta, 0.0, 1.0)
    return [lab_patch(mapped[i].reshape(1, 1, 3), (0, 0, 1, 1)) for i in range(mapped.shape[0])]


def grade_spread(grades: Sequence[np.ndarray]) -> list[float]:
    """Each slide's mean CIEDE2000 distance from the set's median grade, given the fitted grade of each slide."""
    import numpy as np

    from cutscene.core.looks import delta_e2000

    if not grades:
        return []
    labs = np.array([_grade_labs(g) for g in grades])
    median = np.median(labs, axis=0)
    out = []
    for k in range(labs.shape[0]):
        des = [
            delta_e2000(
                (float(labs[k, i, 0]), float(labs[k, i, 1]), float(labs[k, i, 2])),
                (float(median[i, 0]), float(median[i, 1]), float(median[i, 2])),
            )
            for i in range(labs.shape[1])
        ]
        out.append(float(sum(des) / len(des)))
    return out


Box = tuple[float, float, float, float]
Detector = Callable[["Image.Image"], tuple[list[Box], list[Box]]]

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
"""OpenCV model zoo's YuNet face detector, used when OpenCV has no bundled detector (OpenCV 5 dropped HOG and the Haar cascades)."""


def yunet_path() -> Path:
    """Where the person-box check looks for the YuNet model: ``<user cache>/models/opencv/``."""
    from cutscene.config import user_cache_dir

    return user_cache_dir() / "models" / "opencv" / YUNET_FILE


def _small_gray(image: Image.Image) -> tuple[Any, float]:
    import numpy as np

    width, height = image.size
    scale = min(1.0, 800.0 / max(width, height))
    small = image.resize((max(1, round(width * scale)), max(1, round(height * scale))))
    return np.asarray(small), scale


def person_detector() -> tuple[Detector | None, str | None]:
    """A function that finds person and face boxes in a photo, or why there is none on this machine.

    OpenCV 4 gives the HOG people detector and the frontal face cascade it
    bundles. OpenCV 5 bundles neither, so faces come from YuNet when its model
    file is at :func:`yunet_path`. Boxes are ``(x, y, w, h)`` in source
    pixels; photos are searched at 800 px on the long side.
    """
    try:
        cv2: Any = importlib.import_module("cv2")
    except ImportError:
        return None, f"needs OpenCV: {CV2_FIX}"
    import numpy as np

    if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "CascadeClassifier"):
        cascade_file = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")

        def classic(image: Image.Image) -> tuple[list[Box], list[Box]]:
            rgb, scale = _small_gray(image)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            rects, weights = hog.detectMultiScale(
                gray, winStride=(8, 8), padding=(16, 16), scale=1.05
            )
            people: list[Box] = [
                (r[0] / scale, r[1] / scale, r[2] / scale, r[3] / scale)
                for r, w in zip(rects, np.asarray(weights).reshape(-1), strict=False)
                if float(w) >= 0.8
            ]
            cascade = cv2.CascadeClassifier(cascade_file)
            found = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(24, 24)
            )
            faces: list[Box] = [
                (r[0] / scale, r[1] / scale, r[2] / scale, r[3] / scale) for r in found
            ]
            return people, faces

        return classic, None
    model = yunet_path()
    if hasattr(cv2, "FaceDetectorYN") and model.is_file():

        def yunet(image: Image.Image) -> tuple[list[Box], list[Box]]:
            rgb, scale = _small_gray(image)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            detector = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.8, 0.3, 50)
            _, rows = detector.detect(bgr)
            faces: list[Box] = []
            for row in rows if rows is not None else []:
                faces.append((row[0] / scale, row[1] / scale, row[2] / scale, row[3] / scale))
            return [], faces

        return yunet, None
    version = getattr(cv2, "__version__", "?")
    return None, (
        f"OpenCV {version} bundles no person or face detector; put {YUNET_FILE} from the OpenCV model zoo "
        f"at {model}, or install opencv-python-headless 4.x"
    )


def _analyze(ctx: _Ctx) -> list[_SlideFacts]:
    """Open every source and slide once and measure the crop match, the grade and the people."""
    import numpy as np
    from PIL import Image as PILImage

    from cutscene.schemas.pack import resolve_asset

    if ctx.facts is not None:
        return ctx.facts
    post = ctx.post
    assert post is not None
    facts: list[_SlideFacts] = []
    detect: Detector | None = None
    if ctx.want_people:
        detect, ctx.people_error = person_detector()
    aw = ANALYSIS_WIDTH
    ah = max(2, round(aw * post.height / post.width))
    cache: dict[str, tuple[Image.Image, Path]] = {}
    for i, slide in enumerate(post.slides, start=1):
        fact = _SlideFacts(
            index=i,
            slide_id=slide.id,
            file=ctx.out / slide_file_name(i, slide),
            source_id=slide.source,
        )
        facts.append(fact)
        if slide.source not in post.sources:
            fact.problem = f"slide {slide.id} names unknown source {slide.source}"
            continue
        try:
            if slide.source not in cache:
                cache.clear()
                path = resolve_asset(post.sources[slide.source].path, ctx.config, ctx.pack)
                cache[slide.source] = (open_image(path), path)
            image, path = cache[slide.source]
        except CutsceneError as exc:
            fact.problem = f"source {slide.source}: {exc.message}"
            continue
        sw, sh = image.size
        fact.source_path, fact.source_size = path, (sw, sh)
        fact.crop = slide_crop(slide, sw, sh, post.width, post.height)
        x, y, w, h = fact.crop
        if detect is not None:
            try:
                fact.people, fact.faces = detect(image)
            except Exception as exc:  # noqa: BLE001 - an OpenCV failure must not stop the other checks
                ctx.people_error = f"OpenCV failed: {exc}"
        if x < 0 or y < 0 or x + w > sw or y + h > sh:
            continue
        if not fact.file.is_file():
            continue
        try:
            with PILImage.open(fact.file) as opened:
                shown = opened.convert("RGB").resize((aw, ah), PILImage.Resampling.LANCZOS)
        except (OSError, ValueError):
            continue
        base = image.crop((x, y, x + w, y + h)).resize((aw, ah), PILImage.Resampling.LANCZOS)
        a = np.asarray(base, dtype=np.float64) / 255.0
        b = np.asarray(shown, dtype=np.float64) / 255.0
        fact.match = _detail_match(a, b)
        fact.grade = _fit_grade(a, b)
    ctx.facts = facts
    return facts


# ---------------------------------------------------------------- the checks


def _check_post_json(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _result(entry, False, f"post.json is missing or invalid: {ctx.post_problem}.")
    n = len(ctx.post.slides)
    return _result(entry, True, f"post.json lists {n} slides.", measured=n)


def _check_slide_count(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    n, spec = len(ctx.post.slides), ctx.spec
    ok = spec.slides_min <= n <= spec.slides_max
    wanted = f"{spec.slides_min} to {spec.slides_max}"
    return _result(entry, ok, f"{n} slides; the task allows {wanted}.", measured=n, wanted=wanted)


def _check_sizes(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    from PIL import Image as PILImage

    if ctx.post is None:
        return _no_post(entry, ctx)
    want = (ctx.spec.width, ctx.spec.height)
    bad: list[str] = []
    icc = 0
    for i, slide in enumerate(ctx.post.slides, start=1):
        name = slide_file_name(i, slide)
        path = ctx.out / name
        if not path.is_file():
            bad.append(f"{name} is missing")
            continue
        try:
            with PILImage.open(path) as image:
                fmt, size = image.format, image.size
                icc += 1 if image.info.get("icc_profile") else 0
        except (OSError, ValueError):
            bad.append(f"{name} is not an image")
            continue
        if fmt != "JPEG" or size != want:
            bad.append(f"{name} is a {size[0]}x{size[1]} {fmt}")
    n = len(ctx.post.slides)
    wanted = f"{n} JPEGs at {want[0]}x{want[1]}"
    if bad:
        return _result(
            entry,
            False,
            "Slides off spec: " + _list(bad) + ".",
            measured=f"{n - len(bad)}/{n}",
            wanted=wanted,
        )
    return _result(
        entry,
        True,
        f"All {n} slides are {want[0]}x{want[1]} JPEGs; {icc} carry a color profile.",
        measured=f"{n}/{n}",
        wanted=wanted,
    )


def _check_sources_and_crops(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    least = float(entry.params.get("min_match", DEFAULT_MIN_MATCH))
    aspect = ctx.post.width / ctx.post.height
    bad: list[str] = []
    worst: float | None = None
    for fact in _analyze(ctx):
        if fact.problem:
            bad.append(fact.problem)
            continue
        assert fact.crop is not None and fact.source_size is not None
        x, y, w, h = fact.crop
        sw, sh = fact.source_size
        if x < 0 or y < 0 or x + w > sw or y + h > sh:
            bad.append(
                f"slide {fact.slide_id} crop {list(fact.crop)} runs outside the {sw}x{sh} photo"
            )
            continue
        if not aspect_ok(w, h, aspect):
            bad.append(f"slide {fact.slide_id} crop {list(fact.crop)} is not at the post's shape")
            continue
        if fact.match is None:
            bad.append(f"slide {fact.slide_id} has no readable file to compare")
            continue
        worst = fact.match if worst is None else min(worst, fact.match)
        if fact.match < least:
            bad.append(f"slide {fact.slide_id} matches its crop at {fact.match:.2f}")
    measured = round(worst, 3) if worst is not None else None
    wanted = f">= {least:.2f}"
    if bad:
        return _result(
            entry,
            False,
            "Slides off their sources: " + _list(bad) + ".",
            measured=measured,
            wanted=wanted,
        )
    return _result(
        entry,
        True,
        f"Every slide shows its crop of its photo; the weakest match is {worst:.2f}.",
        measured=measured,
        wanted=wanted,
    )


def _check_cover(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    ids = [s.id for s in ctx.post.slides]
    cover = ctx.post.cover if ctx.post.cover is not None else ids[0]
    if cover not in ids:
        return _result(
            entry, False, f"cover names slide {cover}, which is not in slides.", measured=cover
        )
    index = ids.index(cover)
    name = slide_file_name(index + 1, ctx.post.slides[index])
    if not (ctx.out / name).is_file():
        return _result(entry, False, f"The cover slide's file {name} is missing.", measured=cover)
    return _result(entry, True, f"The cover is slide {cover} ({name}).", measured=cover)


def _check_caption(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    post, spec = ctx.post, ctx.spec
    length = len(post.caption)
    tags = {t.lstrip("#").lower() for t in post.hashtags}
    tags |= {t.lower() for t in re.findall(r"#(\w+)", post.caption)}
    ok = 1 <= length <= spec.caption_max_chars and len(tags) <= spec.hashtags_max
    wanted = f"1 to {spec.caption_max_chars} characters, <= {spec.hashtags_max} hashtags"
    detail = f"{length} characters and {len(tags)} hashtags; the task allows {spec.caption_max_chars} and {spec.hashtags_max}."
    return _result(
        entry, ok, detail, measured={"chars": length, "hashtags": len(tags)}, wanted=wanted
    )


def _check_alt_text(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    slides = ctx.post.slides
    short = [s.id for s in slides if len("".join(s.alt.split())) < ALT_TEXT_MIN_CHARS]
    n = len(slides)
    ok = not short
    detail = (
        f"All {n} slides have alt text."
        if ok
        else f"Slides with alt text under {ALT_TEXT_MIN_CHARS} characters: {_list(short)}."
    )
    return _result(entry, ok, detail, measured=f"{n - len(short)}/{n}", wanted=f"{n}/{n}")


def _check_grade_recipe(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    from cutscene.core.looks import check_look, look_filters

    if ctx.post is None:
        return _no_post(entry, ctx)
    post = ctx.post
    bad: list[str] = []
    for slide in post.slides:
        if slide.look is None:
            bad.append(f"slide {slide.id} names no look")
            continue
        look = post.looks.get(slide.look)
        if look is None:
            bad.append(f"slide {slide.id} names missing look {slide.look}")
            continue
        if look.lut is None and not look.filters:
            bad.append(f"look {slide.look} holds no LUT and no filter")
        elif check_look(look):
            bad.append(f"look {slide.look} fails the allowlist: {check_look(look)[0][1]}")
    if ctx.receipt is not None and not bad:
        applied = {r.id: r.look for r in ctx.receipt.slides}
        recipes = {r.id: r.filters for r in ctx.receipt.looks}
        for slide in post.slides:
            if applied.get(slide.id) != slide.look:
                bad.append(
                    f"the receipt shows slide {slide.id} graded with {applied.get(slide.id)}"
                )
                continue
            assert slide.look is not None
            try:
                now = look_filters(post.looks[slide.look], config=ctx.config, pack=ctx.pack)
            except CutsceneError as exc:
                bad.append(f"look {slide.look}: {exc.message}")
                continue
            if recipes.get(slide.look) != now:
                bad.append(f"look {slide.look} changed after the render")
        bad = list(dict.fromkeys(bad))
    n = len(post.slides)
    graded = n - sum(1 for s in post.slides if s.look is None or s.look not in post.looks)
    if bad:
        return _result(
            entry,
            False,
            "Grade recipe problems: " + _list(bad) + ".",
            measured=f"{graded}/{n}",
            wanted=f"{n}/{n}",
        )
    used = sorted({s.look for s in post.slides if s.look})
    return _result(
        entry,
        True,
        f"All {n} slides are graded with {len(used)} written look(s): {_list(used)}.",
        measured=f"{n}/{n}",
        wanted=f"{n}/{n}",
    )


def _check_storyboard(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    beats, want = len(ctx.post.storyboard), ctx.spec.storyboard_min_beats
    ok = beats >= want
    return _result(
        entry,
        ok,
        f"The storyboard has {beats} lines; the task asks for {want} or more.",
        measured=beats,
        wanted=f">= {want}",
    )


def _check_brand_voice(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    raw = entry.params.get("terms") or []
    terms = [str(t) for t in raw if str(t).strip()] if isinstance(raw, list) else []
    if not terms:
        return _result(
            entry, None, "", skipped="the brief states no brand-voice terms (params.terms is empty)"
        )
    post = ctx.post
    text = " ".join([post.caption, *(s.alt for s in post.slides), *post.hashtags]).lower()
    hits = [
        t
        for t in terms
        if re.search(r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])", text)
    ]
    ok = not hits
    detail = (
        f"None of the brief's {len(terms)} terms appear."
        if ok
        else f"{len(hits)} term(s) the brief rules out appear in the copy."
    )
    return _result(entry, ok, detail, measured=len(hits), wanted=0)


def _check_report(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    least = int(entry.params.get("min_bytes", DEFAULT_REPORT_BYTES))
    path = ctx.out / "REPORT.md"
    size = path.stat().st_size if path.is_file() else 0
    ok = size >= least
    detail = f"REPORT.md holds {size} bytes; a real note needs {least} or more."
    return _result(entry, ok, detail, measured=size, wanted=f">= {least} bytes")


def _check_originals(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    from cutscene.schemas.pack import resolve_asset

    if ctx.post is None:
        return _no_post(entry, ctx)
    if ctx.receipt is None:
        return _result(
            entry,
            None,
            "",
            skipped="no receipt.json holds the sources' fingerprints; render with cutscene photo render",
        )
    recorded: dict[str, str] = {}
    for r in ctx.receipt.slides:
        recorded.setdefault(r.source, r.source_sha256)
    changed: list[str] = []
    for sid in sorted(recorded):
        src = ctx.post.sources.get(sid)
        if src is None:
            changed.append(f"{sid} (not in the post)")
            continue
        try:
            path = resolve_asset(src.path, ctx.config, ctx.pack)
            now = file_sha256(path)
        except (CutsceneError, OSError):
            changed.append(f"{sid} (missing)")
            continue
        if now != recorded[sid]:
            changed.append(sid)
    total = len(recorded)
    ok = not changed
    detail = (
        f"All {total} sources match their recorded sha256."
        if ok
        else f"{len(changed)} of {total} sources changed after the render: {_list(changed)}."
    )
    return _result(
        entry, ok, detail, measured=f"{total - len(changed)}/{total}", wanted=f"{total}/{total}"
    )


def _check_spread(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    limit = float(entry.params.get("max_delta_e", DEFAULT_MAX_DELTA_E))
    facts = [f for f in _analyze(ctx) if f.grade is not None]
    missing = len(ctx.post.slides) - len(facts)
    wanted = f"<= {limit:.1f}"
    if missing:
        return _result(
            entry,
            None,
            "",
            wanted=wanted,
            skipped=f"{missing} slide(s) could not be compared with their source crop",
        )
    spreads = grade_spread([f.grade for f in facts])
    worst = max(spreads) if spreads else 0.0
    worst_id = facts[spreads.index(worst)].slide_id if spreads else ""
    ok = worst <= limit + 1e-9
    detail = (
        f"Every slide's grade is within {worst:.1f} of the set's median (limit {limit:.1f} dE2000)."
        if ok
        else f"Slide {worst_id}'s grade is {worst:.1f} dE2000 from the set's median; the limit is {limit:.1f}."
    )
    return _result(entry, ok, detail, measured=round(worst, 2), wanted=wanted)


def _inside(box: tuple[float, float, float, float], crop: tuple[int, int, int, int]) -> float:
    bx, by, bw, bh = box
    cx, cy, cw, ch = crop
    ix = max(0.0, min(bx + bw, cx + cw) - max(bx, cx))
    iy = max(0.0, min(by + bh, cy + ch) - max(by, cy))
    area = bw * bh
    return (ix * iy) / area if area > 0 else 1.0


def _check_person_box(entry: CheckSetEntry, ctx: _Ctx) -> CheckResult:
    if ctx.post is None:
        return _no_post(entry, ctx)
    least = float(entry.params.get("min_cover", DEFAULT_MIN_COVER))
    facts = _analyze(ctx)
    if ctx.people_error:
        return _result(entry, None, "", skipped=ctx.people_error)
    bad: list[str] = []
    found = 0
    worst = 1.0
    for fact in facts:
        if fact.crop is None:
            continue
        if fact.people or fact.faces:
            found += 1
        if fact.people:
            main = max(fact.people, key=lambda b: b[2] * b[3])
            cover = _inside(main, fact.crop)
            worst = min(worst, cover)
            if cover < least:
                bad.append(f"slide {fact.slide_id} keeps {cover:.0%} of the person")
        for face in fact.faces:
            cover = _inside(face, fact.crop)
            if 0.0 < cover < 0.98:
                worst = min(worst, cover)
                bad.append(f"slide {fact.slide_id} cuts a face")
                break
    wanted = f">= {least:.2f}"
    if bad:
        return _result(
            entry,
            False,
            "Crops cut people: " + _list(bad) + ".",
            measured=round(worst, 3),
            wanted=wanted,
        )
    if not found:
        return _result(
            entry, True, "No person or face was found in the sources.", measured=None, wanted=wanted
        )
    return _result(
        entry,
        True,
        f"No crop cuts a person or a face; people were found in {found} of {len(facts)} sources.",
        measured=round(worst, 3),
        wanted=wanted,
    )


_CHECKS: dict[str, Callable[[CheckSetEntry, _Ctx], CheckResult]] = {
    "photo_post_json": _check_post_json,
    "photo_slide_count": _check_slide_count,
    "photo_sizes": _check_sizes,
    "photo_sources_and_crops": _check_sources_and_crops,
    "photo_cover": _check_cover,
    "photo_caption": _check_caption,
    "photo_alt_text": _check_alt_text,
    "photo_grade_recipe": _check_grade_recipe,
    "photo_storyboard": _check_storyboard,
    "photo_brand_voice": _check_brand_voice,
    "photo_report": _check_report,
    "photo_originals_untouched": _check_originals,
    "photo_delta_e_spread": _check_spread,
    "photo_person_box": _check_person_box,
}


def check_post(
    out_dir: Path, *, config: Config, spec: PhotoSpec, check_set: CheckSet | None = None
) -> CheckReport:
    """Run a carousel check set on a rendered folder and return the ``checks/1`` report.

    ``out_dir`` goes through ``config.resolve_read``. ``check_set`` defaults
    to :func:`photo_check_set`. A check whose input is missing fails; it
    never drops out of the count. Raises :class:`InvalidInput` for a check
    name that is not a carousel check. Nothing is written; see
    :func:`write_check_report`.
    """
    out = config.resolve_read(out_dir, kind="dir")
    chosen = check_set if check_set is not None else photo_check_set()
    unknown = [e.name for e in chosen.checks if e.name not in _CHECKS]
    if unknown:
        raise InvalidInput(
            f"the check set {chosen.label} names checks that are not carousel checks: {', '.join(unknown)}",
            fix="use names from: " + ", ".join(PHOTO_CHECKS),
        )
    post: Post | None = None
    problem = ""
    post_path = out / "post.json"
    if post_path.is_file():
        try:
            post = load_post(json.loads(post_path.read_text(encoding="utf-8")))
        except (InvalidInput, ValueError, UnicodeDecodeError) as exc:
            problem = exc.message if isinstance(exc, InvalidInput) else f"not JSON: {exc}"
    else:
        problem = "post.json is missing"
    receipt = None
    if (out / "receipt.json").is_file():
        try:
            receipt = load_receipt(out / "receipt.json")
        except InvalidInput:
            receipt = None
    pack = None
    if post is not None and post.pack is not None:
        try:
            pack = pack_for_post(post, config)
        except CutsceneError:
            pack = None
    ctx = _Ctx(
        out=out,
        config=config,
        spec=spec,
        post=post,
        post_problem=problem,
        receipt=receipt,
        pack=pack,
        want_people=any(e.name == "photo_person_box" for e in chosen.checks),
    )
    results = [_CHECKS[e.name](e, ctx) for e in chosen.checks]
    passed = sum(1 for r in results if r.ok is True)
    failed = sum(1 for r in results if r.ok is False)
    skipped = sum(1 for r in results if r.ok is None)
    ok = all(r.ok is True for r in results if r.hard)
    return CheckReport(
        check_set=chosen.label,
        check_set_sha256=check_set_sha256(
            chosen, Spec(format="carousel", kind="photo", photo=spec)
        ),
        out_dir=config.display_path(out),
        ok=ok,
        passed=passed,
        failed=failed,
        skipped=skipped,
        total=len(results),
        checks=results,
        receipt=config.display_path(out / "receipt.json") if receipt is not None else None,
    )


def write_check_report(report: CheckReport, out_dir: Path, *, config: Config) -> Path:
    """Write ``checks.json`` beside the slides and return its path.

    When the folder is not writable (a folder inside a footage root), the
    file goes to ``<output root>/checks/<key>/checks.json``, as ``run_checks``
    does, or to the cache when no output root is set.
    """
    from cutscene.config import cache_key

    out = config.resolve_read(out_dir, kind="dir")
    target = out / "checks.json"
    if not config.can_write(target):
        key = cache_key(str(out))
        if config.output_root is not None:
            target = config.resolve_write(config.output_root / "checks" / key / "checks.json")
        else:
            target = config.cache_path("photo", key, ".checks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    tmp.replace(target)
    return target


def checks_detail(config: Config) -> Literal["failures", "all"]:
    """How many checks a result lists, from the profile (T1's ``settings(config).checks_detail``).

    Before T1's ``cutscene.profiles`` exists this is ``failures``, the value
    of the default profile.
    """
    try:
        from cutscene.profiles import settings
    except ImportError:
        return "failures"
    value = getattr(settings(config), "checks_detail", "failures")
    return "all" if value == "all" else "failures"


def check_output(
    report: CheckReport,
    report_path: Path,
    *,
    config: Config,
    detail: Literal["failures", "all"] = "failures",
) -> PhotoCheckOutput:
    """The compact result of ``photo check``: counts, at most LINE_LIMIT problems and, under ``all``, every passing check."""
    bad = [c for c in report.checks if c.ok is not True]
    bad.sort(key=lambda c: (not c.hard, report.checks.index(c)))
    problems = [
        CheckProblem(
            name=c.name,
            measured=c.measured,
            wanted=c.wanted,
            detail=c.detail if c.ok is False else (c.skipped or "skipped"),
            skipped=c.ok is None,
            soft=not c.hard,
        )
        for c in bad[:LINE_LIMIT]
    ]
    passing = (
        [
            CheckLine(name=c.name, measured=c.measured, wanted=c.wanted)
            for c in report.checks
            if c.ok is True
        ]
        if detail == "all"
        else []
    )
    return PhotoCheckOutput(
        ok=report.ok,
        passed=report.passed,
        failed=report.failed,
        skipped=report.skipped,
        total=report.total,
        check_set=report.check_set,
        problems=problems,
        problems_left_out=max(0, len(bad) - LINE_LIMIT),
        passing=passing,
        report=config.display_path(report_path),
    )
