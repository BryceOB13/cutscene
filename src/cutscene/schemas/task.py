"""Task specs, check sets and benchmark tasks.

A :class:`Spec` says what a deliverable must be. The validator reads it before
a render (its third stage) and the checks read it after. A :class:`CheckSet`
pins which checks a task runs and at which versions. A :class:`Task` is the
parsed ``tasks/<id>/task.toml`` with ``checks.toml`` merged in.

A task folder::

    tasks/<id>/
      instruction.md     the brief, with {placeholders} the runner fills from the set and the spec
      task.toml          id, version, title, family, set, pack, variants, [limits], [spec], [[rubric]], canary
      checks.toml        [spec] overrides and brief must-haves, an optional [check_set], and must_fail
      solution/edl.json  the oracle's answer on the generated test set
      broken/edl.json    a negative control that must fail the checks named in must_fail

:func:`load_task` is the one reader of that folder and :func:`load_spec` the
one reader of a spec reference; the validator, the checks and the benchmark
all call them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, ValidationError

from cutscene.config import data_dir
from cutscene.errors import InvalidInput, NotFound
from cutscene.safefs import short_path
from cutscene.schemas.base import JsonObject, Model, RationalStr, RenditionId, unit

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

if TYPE_CHECKING:
    from cutscene.config import Config

__all__ = [
    "CHECK_LAYERS",
    "FAMILIES",
    "CheckSet",
    "CheckSetEntry",
    "Limits",
    "PhotoSpec",
    "RubricDimension",
    "Spec",
    "SpecRendition",
    "Task",
    "TaskFormat",
    "Variant",
    "check_set_sha256",
    "find_task",
    "load_spec",
    "load_task",
]

TASK_ID_PATTERN = r"^[a-z][a-z0-9_]{1,39}$"

_TASKS_LISTED = 20
"""Most task ids a NotFound error lists (``LINE_LIMIT``); the rest are counted."""

TaskFormat = Literal["lineup", "ramp", "grade", "talking_head", "carousel", "revision", "free"]
Variant = Literal["lean", "guided", "tooled", "mcp", "raw"]
Family = Literal["talking_head", "aesthetic"]

FAMILIES: dict[str, str] = {
    "lineup": "aesthetic",
    "ramp": "aesthetic",
    "grade": "aesthetic",
    "carousel": "aesthetic",
    "talking_head": "talking_head",
}
"""The task family of each format. The scoreboard is printed per family. revision and free tasks set their family themselves."""
CheckLayer = Literal["delivery", "content", "brief", "style", "taste"]

CHECK_LAYERS: tuple[str, ...] = ("delivery", "content", "brief", "style", "taste")


def _all_variants() -> list[Variant]:
    return ["lean", "guided", "tooled", "mcp"]


class SpecRendition(Model):
    """One output size a task asks for."""

    id: RenditionId = Field(description="Rendition name.", examples=["9x16"])
    width: int = Field(
        ge=16, le=8192, description="Width.", examples=[1080], json_schema_extra=unit("pixels")
    )
    height: int = Field(
        ge=16, le=8192, description="Height.", examples=[1920], json_schema_extra=unit("pixels")
    )


class PhotoSpec(Model):
    """Requirements of a carousel task."""

    width: int = Field(default=1080, description="Slide width.", json_schema_extra=unit("pixels"))
    height: int = Field(default=1350, description="Slide height.", json_schema_extra=unit("pixels"))
    slides_min: int = Field(default=6, ge=1, description="Fewest slides allowed.")
    slides_max: int = Field(default=10, ge=1, description="Most slides allowed.")
    caption_max_chars: int = Field(
        default=600,
        ge=1,
        description="Longest caption allowed.",
        json_schema_extra=unit("characters"),
    )
    hashtags_max: int = Field(default=3, ge=0, description="Most hashtags allowed.")
    storyboard_min_beats: int = Field(
        default=5, ge=0, description="Fewest lines the storyboard note must have."
    )


class Spec(Model):
    """What a deliverable must be. Every limit a check or a validator rule reads lives here."""

    format: TaskFormat = Field(
        default="free",
        description="The kind of edit. Beat formats (lineup, ramp) turn on the beat rules; talking_head turns on the speech and caption rules.",
    )
    kind: Literal["video", "photo"] = Field(
        default="video", description="video for reels, photo for carousels."
    )
    fps_allowed: list[RationalStr] = Field(
        default_factory=lambda: ["30/1"],
        description="Frame rates the output may use.",
        examples=[["30/1"]],
    )
    renditions: list[SpecRendition] = Field(
        default_factory=list, description="Output sizes the task asks for. Empty: any size."
    )
    duration_min_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Shortest length allowed.",
        examples=[27.0],
        json_schema_extra=unit("seconds"),
    )
    duration_max_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Longest length allowed.",
        examples=[33.0],
        json_schema_extra=unit("seconds"),
    )

    video_codec: str = Field(default="h264", description="Required video codec.")
    pix_fmt: str = Field(default="yuv420p", description="Required pixel format.")
    color: str = Field(default="bt709", description="Required primaries, transfer and matrix tags.")
    faststart: bool = Field(default=True, description="The moov atom must come before mdat.")
    audio_codec: str = Field(default="aac", description="Required audio codec.")
    audio_sample_rate: int = Field(
        default=48000, description="Required sample rate.", json_schema_extra=unit("Hz")
    )

    lufs: float = Field(
        default=-14.0, description="Integrated loudness target.", json_schema_extra=unit("LUFS")
    )
    lufs_tolerance: float = Field(
        default=1.0,
        ge=0.0,
        description="Allowed distance from the target, either way.",
        json_schema_extra=unit("LU"),
    )
    true_peak_max_db: float = Field(
        default=-1.0, le=0.0, description="True-peak ceiling.", json_schema_extra=unit("dBTP")
    )
    max_black_s: float = Field(
        default=0.5,
        ge=0.0,
        description="Longest black stretch allowed outside declared fades and cards.",
        json_schema_extra=unit("seconds"),
    )
    max_freeze_s: float = Field(
        default=1.5,
        ge=0.0,
        description="Longest frozen stretch allowed outside cards and stills.",
        json_schema_extra=unit("seconds"),
    )

    min_real_fps: float = Field(
        default=23.976,
        ge=1.0,
        description="A segment whose slowest point shows fewer real frames per second (source rate times slowest speed) than this draws a warning. The default is the NTSC film rate, so 24000/1001 footage at full speed passes.",
        json_schema_extra=unit("frames per second"),
    )
    beat_tolerance_s: float = Field(
        default=0.07,
        ge=0.0,
        description="How close to a beat a cut must be to count as on it.",
        json_schema_extra=unit("seconds"),
    )
    cuts_on_beat_min: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Share of cuts that must be on a beat. None: not checked.",
        examples=[0.8],
        json_schema_extra=unit("fraction"),
    )
    min_distinct_sources: int | None = Field(
        default=None,
        ge=1,
        description="Fewest different sources the storyline must use (the looks of a lineup). None: not checked.",
    )
    ramp_share_min: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Share of clips that must carry a speed ramp. None: not checked.",
        json_schema_extra=unit("fraction"),
    )
    no_repeat_look: bool = Field(
        default=False, description="Two segments in a row may not use the same look."
    )
    end_card: bool = Field(default=False, description="The last segment must be a card.")

    speech_at_start_max_s: float | None = Field(
        default=None,
        ge=0.0,
        description="The first speech onset, measured from the signal, must fall within this long of frame 0. None: not checked. The house set uses 0.15.",
        examples=[0.15],
        json_schema_extra=unit("seconds"),
    )
    word_edge_clearance_s: float = Field(
        default=0.03,
        ge=0.0,
        description="A cut must be at least this far from the start and end of any word.",
        json_schema_extra=unit("seconds"),
    )
    caption_coverage_min: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Share of spoken words that must fall inside a cue that contains them. None: not checked.",
        examples=[1.0],
        json_schema_extra=unit("fraction"),
    )
    caption_sync_max_s: float = Field(
        default=0.1,
        ge=0.0,
        description="A cue must start within this long of its first word.",
        json_schema_extra=unit("seconds"),
    )
    logo_min_share: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Share of sampled frames where the pack's logo must be found. None: not checked.",
        examples=[0.99],
        json_schema_extra=unit("fraction"),
    )
    logo_tolerance_px: float = Field(
        default=8.0,
        ge=0.0,
        description="How far from the pack's position the logo may sit.",
        json_schema_extra=unit("pixels"),
    )
    music_under_voice_min_db: float | None = Field(
        default=None,
        ge=0.0,
        description="The music must sit at least this far under the voice during speech. None: not checked.",
        examples=[10.0],
        json_schema_extra=unit("dB"),
    )

    must_say: list[str] = Field(
        default_factory=list, description="Sentences that must be spoken or shown, word for word."
    )
    names_spelled: list[str] = Field(
        default_factory=list,
        description="Names that must appear with exactly this spelling wherever they are shown.",
    )
    banned_words: list[str] = Field(
        default_factory=list,
        description="Words that may not appear in cards, overlays or captions.",
    )
    require_report: bool = Field(
        default=False, description="The output folder must hold a REPORT.md."
    )
    photo: PhotoSpec | None = Field(
        default=None, description="Carousel requirements, for photo tasks."
    )
    params: JsonObject = Field(
        default_factory=dict, description="Extra knobs for task-specific checks."
    )


class CheckSetEntry(Model):
    """One check of a set, pinned to a version."""

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,39}$", description="The check's name.", examples=["true_peak"]
    )
    version: int = Field(
        default=1,
        ge=1,
        description="The check's version. A change to what a check measures or how it decides raises it.",
    )
    hard: bool = Field(
        default=True,
        description="Hard checks decide pass^k. A soft check is reported and does not fail the run.",
    )
    params: JsonObject = Field(
        default_factory=dict, description="Overrides for this check's thresholds, by name."
    )


class CheckSet(Model):
    """The checks a task runs. A revision inherits its base task's set in full and may add checks, never remove or loosen one."""

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,39}$",
        description="Name of the set. house is cutscene's default set.",
        examples=["house"],
    )
    version: int = Field(
        default=1, ge=1, description="Version of the set. Any change to its entries raises it."
    )
    origin: str | None = Field(
        default=None,
        description="Where the set comes from when it is not cutscene's own, such as fork for a set ported from an earlier harness.",
    )
    checks: list[CheckSetEntry] = Field(
        default_factory=list, description="The checks, in the order they are reported."
    )

    @property
    def label(self) -> str:
        """``name@version``, as run records store it."""
        return f"{self.name}@{self.version}"

    def entry(self, check_name: str) -> CheckSetEntry | None:
        """The entry for a check, when the set has it."""
        for item in self.checks:
            if item.name == check_name:
                return item
        return None


class Limits(Model):
    """Limits on one benchmark run. The harness enforces them itself, the same way for every CLI."""

    minutes: float = Field(
        default=60.0, gt=0.0, description="Wall-clock limit.", json_schema_extra=unit("minutes")
    )
    turns: int | None = Field(
        default=None,
        ge=1,
        description="Turn limit, counted as tool calls so it means the same for every CLI. None: no turn limit.",
    )
    usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Dollar reserve for a user's own runs: the runner asks before starting when the estimate's high end passes it. Comparison runs leave it None; their dollars are logged, not limited.",
        json_schema_extra=unit("USD"),
    )


class RubricDimension(Model):
    """One 1-to-5 score on the blind review page."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,23}$", description="Short name.", examples=["hook"])
    label: str = Field(
        description="What the reviewer is asked.", examples=["The first 2 seconds earn the stop"]
    )


class Task(Model):
    """A benchmark task: ``tasks/<id>/task.toml`` with ``checks.toml`` merged in."""

    schema_: Literal["task/1"] = Field(
        default="task/1", alias="schema", description="Format name and version."
    )
    id: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,39}$",
        description="Task id, the folder's name.",
        examples=["talking_head"],
    )
    version: int = Field(
        default=1, ge=1, description="Raised whenever the brief, the spec or the check set changes."
    )
    title: str = Field(
        description="One line a person reads in a table.",
        examples=["Talking head: one answer, captions, a music bed"],
    )
    family: Family | None = Field(
        default=None,
        description="The task family. Omitted: taken from the spec's format through FAMILIES.",
    )
    development: bool = Field(
        default=False,
        description="True for a task used to pilot a brief. It is left out of model comparisons.",
    )
    spec: Spec = Field(description="What the deliverable must be.")
    check_set: CheckSet | None = Field(
        default=None,
        description="The checks this task runs. Omitted: the house set for the spec's format (cutscene.core.checks.house_check_set).",
    )
    must_fail: list[str] = Field(
        default_factory=list,
        description="Names of the checks the negative control in broken/edl.json must fail.",
    )
    set: str = Field(default="synthetic", description="Name of the footage set the task runs on.")
    pack: str | None = Field(
        default=None, description="Context pack handed to the agent and merged into the checks."
    )
    base: str | None = Field(
        default=None, description="For a revision task: the id of the task whose cut is revised."
    )
    variants: list[Variant] = Field(
        default_factory=_all_variants,
        description="Handoff variants the task supports.",
    )
    limits: Limits = Field(default_factory=Limits, description="Caps on one run.")
    outputs: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Deliverables one run makes: 1, or more for a batch task.",
    )
    expert_time_estimate_min: float | None = Field(
        default=None,
        ge=0.0,
        description="How long an editor takes to do the task by hand.",
        json_schema_extra=unit("minutes"),
    )
    rubric: list[RubricDimension] = Field(
        default_factory=list, description="The 1-to-5 scores on the review page."
    )
    failure_tags: list[str] = Field(
        default_factory=list, description="Tags a reviewer can attach to a failed cut."
    )
    canary: str = Field(
        description="The canary line from tasks/CANARY.md. Every task file carries it."
    )


def check_set_sha256(check_set: CheckSet, spec: Spec) -> str:
    """sha256 of a check set's resolved thresholds.

    The hash covers the set's name and version, every entry (name, version,
    hard, params) in order, and the whole spec with defaults filled in, written
    as canonical JSON (sorted keys, no extra whitespace). Two runs with the
    same hash were scored by the same checks at the same thresholds. Run
    records and ``checks.json`` store it; ``regrade`` refuses to compare
    results whose hashes differ.
    """
    payload = {
        "name": check_set.name,
        "version": check_set.version,
        "checks": [entry.model_dump(mode="json") for entry in check_set.checks],
        "spec": spec.model_dump(mode="json"),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_task(task_id: str, tasks_dir: str | os.PathLike[str] | None = None) -> Path:
    """The folder of a task by id: ``<tasks_dir>/<id>``, by default among the tasks that ship with cutscene.

    Raises :class:`cutscene.errors.NotFound` with the ids that exist.
    """
    root = Path(os.fspath(tasks_dir)) if tasks_dir is not None else data_dir("tasks")
    folder = root / task_id
    if re.match(TASK_ID_PATTERN, task_id) and (folder / "task.toml").is_file():
        return folder
    known = sorted(p.parent.name for p in root.glob("*/task.toml")) if root.is_dir() else []
    shown = short_path(task_id, 60)
    listed = known[:_TASKS_LISTED]
    details: dict[str, Any] = {"task": shown, "known": listed}
    if len(known) > len(listed):
        details["known_left_out"] = len(known) - len(listed)
    raise NotFound(
        f"there is no task named {shown!r}",
        fix=("use one of: " + ", ".join(listed))
        if known
        else "no tasks are installed in this build",
        details=details,
    )


def _read_toml(path: Path) -> dict[str, Any]:
    return _parse_toml(path.read_bytes(), path.name)


def _parse_toml(raw: bytes, name: str) -> dict[str, Any]:
    try:
        data: dict[str, Any] = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise InvalidInput(f"{name} is not valid TOML: {exc}") from None
    return data


def load_task(folder: str | os.PathLike[str]) -> Task:
    """Parse a task folder: ``task.toml`` with ``checks.toml`` merged in.

    ``checks.toml`` may hold a ``[spec]`` table whose keys override
    ``task.toml``'s, a ``[check_set]`` table and a ``must_fail`` list. The id
    defaults to the folder's name. Raises :class:`NotFound` when ``task.toml``
    is missing and :class:`InvalidInput` when a file does not parse or does
    not match task/1; ``details["problems"]`` then lists every mismatch.
    """
    root = Path(os.fspath(folder))
    task_file = root / "task.toml"
    if not task_file.is_file():
        raise NotFound(f"{root.name} has no task.toml", details={"folder": root.name})
    data = _read_toml(task_file)
    checks_file = root / "checks.toml"
    if checks_file.is_file():
        extra = _read_toml(checks_file)
        unknown = sorted(set(extra) - {"spec", "check_set", "must_fail"})
        if unknown:
            raise InvalidInput(
                f"checks.toml of task {root.name} has unknown keys: {', '.join(unknown)}",
                fix="checks.toml may hold [spec], [check_set] and must_fail",
            )
        spec = dict(data.get("spec") or {})
        spec.update(extra.get("spec") or {})
        data["spec"] = spec
        for key in ("check_set", "must_fail"):
            if key in extra:
                data[key] = extra[key]
    data.setdefault("id", root.name)
    try:
        return Task.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise InvalidInput(
            f"task {root.name} has {len(problems)} problem(s): " + "; ".join(problems),
            details={"folder": root.name, "problems": problems},
        ) from None


def load_spec(ref: str | dict[str, Any], config: Config | None = None) -> Spec:
    """Resolve a spec reference: an inline spec, a spec file, or a task id.

    A mapping is the spec itself. A string that ends in ``.json`` or ``.toml``
    is a file, read through ``config.resolve_read`` when a config is given; a
    JSON file is the spec, and a TOML file is the spec or holds it in a
    ``[spec]`` table. Any other string is a task id, and the task's spec is
    returned. Raises :class:`NotFound` or :class:`InvalidInput`.
    """
    if isinstance(ref, dict):
        data: dict[str, Any] = ref
    elif ref.lower().endswith((".json", ".toml")):
        path = config.resolve_read(ref, kind="file") if config is not None else Path(ref)
        if not path.is_file():
            raise NotFound(f"spec file {ref} does not exist", details={"path": ref})
        raw = config.read_bytes(path) if config is not None else path.read_bytes()
        if path.suffix.lower() == ".json":
            try:
                loaded = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise InvalidInput(f"spec file {ref} is not valid JSON: {exc}") from None
        else:
            loaded = _parse_toml(raw, path.name)
            if isinstance(loaded.get("spec"), dict):
                loaded = loaded["spec"]
        if not isinstance(loaded, dict):
            raise InvalidInput(f"spec file {ref} must hold one object")
        data = loaded
    else:
        return load_task(find_task(ref)).spec
    try:
        return Spec.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise InvalidInput(
            f"the spec has {len(problems)} problem(s): " + "; ".join(problems),
            details={"problems": problems},
        ) from None
