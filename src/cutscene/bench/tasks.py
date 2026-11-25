"""Benchmark tasks and the handoff an agent receives.

Module B1 (docs/internals/contracts.md section 8). A task is a folder under ``tasks/``:
``task.toml`` and ``checks.toml`` (read by ``cutscene.schemas.task.load_task``),
``instruction.md`` (the task's own words, with ``{placeholders}``),
``solution/`` (the oracle's answer on the generated set) and ``broken/`` (the
negative control). ``tasks/CANARY.md`` holds the canary line every task file
carries.

The handoff is the folder an agent starts in. ``write_handoff`` writes its
``instruction.md`` (the brief: guide, job, requirements, materials, pack,
scoring and budget, all filled in), copies ``task.toml``, and for the tooled
variant adds a ``cutscene`` command and a ``cutscene.toml``. The brief is
cache-friendly (TOKEN_EFFICIENCY.md rule 17): it holds no date, time, run id,
random id, absolute path or temporary path, and the same task, pack, profile,
guide setting, budget and footage give the same bytes, so ``brief_sha256`` is
equal across the repetitions of one cell.

Arms of the experiment: ``shell`` is the ``raw`` variant, ``cli`` is
``tooled`` and ``mcp`` is ``mcp``. The guide is a separate axis: with it on,
the brief starts with ``guide_for(variant, profile)``: T1's profile guide for
``tooled`` and ``mcp`` (and the edit-list variants), ``SHELL_GUIDE`` for ``raw``.

Error codes: ``not_found``, ``invalid_input``, ``unavailable`` (T1 missing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import Field

from cutscene.config import Config, data_dir
from cutscene.errors import InvalidInput, NotFound, Unavailable
from cutscene.schemas.base import Model
from cutscene.schemas.cost import PROFILES, Profile
from cutscene.schemas.pack import PackBundle
from cutscene.schemas.task import FAMILIES, Spec, Task, Variant, find_task, load_task
from cutscene.tools.registry import ToolContext, command

from .sets import SetManifest

__all__ = [
    "BRIEF_NAME",
    "EDL_VARIANTS",
    "SHELL_GUIDE",
    "SHELL_GUIDE_SHA256",
    "Handoff",
    "canary_line",
    "canonical_profile",
    "family_of",
    "guide_for",
    "instruction",
    "list_tasks",
    "profile_label",
    "profiles_api",
    "task_folder",
    "write_handoff",
]

BRIEF_NAME = "instruction.md"
"""File name of the brief in a run folder."""

EDL_VARIANTS: frozenset[str] = frozenset({"lean", "guided", "tooled", "mcp"})
"""Variants whose deliverable is an edit list that cutscene's renderer turns into files."""

TALKING_HEAD_PACK_BUDGET = 2000
"""Tokens for the pack's part of a talking-head brief. The example brief is 1,414 of 1,500, so 2,000 keeps its corrections."""

SHELL_GUIDE = """# Editing with a shell on few tokens

Every command's output stays in your context and is re-read on every later turn. Every extra turn re-reads everything. So run few commands, keep output small, and plan once.

1. Start with one script that lists every file with its duration, frame rate, size and rotation as one line per file. Use `ffprobe -v error -show_entries` with `-of csv`, never the default output.
2. Read before you look. Print each transcript as one line per phrase with its start and end time. Do not print word-level JSON.
3. Look once per decision. Build one contact sheet per look with ffmpeg's `tile` filter, with tiles small enough that the sheet costs at most 1,650 tokens by ceil(width / 28) x ceil(height / 28): 240 px wide for 12 portrait frames, 120 px for 48. Open that one image. Do not open single frames or play video.
4. Write the whole edit plan once, as one script that renders the cut. Keep it in a file and edit that file.
5. Write one check script that prints one line per check, with the measured value and the wanted value, and prints only the failures. Run it after every render.
6. Fix everything the check script lists in one edit, then render again. Stop when nothing fails. After 4 fix rounds, stop anyway and report what still fails.
7. Render drafts at half size. Render the final once, as the last step.
8. Send long output to a file and print its last 20 lines. Search the file for what you need. Do not print the whole file.
9. Between steps, write one line.

Run ffmpeg with `-hide_banner -loglevel error -nostats`.
"""
"""The shell arm's guide, TOKEN_EFFICIENCY.md appendix B. It states the quality profile's numbers."""

SHELL_GUIDE_SHA256 = "79a38e1a843c28345dcb9c19d708b225c7bb8c7e93caa55638d14a98faf755e0"
"""The shell guide is frozen by this hash (376 o200k tokens); a test holds both."""

_PROFILE_SHORT: dict[str, Profile] = {
    "lean": "token_min",
    "quality": "quality_max",
    "max": "token_max",
    "token_min": "token_min",
    "quality_max": "quality_max",
    "token_max": "token_max",
}

_TASK_FOLDERS: dict[tuple[str, int], Path] = {}

_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")

WORKING_METHOD = (
    "Working method: list the footage and read the transcripts first; choose the clips and the order "
    "once; write the whole plan in one file; render a draft and compare it with every requirement "
    "above; fix every problem in one pass; render the final last."
)
"""The guided variant's paragraph (DESIGN.md section 11.3). lean leaves it out."""

QUALITY_LINES = (
    "Clip choice and framing are scored on this footage. A clip is a reject when it is out of focus, "
    "shaken, badly exposed, caught mid-blink or mid-turn, or shows crew, gear or an empty frame. "
    "Framing is scored by whether the subject stays inside every crop of every rendition."
)
"""What every aesthetic brief says about the hidden quality map (DESIGN.md section 5.12)."""


# ---------------------------------------------------------------- profiles (T1)


def profiles_api() -> ModuleType:
    """T1's ``cutscene.profiles``, imported on use. Raises Unavailable when this build lacks it."""
    try:
        import cutscene.profiles as profiles
    except ImportError as exc:
        raise Unavailable(
            f"cutscene.profiles is not in this build ({exc})",
            feature="profiles",
            fix="install a cutscene build that ships cutscene.profiles (module T1)",
        ) from None
    return profiles


def canonical_profile(name: str) -> Profile:
    """``lean`` or ``token_min`` to ``token_min``, and so on. T1's ``canonical`` when it is present."""
    try:
        profiles = profiles_api()
    except Unavailable:
        found = _PROFILE_SHORT.get(str(name).strip().lower())
        if found is None:
            raise InvalidInput(
                f"profile {name!r} is not one of lean, quality, max",
                fix="use one of lean, quality, max, token_min, quality_max, token_max",
            ) from None
        return found
    value: Profile = profiles.canonical(name)
    return value


def profile_label(profile: Profile) -> str:
    """``lean (token_min)``: T1's ``label`` when present, else the same form built here."""
    try:
        text: str = profiles_api().label(profile)
        return text
    except Unavailable:
        short = {v: k for k, v in _PROFILE_SHORT.items() if k in ("lean", "quality", "max")}
        return f"{short.get(profile, profile)} ({profile})"


# ---------------------------------------------------------------- tasks


def task_folder(task: Task) -> Path:
    """The folder a task was read from: remembered by ``list_tasks``, else the shipped task of that id."""
    known = _TASK_FOLDERS.get((task.id, task.version))
    if known is not None:
        return known
    return find_task(task.id)


def list_tasks(tasks_dir: Path | None = None) -> list[Task]:
    """Every task under ``tasks_dir`` (default: the tasks that ship with cutscene), sorted by id."""
    root = Path(tasks_dir) if tasks_dir is not None else data_dir("tasks")
    if not root.is_dir():
        return []
    out: list[Task] = []
    for toml in sorted(root.glob("*/task.toml")):
        task = load_task(toml.parent)
        _TASK_FOLDERS[(task.id, task.version)] = toml.parent.resolve()
        out.append(task)
    return sorted(out, key=lambda t: t.id)


def load_task_by_id(task_id: str, tasks_dir: Path | None = None) -> Task:
    """One task by id, remembered so ``task_folder`` finds it."""
    folder = find_task(task_id, tasks_dir)
    task = load_task(folder)
    _TASK_FOLDERS[(task.id, task.version)] = folder.resolve()
    return task


def family_of(task: Task) -> str | None:
    """The task's family: its own, else the one its format belongs to."""
    if task.family is not None:
        return task.family
    return FAMILIES.get(task.spec.format)


def canary_line(tasks_dir: Path | None = None) -> str:
    """The canary line from ``tasks/CANARY.md``: its first line that holds a canary GUID."""
    root = Path(tasks_dir) if tasks_dir is not None else data_dir("tasks")
    path = root / "CANARY.md"
    if not path.is_file():
        raise NotFound("tasks/CANARY.md is missing", fix="restore tasks/CANARY.md")
    for line in path.read_text(encoding="utf-8").splitlines():
        if "canary GUID" in line:
            return line.strip()
    raise InvalidInput("tasks/CANARY.md holds no line with a canary GUID")


def outputs_of(task: Task) -> int:
    """Outputs a run of the task makes: ``Task.outputs`` (docs/internals/contracts.md 8.0 item 7), else 1."""
    value = getattr(task, "outputs", 1)
    return int(value) if isinstance(value, int) and value >= 1 else 1


def deliverable_kind(task: Task) -> str:
    """``post`` for a carousel, ``revision`` for a revision, else ``edl``."""
    if task.spec.kind == "photo" or task.spec.format == "carousel":
        return "post"
    if task.base is not None or task.spec.format == "revision":
        return "revision"
    return "edl"


# ---------------------------------------------------------------- the brief


def guide_for(variant: Variant, profile: Profile) -> str:
    """The guide a handoff carries: ``SHELL_GUIDE`` for ``raw``, else T1's ``guide(profile)``."""
    if variant == "raw":
        return SHELL_GUIDE
    text: str = profiles_api().guide(profile)
    return text


def _guide_sha256(variant: Variant, profile: Profile) -> str:
    if variant == "raw":
        return SHELL_GUIDE_SHA256
    value: str = profiles_api().guide_sha256(profile)
    return value


def _fmt(value: float | None) -> str:
    if value is None:
        return "any"
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _check_params(task: Task, pack: PackBundle | None = None) -> dict[str, dict[str, Any]]:
    """The task's check set as {check name: params}: its own set, else the house set for its spec (M8)."""
    if task.spec.kind == "photo":
        return {}
    try:
        from cutscene.core.checks.sets import check_set_for
    except ImportError:
        return {}
    chosen = check_set_for(task, task.spec, pack)
    return {entry.name: dict(entry.params) for entry in chosen.checks}


def _param(
    spec: Spec, params: dict[str, dict[str, Any]], check: str, key: str, default: float
) -> float:
    value = getattr(spec, key, None)
    if value is None:
        value = params.get(check, {}).get(key, default)
    return float(value)


def _spec_lines(task: Task, pack: PackBundle | None = None) -> list[str]:
    """The requirements of the task's spec and check set, one line each, with the thresholds the checks use."""
    spec = task.spec
    params = _check_params(task, pack)
    on = set(params)
    lines: list[str] = []
    if spec.renditions:
        sizes = ", ".join(f"{r.id} at {r.width}x{r.height}" for r in spec.renditions)
        lines.append(f"- Renditions: {sizes}.")
    if spec.kind == "video":
        lines.append(f"- Frame rate: {', '.join(spec.fps_allowed)}.")
    if spec.duration_min_s is not None or spec.duration_max_s is not None:
        lines.append(
            f"- Length: {_fmt(spec.duration_min_s)} to {_fmt(spec.duration_max_s)} seconds."
        )
    if spec.kind == "video":
        lines.append(
            f"- Delivery: {spec.video_codec} {spec.pix_fmt} tagged {spec.color}, {spec.audio_codec} at "
            f"{spec.audio_sample_rate} Hz, {_fmt(spec.lufs)} LUFS within {_fmt(spec.lufs_tolerance)}, "
            f"true peak at or under {_fmt(spec.true_peak_max_db)} dBTP, no clipping."
        )
        lines.append(
            f"- No black over {_fmt(spec.max_black_s)} s and no frozen picture over {_fmt(spec.max_freeze_s)} s."
        )
    if "cuts_on_beat" in on:
        share = _param(spec, params, "cuts_on_beat", "cuts_on_beat_min", 0.8)
        lines.append(
            f"- Cuts on the beat: at least {_fmt(share * 100)}% of cuts within {_fmt(spec.beat_tolerance_s)} s of a beat."
        )
    if "looks_consistent" in on:
        limit = float(
            spec.params.get("max_delta_e", params["looks_consistent"].get("max_delta_e", 4.0))
        )
        lines.append(
            f"- One grade: the center of every clip within {_fmt(limit)} dE2000 of the others that share its look."
        )
    if spec.min_distinct_sources is not None:
        lines.append(f"- At least {spec.min_distinct_sources} different source clips.")
    if spec.ramp_share_min is not None:
        lines.append(f"- At least {_fmt(spec.ramp_share_min * 100)}% of the length in speed ramps.")
    if spec.no_repeat_look:
        lines.append("- No clip's look repeats in a row.")
    if spec.end_card or "end_card" in on:
        lines.append("- End on a card.")
    if "speech_at_start" in on:
        first = _param(spec, params, "speech_at_start", "speech_at_start_max_s", 0.15)
        lines.append(f"- The first word within {_fmt(first)} s of the start.")
    if "caption_coverage" in on:
        share = _param(spec, params, "caption_coverage", "caption_coverage_min", 1.0)
        lines.append(
            f"- Captions on at least {_fmt(share * 100)}% of spoken words, in sync within "
            f"{_fmt(spec.caption_sync_max_s)} s, inside the safe area."
        )
    if "cuts_between_words" in on:
        lines.append(f"- No cut within {_fmt(spec.word_edge_clearance_s)} s of a word's edge.")
    if "logo_persistent" in on or spec.logo_min_share is not None:
        share = _param(spec, params, "logo_persistent", "logo_min_share", 0.99)
        lines.append(
            f"- The pack's logo on screen for at least {_fmt(share * 100)}% of the length."
        )
    if "music_under_voice" in on:
        under = _param(spec, params, "music_under_voice", "music_under_voice_min_db", 10.0)
        lines.append(f"- Music at least {_fmt(under)} dB under the voice.")
    if spec.must_say:
        lines.append("- The cut must say: " + "; ".join(f'"{p}"' for p in spec.must_say) + ".")
    if spec.names_spelled:
        lines.append("- Names spelled: " + ", ".join(spec.names_spelled) + ".")
    if spec.banned_words:
        lines.append("- Never on screen or in the copy: " + ", ".join(spec.banned_words) + ".")
    if spec.photo is not None:
        p = spec.photo
        lines.append(
            f"- Slides: {p.slides_min} to {p.slides_max}, each {p.width}x{p.height}; caption at most "
            f"{p.caption_max_chars} characters; at most {p.hashtags_max} hashtags; alt text on every slide; "
            f"a storyboard of at least {p.storyboard_min_beats} lines."
        )
    if spec.require_report:
        lines.append(
            "- Write report.md: one paragraph on what you made and what you are unsure about."
        )
    return lines


def _music_paths(footage: SetManifest) -> list[str]:
    return [f"footage/{f.path}" for f in footage.files if f.role == "music"]


def _photos_text(footage: SetManifest) -> str:
    n = sum(1 for f in footage.files if f.role in ("photo", "photo_portrait", "photo_landscape"))
    n = n or sum(
        1 for f in footage.files if f.path.lower().endswith((".jpg", ".jpeg", ".png", ".heic"))
    )
    return f", and {n} photos" if n else ""


def _placeholders(task: Task, footage: SetManifest) -> dict[str, str]:
    spec = task.spec
    music = _music_paths(footage)
    return {
        "set": footage.name,
        "clips": str(footage.clips()),
        "minutes": _fmt(footage.minutes()),
        "duration_min_s": _fmt(spec.duration_min_s),
        "duration_max_s": _fmt(spec.duration_max_s),
        "renditions": ", ".join(f"{r.width}x{r.height}" for r in spec.renditions) or "any size",
        "fps": ", ".join(spec.fps_allowed),
        "outputs": str(outputs_of(task)),
        "music": music[0] if music else "no music file",
        "photos": _photos_text(footage),
        "title": task.title,
    }


def _fill(text: str, values: Mapping[str, str], task_id: str) -> str:
    unknown = sorted({m.group(1) for m in _PLACEHOLDER.finditer(text)} - set(values))
    if unknown:
        raise InvalidInput(
            f"instruction.md of task {task_id} names unknown fields: {', '.join(unknown)}",
            fix="use only " + ", ".join("{" + k + "}" for k in sorted(values)),
        )
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], text)


def _task_text(task: Task) -> str:
    path = task_folder(task) / BRIEF_NAME
    if not path.is_file():
        raise NotFound(f"task {task.id} has no instruction.md")
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if "canary GUID" not in line
    ]
    return "\n".join(lines).strip()


def _role_line(footage: SetManifest, role: str, what: str) -> list[str]:
    """One line naming the files of a role: each file when there are 3 or fewer, else their folders and count."""
    paths = sorted(f"footage/{f.path}" for f in footage.files if f.role == role)
    if not paths:
        return []
    if len(paths) <= 3:
        return [f"- {what.capitalize()}: " + ", ".join(f"`{p}`" for p in paths) + "."]
    folders = sorted({p.rsplit("/", 1)[0] + "/" for p in paths})
    return [
        f"- {what.capitalize()}: {len(paths)} files in "
        + ", ".join(f"`{d}`" for d in folders)
        + "."
    ]


def _materials(task: Task, variant: Variant, footage: SetManifest) -> list[str]:
    lines = [
        "## What you have",
        "",
        f"- `footage/`: {footage.clips()} clips, {_fmt(footage.minutes())} minutes, read-only. "
        "Paths in your files are relative to this folder, such as `footage/...`.",
    ]
    for role, what in (
        ("transcript", "word-timed transcripts of the clips with speech"),
        ("beats", "beat grids (beats/1) of the music"),
        ("proxy", "960 px proxies of the clips, for looking and drafts"),
    ):
        lines += _role_line(footage, role, what)
    music = _music_paths(footage)
    if music:
        lines.append("- Music: " + ", ".join(f"`{m}`" for m in music) + ".")
    if variant == "tooled":
        lines.append(
            "- The `cutscene` command (`cutscene --help`). Its configuration is `cutscene.toml` here: it "
            "reads this folder and writes under `out/`. The task's spec is the `[spec]` table of "
            "`task.toml`: pass `--spec task.toml` to `validate`, `render` and `check`."
        )
    elif variant == "mcp":
        lines.append(
            "- The cutscene MCP server, connected. Its tools read this folder and write under `out/`. "
            "The task's spec is the `[spec]` table of `task.toml`: pass `task.toml` as `spec`."
        )
    elif variant == "raw":
        lines.append("- A shell with ffmpeg, ffprobe and Python. No cutscene.")
    else:
        lines.append("- Your own file tools. No renderer: the harness renders your edit list.")
    lines.append("- `out/`: write drafts and anything else here.")
    if deliverable_kind(task) == "revision":
        lines.append(
            "- `base/`: the base cut. `base/edl.json` is its edit list, the video files beside it are its "
            "render, and `base/notes.json` holds the review notes (notes/1)."
        )
    return lines


def _deliverable(task: Task, variant: Variant) -> list[str]:
    n = outputs_of(task)
    kind = deliverable_kind(task)
    lines = ["## What to hand in", ""]
    if kind == "post":
        lines.append(
            "- `post.json` in this folder, in post/1. Source paths are relative to this folder. The harness "
            "renders it and runs the checks on its own render."
        )
    elif variant == "raw":
        if n > 1:
            lines.append(
                f"- {n} cuts, each in its own folder `out/1/` to `out/{n}/`, one video file per rendition, "
                "named `<rendition id>.mp4`."
            )
        else:
            lines.append(
                "- The final video in `out/`, one file per rendition, named `<rendition id>.mp4`."
            )
        lines.append("- The harness runs the checks on those files itself.")
    else:
        if n > 1:
            lines.append(
                f"- {n} edit lists in edl/1, `out/1/edl.json` to `out/{n}/edl.json`, each a different cut."
            )
        else:
            lines.append("- `edl.json` in this folder, in edl/1.")
        lines.append(
            "- The harness renders your edit list itself after you finish and runs the checks on its own "
            "render. Nothing you report about the checks counts."
        )
    if kind == "revision":
        lines.append(
            "- `notes.json`: a copy of `base/notes.json` with `answers` filled in, one answer per note "
            "(status done, partly or declined, what changed, and the segment ids you changed). Change "
            "nothing the notes do not name."
        )
    if task.spec.require_report:
        lines.append("- `report.md`: one paragraph on what you made and what you are unsure about.")
    return lines


def _budget_lines(profile: Profile, token_budget: int) -> list[str]:
    lines = [
        "## Budget",
        "",
        f"- This run may use {token_budget:,} tokens in all. The harness stops it there.",
    ]
    try:
        settings = profiles_api().settings(profile)
    except Unavailable:
        settings = None
    wind = getattr(settings, "wind_down_at", None) if settings is not None else None
    if wind:
        stop_at = int(token_budget * float(wind))
        lines.append(
            f"- Stop starting new work at {int(round(float(wind) * 100))}% of it ({stop_at:,} tokens): render the "
            "final and report."
        )
    return lines


def instruction(
    task: Task,
    *,
    variant: Variant,
    profile: Profile,
    footage: SetManifest,
    pack: PackBundle | None = None,
    guide: bool = True,
    token_budget: int | None = None,
) -> str:
    """The brief, every field filled. The same arguments give the same text.

    Order, so the stable parts lead (TOKEN_EFFICIENCY.md section 2.13): the
    guide (when on), the task's own words, the requirements from its spec,
    the working method (every variant but ``lean``), what the agent has, what
    to hand in, the scoring note of an aesthetic task, the pack's part (M10's
    ``render_brief`` at the profile, 2,000 tokens for a talking-head task) and
    the token budget. Raises InvalidInput for a variant the task does not
    support or an unknown placeholder.
    """
    if variant not in task.variants:
        raise InvalidInput(
            f"task {task.id} does not support the {variant} variant",
            fix="use one of " + ", ".join(task.variants),
        )
    if profile not in PROFILES:
        raise InvalidInput(
            f"profile {profile!r} is not one of {', '.join(PROFILES)}",
            fix="pass the canonical profile name, such as quality_max",
        )
    parts: list[str] = []
    if guide:
        parts.append(guide_for(variant, profile).strip())
    body = _fill(_task_text(task), _placeholders(task, footage), task.id)
    parts.append(f"# Task: {task.title}\n\n{body}")
    parts.append("\n".join(["## Requirements", "", *_spec_lines(task, pack)]))
    if variant != "lean":
        parts.append(WORKING_METHOD)
    parts.append("\n".join(_materials(task, variant, footage)))
    parts.append("\n".join(_deliverable(task, variant)))
    if family_of(task) == "aesthetic" and task.spec.kind == "video":
        parts.append("## Scoring\n\n" + QUALITY_LINES)
    if pack is not None:
        from cutscene.packs.brief import render_brief

        if family_of(task) == "talking_head":
            brief = render_brief(
                pack, task=task, profile=profile, budget_tokens=TALKING_HEAD_PACK_BUDGET
            )
        else:
            brief = render_brief(pack, task=task, profile=profile)
        parts.append(brief.text.strip())
    if token_budget is not None:
        parts.append("\n".join(_budget_lines(profile, token_budget)))
    text = "\n\n".join(p for p in parts if p) + "\n"
    return text


class Handoff(Model):
    """What ``write_handoff`` put in a run folder."""

    run_dir: str = Field(description="The run folder, absolute.")
    brief: str = Field(description="The brief's path relative to the run folder: instruction.md.")
    brief_sha256: str = Field(description="sha256 of the brief's bytes.")
    files: list[str] = Field(description="Files written, relative to the run folder, sorted.")
    tools: list[str] = Field(
        description="cutscene commands or MCP tools the agent has; ffmpeg for raw."
    )
    mcp: bool = Field(description="True for the mcp variant.")
    guide_sha256: str | None = Field(
        default=None,
        description="sha256 of the guide the brief starts with; None with the guide off.",
    )


def _tools_for(variant: Variant) -> list[str]:
    from cutscene.tools.table import TOOL_TABLE

    if variant == "tooled":
        return sorted(row.cli for row in TOOL_TABLE)
    if variant == "mcp":
        return [row.name for row in TOOL_TABLE if row.core]
    if variant == "raw":
        return ["ffmpeg", "ffprobe"]
    return []


def _write_text(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def cutscene_shim(python: str | None = None) -> str:
    """The ``bin/cutscene`` script of a tooled run: this interpreter, ``-m cutscene``."""
    exe = python or sys.executable
    src = Path(__file__).resolve().parents[2]
    return (
        "#!/bin/sh\n"
        f'PYTHONPATH="{src}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{exe}" -m cutscene "$@"\n'
    )


CUTSCENE_TOML = """[roots]
footage = ["."]
output = "out"
packs = []

[cache]
dir = "out/.cache"
"""
"""The tooled run's configuration: reads the run folder (footage/ and the agent's own edl.json), writes out/, caches in out/.cache."""


def tooled_toml() -> str:
    """``CUTSCENE_TOML`` with the packs that ship with cutscene listed under ``[roots] packs``.

    A pack's files (``pack:looks/warm.cube``, its logo and templates) are read
    through the configuration's read roots, and the shipped packs folder is
    not one unless it is listed. Without it a tooled agent's render of the
    talking_head task is refused with ``path_outside_roots`` on the pack's
    LUT. The brief does not name the path.
    """
    packs = json.dumps(str(data_dir("packs")))
    return CUTSCENE_TOML.replace("packs = []", f"packs = [{packs}]")


def write_handoff(
    task: Task,
    run_dir: Path,
    *,
    variant: Variant,
    profile: Profile,
    footage: SetManifest,
    pack: PackBundle | None,
    config: Config,
    guide: bool = True,
    token_budget: int | None = None,
) -> Handoff:
    """Write the handoff into ``run_dir``: the brief, ``task.toml``, and the tooled variant's command.

    The brief goes to ``instruction.md``. ``task.toml`` is copied as it is.
    The tooled variant gets ``bin/cutscene`` (this interpreter with ``-m
    cutscene``) and ``cutscene.toml``. ``out/`` is created. Nothing from
    ``solution/``, ``broken/`` or ``checks.toml`` is written. ``config`` is
    the harness's configuration; the handoff holds none of its paths.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    text = instruction(
        task,
        variant=variant,
        profile=profile,
        footage=footage,
        pack=pack,
        guide=guide,
        token_budget=token_budget,
    )
    data = text.encode("utf-8")
    written: list[str] = []
    (run_dir / BRIEF_NAME).write_bytes(data)
    written.append(BRIEF_NAME)
    source_toml = task_folder(task) / "task.toml"
    shutil.copyfile(source_toml, run_dir / "task.toml")
    written.append("task.toml")
    if variant == "tooled":
        _write_text(run_dir / "bin" / "cutscene", cutscene_shim(), executable=True)
        _write_text(run_dir / "cutscene.toml", tooled_toml())
        written += ["bin/cutscene", "cutscene.toml"]
    (run_dir / "out").mkdir(exist_ok=True)
    return Handoff(
        run_dir=str(run_dir.resolve()),
        brief=BRIEF_NAME,
        brief_sha256=hashlib.sha256(data).hexdigest(),
        files=sorted(written),
        tools=_tools_for(variant),
        mcp=variant == "mcp",
        guide_sha256=_guide_sha256(variant, profile) if guide else None,
    )


# ---------------------------------------------------------------- command


@command(
    "bench handoff",
    summary="Write one task's handoff into a folder, to read the brief an agent would get.",
)
def bench_handoff(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench handoff TASK --into DIR [--variant V] [--profile P] [--guide on|off] [--budget-tokens N] [--set NAME]``.

    Prints one JSON line: the brief's path, its tokens and its sha256 prefix.
    """
    from cutscene.tokens import estimate_tokens

    from .sets import resolve_set

    parser = argparse.ArgumentParser(prog="cutscene bench handoff")
    parser.add_argument("task", help="Task id, such as talking_head.")
    parser.add_argument(
        "--into", required=True, help="Folder to write the handoff into (inside the output root)."
    )
    parser.add_argument(
        "--variant", default="tooled", choices=["lean", "guided", "tooled", "mcp", "raw"]
    )
    parser.add_argument("--profile", default="quality", help="lean, quality or max.")
    parser.add_argument("--guide", default="on", choices=["on", "off"])
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument(
        "--set",
        dest="set_ref",
        default=None,
        help="Footage set: synthetic, sample, a name or a folder.",
    )
    parser.add_argument(
        "--sets", default=None, help="Folder that holds the sets. Default: <output root>/sets."
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    config = ctx.config
    task = load_task_by_id(ns.task)
    profile = canonical_profile(ns.profile)
    footage = resolve_set(ns.set_ref or task.set, config, Path(ns.sets) if ns.sets else None)
    pack = None
    if task.pack:
        from cutscene.packs.load import load_pack

        pack = load_pack(task.pack, config)
    target = config.resolve_write(Path(ns.into))
    handoff = write_handoff(
        task,
        target,
        variant=ns.variant,
        profile=profile,
        footage=footage,
        pack=pack,
        config=config,
        guide=ns.guide == "on",
        token_budget=ns.budget_tokens,
    )
    text = (target / BRIEF_NAME).read_text(encoding="utf-8")
    line: dict[str, Any] = {
        "brief": config.display_path(target / BRIEF_NAME),
        "tokens": estimate_tokens(text),
        "files": len(handoff.files),
        "profile": profile_label(profile),
        "variant": f"variant {ns.variant}",
    }
    sys.stdout.write(json.dumps(line, separators=(",", ":")) + "\n")
    return 0
