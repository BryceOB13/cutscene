"""The blind review page: every output under a 4-character code, scores exported, codes revealed last.

The blind is a protocol (DESIGN.md section 11.4), and this module holds it:

1. ``build_review`` writes a static page, ``index.html``, that shows each
   output under a random code and never a model name, a harness, a profile,
   a run id, a file name, an edit list's ``reason`` or ``quote``, or any
   other agent prose. Media files are linked under the code's name. The
   mapping from codes to runs is kept apart in ``sealed/codes.json``, which
   ``serve_review`` never serves.
2. ``would_post`` is answered on the video first, with the post copy hidden;
   the copy and the copy question appear after. A rejection asks whether its
   reason is stated in the brief. Every item asks "which CLI made this?".
3. With ``duplicate`` one output appears twice under two codes, to measure
   the judge's self-consistency. A batch run puts each of its outputs on the
   page as its own item; with ``per_run`` a seeded random ``per_run`` of a
   larger batch's outputs are shown (all 4 of a 4-output batch, 4 of 12).
4. Scores are exported as JSON (``review-scores/1``). ``import_scores``
   stores them as ``Review`` entries, rewrites each changed record in its own
   ledger and records the export's sha256 in ``sealed/imported.json``.
5. ``reveal`` writes ``reveal.md`` only after an import.

The same records and seed give the same codes, the same order and the same
page bytes.

Error codes: ``not_found`` (no output folder for a record, no codes file for
an export), ``invalid_input`` (no outputs to review, an export that is not
``review-scores/1`` or belongs to another page), ``scores_not_imported``
(refused: ``reveal`` before ``import_scores``).
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import random
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import Field

from cutscene.bench.report import arm_label, emit, profile_label
from cutscene.bench.results import latest_attempts
from cutscene.errors import InvalidInput, NotFound, Refused
from cutscene.schemas.base import Model
from cutscene.schemas.results import Review, RunRecord, read_ledger
from cutscene.tools.registry import ToolContext, command

__all__ = [
    "ALPHABET",
    "CodeEntry",
    "ReviewPage",
    "build_review",
    "import_scores",
    "make_review_server",
    "reveal",
    "serve_review",
]

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
"""Characters of a blind code: no 0, O, 1 or I, which read alike."""

TEMPLATE = Path(__file__).resolve().parent / "templates" / "review.html"
SEALED = "sealed"
MAX_SCORES_BYTES = 4 * 1024 * 1024
BRIEF_CHARS = 6000
COPY_FILES = ("caption.txt", "copy.txt", "post.txt")
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
CLI_HARNESSES = ("claude-code", "codex")


class CodeEntry(Model):
    """What one code on the page stands for. Kept in ``sealed/codes.json``, never in the page."""

    run_id: str = Field(description="The run the output came from.")
    attempt: int = Field(ge=1, description="The attempt of that run.")
    output: str = Field(
        description="The output's folder inside the run's output folder; empty for a single-output run."
    )
    files: list[str] = Field(
        description="The output's files, as names inside the run's output folder."
    )
    task: str = Field(description="Task id.")
    model: str = Field(description="Model id.")
    harness: str = Field(description="Agent CLI or baseline.")
    variant: str = Field(description="Handoff variant.")
    profile: str = Field(description="Run profile.")
    rep: int = Field(ge=1, description="Repetition number.")
    duplicate_of: str | None = Field(
        default=None, description="For the second showing of an output: the code of its first."
    )


class ReviewPage(Model):
    """The page ``build_review`` wrote."""

    html: str = Field(description="Path of index.html.")
    codes: dict[str, CodeEntry] = Field(description="Code to run and output. Kept out of the page.")
    n: int = Field(ge=0, description="Items on the page, the duplicate included.")


# ---------------------------------------------------------------- building the page


def _link(src: Path, dst: Path) -> None:
    """Hard-link ``src`` to ``dst`` (no second copy, no path left behind), or copy it across file systems."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _codes(rng: random.Random, count: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < count:
        code = "".join(rng.choice(ALPHABET) for _ in range(4))
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def _copy_text(folder: Path) -> str:
    """The post copy an output carries: ``post.json``'s caption, else ``caption.txt``, ``copy.txt`` or ``post.txt``."""
    post = folder / "post.json"
    if post.is_file():
        try:
            caption = json.loads(post.read_text(encoding="utf-8")).get("caption")
        except (ValueError, AttributeError):
            caption = None
        if isinstance(caption, str) and caption.strip():
            return caption.strip()
    for name in COPY_FILES:
        path = folder / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
    return ""


def _task_block(task_id: str) -> dict[str, Any]:
    """Title, brief, rubric and failure tags of a task, from its folder when it is installed."""
    from cutscene.schemas.task import find_task, load_task

    block: dict[str, Any] = {"id": task_id, "title": task_id, "brief": "", "rubric": [], "tags": []}
    try:
        folder = find_task(task_id)
        task = load_task(folder)
    except (NotFound, InvalidInput):
        return block
    block["title"] = task.title
    block["rubric"] = [[d.id, d.label] for d in task.rubric]
    block["tags"] = list(task.failure_tags)
    brief = folder / "instruction.md"
    if brief.is_file():
        block["brief"] = brief.read_text(encoding="utf-8", errors="replace")[:BRIEF_CHARS]
    return block


def _reviewable(records: Sequence[RunRecord]) -> list[RunRecord]:
    return latest_attempts(
        r for r in records if r.outcome != "aborted_outage" and r.scored and r.outputs
    )


def build_review(
    records: Sequence[RunRecord],
    out_dir: Path,
    *,
    seed: int = 0,
    duplicate: bool = True,
    per_run: int | None = None,
    roots: Sequence[Path] = (),
) -> ReviewPage:
    """Write the blind review page for every scored output of these records into ``out_dir``.

    ``roots`` are where run folders are searched (see
    :func:`cutscene.bench.regrade.output_folder`). Raises ``InvalidInput``
    when no record has an output and ``NotFound`` when a record's output
    folder cannot be found, so a page never leaves an output out silently.
    """
    from cutscene.bench.regrade import output_folder, output_groups

    if per_run is not None and per_run < 1:
        raise InvalidInput(
            f"per_run is {per_run}", fix="use per_run=4, or leave it out to show every output"
        )
    chosen = _reviewable(records)
    if not chosen:
        raise InvalidInput(
            "no scored record has an output to review",
            fix="review runs that finished and saved their outputs",
        )
    rng = random.Random(seed)
    items: list[tuple[RunRecord, Path, str, list[Any]]] = []
    missing: list[str] = []
    for record in chosen:
        folder = output_folder(record, roots)
        if folder is None:
            missing.append(record.run_id)
            continue
        groups = output_groups(record)
        if per_run is not None and len(groups) > per_run:
            picked = sorted(rng.sample(range(len(groups)), per_run))
            groups = [groups[i] for i in picked]
        for name, outs in groups:
            items.append((record, folder, name, outs))
    if missing:
        raise NotFound(
            f"the outputs of {len(missing)} runs were not found, first {missing[0]}",
            fix="pass the folder that holds the run folders, or store record.extra['out_dir']",
            details={"runs": missing[:20]},
        )
    order = list(range(len(items)))
    rng.shuffle(order)
    shown = [items[i] for i in order]
    dup_index = rng.randrange(len(shown)) if duplicate and shown else None
    codes = _codes(rng, len(shown) + (1 if dup_index is not None else 0))
    out = Path(out_dir)
    media_root = out / "media"
    if media_root.exists():
        shutil.rmtree(media_root)
    entries: dict[str, CodeEntry] = {}
    page_items: list[dict[str, Any]] = []
    placements: list[tuple[int, str, str | None]] = [(i, codes[i], None) for i in range(len(shown))]
    if dup_index is not None:
        first = codes[dup_index]
        at = rng.randrange(len(placements) + 1)
        placements.insert(at, (dup_index, codes[-1], first))
    for index, code, duplicate_of in placements:
        record, folder, name, outs = shown[index]
        media: list[dict[str, str]] = []
        for k, out_hash in enumerate(outs, 1):
            source = folder / out_hash.name
            suffix = source.suffix.lower()
            if suffix in VIDEO_SUFFIXES:
                kind = "video"
            elif suffix in IMAGE_SUFFIXES:
                kind = "image"
            else:
                continue
            if not source.is_file():
                raise NotFound(
                    f"run {record.run_id} lists {out_hash.name}, which is not in its output folder",
                    fix="rerun the harness for that run, or remove the record",
                )
            dst = media_root / code / f"{k}{suffix}"
            _link(source, dst)
            media.append(
                {
                    "kind": kind,
                    "src": f"media/{code}/{k}{suffix}",
                    "label": out_hash.rendition or "",
                }
            )
        home = folder / name if name else folder
        page_items.append(
            {"code": code, "task": record.task, "media": media, "copy": _copy_text(home)}
        )
        entries[code] = CodeEntry(
            run_id=record.run_id,
            attempt=record.attempt,
            output=name,
            files=[o.name for o in outs],
            task=record.task,
            model=record.model,
            harness=record.harness,
            variant=record.variant,
            profile=record.profile,
            rep=record.rep,
            duplicate_of=duplicate_of,
        )
    page_id = hashlib.sha256(
        json.dumps(sorted(entries), separators=(",", ":")).encode() + str(seed).encode()
    ).hexdigest()[:16]
    tasks = [_task_block(t) for t in sorted({it["task"] for it in page_items})]
    clis = sorted({r.harness for r in chosen if r.harness in CLI_HARNESSES} | set(CLI_HARNESSES))
    data = {"page": page_id, "tasks": tasks, "items": page_items, "clis": clis}
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores").mkdir(exist_ok=True)
    page = out / "index.html"
    page.write_text(html, encoding="utf-8")
    sealed = out / SEALED
    sealed.mkdir(exist_ok=True)
    stale = sealed / "imported.json"
    if stale.is_file() and _imported_page(stale) != page_id:
        # Imports made on an earlier page in this folder say nothing about these codes.
        stale.unlink()
    (sealed / "codes.json").write_text(
        json.dumps(
            {
                "schema": "review-codes/1",
                "page": page_id,
                "seed": seed,
                "codes": {k: v.to_json_dict() for k, v in sorted(entries.items())},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return ReviewPage(html=str(page), codes=entries, n=len(page_items))


# ---------------------------------------------------------------- serving


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves the page and its media with byte ranges (Safari needs them for video), and saves scores on POST."""

    root = "."

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=self.root, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base class names it so
        return

    def _allowed(self) -> bool:
        path = self.path.split("?", 1)[0]
        return path in ("/", "/index.html") or (
            path.startswith("/media/")
            and ".." not in path
            and re.fullmatch(r"/media/[A-Z0-9]{4}/[0-9]+\.[a-z0-9]+", path) is not None
        )

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self) -> Any:
        if not self._allowed():
            self.send_error(404)
            return None
        self._left: int | None = None
        path = self.translate_path(self.path)
        match = re.match(r"bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
        if not match or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        if match.group(1):
            start = int(match.group(1))
            end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
        else:
            start, end = max(size - int(match.group(2) or 0), 0), size - 1
        if start > end or start >= size:
            self.send_error(416)
            return None
        handle = open(path, "rb")  # noqa: SIM115 - the base class closes it after copyfile
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._left = end - start + 1
        return handle

    def copyfile(self, source: Any, outputfile: Any) -> None:
        try:
            left = getattr(self, "_left", None)
            if left is None:
                super().copyfile(source, outputfile)
                return
            while left > 0:
                block = source.read(min(65536, left))
                if not block:
                    break
                outputfile.write(block)
                left -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:  # noqa: N802 - the base class names it so
        if self.path != "/scores":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_SCORES_BYTES:
            self.send_error(413)
            return
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict) or data.get("schema") != "review-scores/1":
                raise ValueError("not a review-scores/1 export")
            judge = (
                re.sub(r"[^A-Za-z0-9_-]+", "_", str(data.get("judge") or "judge"))[:40] or "judge"
            )
            target = Path(self.root) / "scores" / f"{judge}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            scratch = target.with_name(target.name + ".tmp")
            scratch.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            os.replace(scratch, target)
        except (ValueError, OSError) as exc:
            self.send_error(400, str(exc)[:200])
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def make_review_server(out_dir: Path, *, port: int = 0) -> http.server.ThreadingHTTPServer:
    """A server for a review folder on 127.0.0.1: the page and its media only; scores save to ``scores/<judge>.json``."""
    folder = Path(out_dir).resolve()
    if not (folder / "index.html").is_file():
        raise NotFound(
            f"{folder.name} holds no review page",
            fix="build it first with cutscene bench review",
        )
    handler = type("ReviewHandler", (_Handler,), {"root": str(folder)})
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve_review(out_dir: Path, *, port: int = 0) -> None:
    """Serve a review folder on 127.0.0.1 until interrupted. Prints the address on stderr."""
    server = make_review_server(out_dir, port=port)
    host, bound = server.server_address[:2]
    sys.stderr.write(
        f"Blind review at http://{host!s}:{bound}/index.html; scores save to scores/ as you answer. Ctrl+C when done.\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------- importing and revealing


def _sealed_codes(
    scores: Path, page: str, review_dir: Path | None
) -> tuple[Path, dict[str, CodeEntry]]:
    places = [review_dir] if review_dir is not None else [scores.parent, scores.parent.parent]
    for place in places:
        path = place / SEALED / "codes.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("page") == page:
            return place, {k: CodeEntry.model_validate(v) for k, v in data["codes"].items()}
    raise NotFound(
        "no review folder with the page this export was made on was found",
        fix="put the export in the review folder's scores/ subfolder, or pass the review folder",
        details={"page": page},
    )


@contextmanager
def _ledger_lock(ledger: Path) -> Iterator[None]:
    """Hold the same exclusive sidecar lock S1's ``write_result`` takes on ``<ledger>.lock``."""
    lock_path = ledger.with_name(ledger.name + ".lock")
    with lock_path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _imported_page(marker: Path) -> str | None:
    """The page id an ``imported.json`` log belongs to, or None when it does not say or does not parse."""
    try:
        page = json.loads(marker.read_text(encoding="utf-8")).get("page")
    except (ValueError, OSError, AttributeError):
        return None
    return page if isinstance(page, str) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _review(
    judge: str, code: str, answers: dict[str, Any], entry: CodeEntry, sha: str
) -> Review | None:
    scores = {
        str(k): int(v)
        for k, v in (answers.get("scores") or {}).items()
        if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5
    }
    tags = [str(t) for t in (answers.get("tags") or []) if isinstance(t, str)]
    note = str(answers.get("note") or "")
    guess = answers.get("cli_guess")
    would_post = _bool(answers.get("would_post"))
    review = Review(
        judge=judge,
        blind_code=code,
        would_post=would_post,
        # The page asks about the copy only after would_post, and about the
        # brief only after a "no"; an answer left over from a changed choice is dropped.
        copy_ok=_bool(answers.get("copy_ok")) if would_post is not None else None,
        reason_in_brief=_bool(answers.get("reason_in_brief")) if would_post is False else None,
        scores=scores,
        tags=tags,
        note=note,
        cli_guess=str(guess) if isinstance(guess, str) and guess else None,
        duplicate_of=entry.duplicate_of,
        export_sha256=sha,
    )
    empty = (
        review.would_post is None
        and not scores
        and not tags
        and not note
        and review.cli_guess is None
    )
    return None if empty else review


def import_scores(
    scores: Path, ledger: Path, *, judge: str, review_dir: Path | None = None
) -> list[RunRecord]:
    """Store a scores export as ``Review`` entries on the records of ``ledger`` and return the changed records.

    Each changed record is rewritten in place in ``ledger`` (under its lock),
    so ``load_results`` keeps the reviewed copy. A review by the same judge
    under the same code replaces the earlier one, so importing twice changes
    nothing. Codes whose run is not in this ledger are left for the ledger
    that holds it. The export's sha256 goes into every review and into
    ``sealed/imported.json``, which ``reveal`` requires.
    """
    path = Path(scores)
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidInput(
            f"{path.name} is not JSON: {exc}", fix="pass the file the page's Export button saved"
        ) from None
    if (
        not isinstance(data, dict)
        or data.get("schema") != "review-scores/1"
        or not isinstance(data.get("items"), dict)
    ):
        raise InvalidInput(
            f"{path.name} is not a review-scores/1 export",
            fix="pass the file the page's Export button saved, or scores/<judge>.json",
        )
    if not judge.strip():
        raise InvalidInput("the judge label is empty", fix="pass --judge judge_a")
    sha = hashlib.sha256(raw).hexdigest()
    folder, codes = _sealed_codes(path, str(data.get("page")), review_dir)
    unknown = sorted(set(data["items"]) - set(codes))
    if unknown:
        raise InvalidInput(
            f"the export holds {len(unknown)} codes this page does not have, first {unknown[0]}",
            fix="export again from the page the codes file belongs to",
        )
    target = Path(ledger)
    changed: list[RunRecord] = []
    with _ledger_lock(target):
        records = read_ledger(target)
        originals = list(records)
        index = {(r.run_id, r.attempt): i for i, r in enumerate(records)}
        for code in sorted(data["items"]):
            entry = codes[code]
            answers = data["items"][code]
            at = index.get((entry.run_id, entry.attempt))
            if at is None or not isinstance(answers, dict):
                continue
            review = _review(judge, code, answers, entry, sha)
            if review is None:
                continue
            record = records[at]
            kept = [
                rv for rv in record.reviews if not (rv.judge == judge and rv.blind_code == code)
            ]
            records[at] = record.model_copy(update={"reviews": [*kept, review]})
        changed = [r for r, old in zip(records, originals, strict=True) if r != old]
        if changed:
            from cutscene.bench.regrade import rewrite_ledger

            rewrite_ledger(target, records)
    if changed:
        marker = folder / SEALED / "imported.json"
        page = str(data.get("page"))
        log: dict[str, Any] = (
            json.loads(marker.read_text(encoding="utf-8"))
            if marker.is_file() and _imported_page(marker) == page
            else {"schema": "review-imports/1", "page": page, "imports": []}
        )
        log["imports"] = [
            i
            for i in log["imports"]
            if not (i["export_sha256"] == sha and i["ledger"] == str(target))
        ]
        log["imports"].append(
            {
                "judge": judge,
                "export_sha256": sha,
                "ledger": str(target),
                "records": len(changed),
                "items": data["items"],
            }
        )
        marker.write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return changed


def _already_imported(scores: Path, review_dir: Path | None) -> bool:
    """True when this exact export (by sha256) is in its page's import log, so importing it again changes nothing."""
    raw = Path(scores).read_bytes()
    try:
        page = str(json.loads(raw.decode("utf-8")).get("page"))
        folder, _ = _sealed_codes(Path(scores), page, review_dir)
    except (ValueError, UnicodeDecodeError, AttributeError, NotFound):
        return False
    marker = folder / SEALED / "imported.json"
    if not marker.is_file() or _imported_page(marker) != page:
        return False
    sha = hashlib.sha256(raw).hexdigest()
    log = json.loads(marker.read_text(encoding="utf-8"))
    return any(i.get("export_sha256") == sha for i in log.get("imports") or [])


def reveal(out_dir: Path) -> Path:
    """Write ``reveal.md``: each code with its run, every judge's answers, the blinding check and self-consistency.

    Refuses with ``scores_not_imported`` until ``import_scores`` has stored
    at least one export from this page.
    """
    from cutscene.bench import stats

    folder = Path(out_dir)
    marker = folder / SEALED / "imported.json"
    codes_file = folder / SEALED / "codes.json"
    if not marker.is_file() or not codes_file.is_file():
        raise Refused(
            "codes are revealed only after the scores are exported and imported into the ledger",
            code="scores_not_imported",
            fix="cutscene bench review --import scores/<judge>.json --judge <label>",
        )
    log = json.loads(marker.read_text(encoding="utf-8"))
    page = json.loads(codes_file.read_text(encoding="utf-8")).get("page")
    imports = (log.get("imports") or []) if log.get("page") == page else []
    if not imports:
        raise Refused(
            "no scores export has been imported for this page",
            code="scores_not_imported",
            fix="cutscene bench review --import scores/<judge>.json --judge <label>",
        )
    codes = {
        k: CodeEntry.model_validate(v)
        for k, v in json.loads(codes_file.read_text(encoding="utf-8"))["codes"].items()
    }
    answers: dict[str, dict[str, dict[str, Any]]] = {}
    for item in imports:
        for code, given in (item.get("items") or {}).items():
            answers.setdefault(item["judge"], {})[code] = given
    judges = sorted(answers)
    lines = ["# Blind review: reveal\n"]
    exports = sorted({(i["judge"], i["export_sha256"]) for i in imports})
    lines.append("Imported exports: " + "; ".join(f"{j} {s[:12]}" for j, s in exports) + ".\n")
    rows = []
    right = asked = 0
    for code in sorted(codes, key=lambda c: (codes[c].task, codes[c].model, codes[c].rep, c)):
        e = codes[code]
        posts = []
        for judge in judges:
            given = answers[judge].get(code) or {}
            wp = given.get("would_post")
            posts.append(f"{judge} {'yes' if wp is True else 'no' if wp is False else '-'}")
            guess = given.get("cli_guess")
            if isinstance(guess, str) and guess and guess != "cannot tell":
                asked += 1
                right += 1 if guess == e.harness else 0
        rows.append(
            [
                code,
                e.task,
                f"{e.model}, {e.harness}",
                arm_label(e.variant),
                profile_label(e.profile),
                e.rep,
                e.output or "-",
                "; ".join(posts),
                e.duplicate_of or "",
            ]
        )
    header = [
        "Code",
        "Task",
        "Model, CLI",
        "Arm",
        "Profile",
        "Rep",
        "Output",
        "Would post",
        "Duplicate of",
    ]
    lines.append("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |\n" for row in rows]
    choices = max(1, len({e.harness for e in codes.values() if e.harness in CLI_HARNESSES}))
    lines.append("\n## Blinding check\n\n")
    if asked:
        lines.append(
            f"{right} of {asked} guesses named the CLI that made the output; chance is about 1 in {choices}. "
            "Near chance means the blind held.\n"
        )
    else:
        lines.append("No judge named a CLI.\n")
    lines.append("\n## Self-consistency\n\n")
    pairs = [(c, e.duplicate_of) for c, e in codes.items() if e.duplicate_of]
    if not pairs:
        lines.append("The page showed no output twice.\n")
    for second, first in pairs:
        for judge in judges:
            a = (answers[judge].get(first or "") or {}).get("would_post")
            b = (answers[judge].get(second) or {}).get("would_post")
            if isinstance(a, bool) and isinstance(b, bool):
                lines.append(
                    f"- {judge}: {first} and {second} are one output; would post {'agreed' if a == b else 'disagreed'}.\n"
                )
            else:
                lines.append(
                    f"- {judge}: {first} and {second} are one output; not both answered.\n"
                )
    if len(judges) >= 2:
        lines.append("\n## Agreement between judges\n\n")
        for ja, jb in [
            (judges[i], judges[k]) for i in range(len(judges)) for k in range(i + 1, len(judges))
        ]:
            shared = [
                c
                for c in codes
                if isinstance((answers[ja].get(c) or {}).get("would_post"), bool)
                and isinstance((answers[jb].get(c) or {}).get("would_post"), bool)
                and not codes[c].duplicate_of
            ]
            if not shared:
                lines.append(f"- {ja} and {jb} answered no output in common.\n")
                continue
            agreement = stats.agreement(
                [answers[ja][c]["would_post"] for c in shared],
                [answers[jb][c]["would_post"] for c in shared],
            )
            lines.append(f"- {ja} and {jb}: {agreement.text()}.\n")
    out = folder / "reveal.md"
    out.write_text("".join(lines), encoding="utf-8")
    return out


# ---------------------------------------------------------------- the command


@command(
    "bench review",
    summary="Build the blind review page, serve it on 127.0.0.1, import exported scores, or reveal the codes.",
)
def bench_review(argv: list[str], ctx: ToolContext) -> int:
    """``cutscene bench review [--ledger ...] [--out DIR] [--seed N] [--no-duplicate] [--per-run N] | --serve | --import FILE --judge NAME | --reveal``."""
    from cutscene.bench.regrade import load_ledgers

    parser = argparse.ArgumentParser(prog="cutscene bench review")
    parser.add_argument(
        "--ledger",
        action="append",
        default=[],
        help="A ledger.jsonl to read (repeatable). Default: every ledger found.",
    )
    parser.add_argument("--suite", help="Only records of this suite.")
    parser.add_argument("--task", help="Only records of this task.")
    parser.add_argument(
        "--out", help="The review folder. Default: <output root>/review/<suite or all>."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for codes, order, the duplicate and batch samples.",
    )
    parser.add_argument("--no-duplicate", action="store_true", help="Do not show one output twice.")
    parser.add_argument(
        "--per-run",
        type=int,
        help="Show at most this many outputs of a batch run, chosen with the seed.",
    )
    parser.add_argument(
        "--serve", action="store_true", help="Serve the folder on 127.0.0.1 until Ctrl+C."
    )
    parser.add_argument(
        "--port", type=int, default=0, help="Port for --serve. Default: any free port."
    )
    parser.add_argument("--import", dest="scores", help="A scores export to store in the ledgers.")
    parser.add_argument(
        "--judge", help="A label for the judge, with --import. Not a person's name."
    )
    parser.add_argument(
        "--reveal", action="store_true", help="Write reveal.md once scores are imported."
    )
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    default = (ctx.config.output_root or Path("out")) / "review" / (ns.suite or "all")
    if ns.serve:
        serve_review(ctx.config.resolve_read(ns.out or default, kind="dir"), port=ns.port)
        return 0

    def body() -> dict[str, Any]:
        if ns.reveal:
            folder = ctx.config.resolve_read(ns.out or default, kind="dir")
            return {"reveal": ctx.config.display_path(reveal(folder))}
        if ns.scores:
            if not ns.judge:
                raise InvalidInput("--import needs --judge", fix="--judge judge_a")
            scores = ctx.config.resolve_read(ns.scores, kind="file")
            review_dir = ctx.config.resolve_read(ns.out, kind="dir") if ns.out else None
            _, paths = load_ledgers(ctx, ns)
            changed = 0
            for ledger in paths:
                changed += len(import_scores(scores, ledger, judge=ns.judge, review_dir=review_dir))
            if not changed and _already_imported(scores, review_dir):
                return {"records": 0, "ledgers": len(paths), "already_imported": True}
            if not changed:
                raise NotFound(
                    "no record in the ledgers matches a scored code of this export",
                    fix="pass the ledger the review page was built from with --ledger",
                )
            return {"records": changed, "ledgers": len(paths)}
        records, paths = load_ledgers(ctx, ns)
        out = ctx.config.resolve_write(ns.out or default)
        page = build_review(
            records,
            out,
            seed=ns.seed,
            duplicate=not ns.no_duplicate,
            per_run=ns.per_run,
            roots=sorted({p.parent for p in paths}),
        )
        return {
            "items": page.n,
            "page": ctx.config.display_path(Path(page.html)),
            "serve": "cutscene bench review --serve" + (f" --out {ns.out}" if ns.out else ""),
        }

    return emit("bench review", body)
