"""Make each segment's graded frames, then build every output frame of a rendition.

Two stages per rendition:

1. Segments. Each storyline segment, and each cutaway, is rendered on its own
   to a lossless FFV1 file at the rendition's size, with its look applied.
   A segment that a dissolve or a spin leads into carries extra frames before
   its in point (its head), and one that a dissolve or a spin leads out of
   carries extra frames after its out point (its tail).
2. Frames. One pass over the timeline reads the segment files in order,
   blends transitions, places cutaways and graphics, writes each finished
   frame to the encoder and records its provenance row. Segments join on
   exact frame boundaries and the rendition is encoded once.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from PIL import Image

from cutscene import safefs
from cutscene.core import edl as e
from cutscene.core import ffmpeg as ff
from cutscene.core.render import _seams
from cutscene.core.render.encode import ensure_proxy, proxy_size
from cutscene.core.render.video import (
    Leaf,
    Pic,
    Proc,
    blend,
    composite_region,
    constant_frames,
    crop_resize_rgb,
    decode_frames,
    dip,
    extended_frames,
    hex_rgb,
    input_matrix,
    load_card,
    load_still,
    resize_box,
    source_bit_depth,
    spin_frame,
    spin_params,
    stream_frames,
    transform_id,
    write_ffv1,
)
from cutscene.errors import Cancelled, InvalidInput, ToolError
from cutscene.schemas.pack import resolve_asset
from cutscene.schemas.render import (
    FrameRef,
    PlacedCutaway,
    PlacedGraphic,
    PlannedRendition,
    ProvenanceRow,
    RenderPlan,
)

if TYPE_CHECKING:
    from cutscene.config import Config
    from cutscene.safefs import WriteLog
    from cutscene.schemas.media import MediaInfo
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "FileRead",
    "Job",
    "SegmentFile",
    "compose_rendition",
    "handles",
    "produce_cutaway",
    "produce_segment",
]

Kind = Literal["clip", "still", "card", "graphic", "blend"]


@dataclass(frozen=True)
class FileRead:
    """The file a clip's frames are read from: the source, or its proxy in a draft."""

    path: Path
    display: str
    width: int
    height: int
    rotation: int
    matrix: str
    color_range: str
    route: str | None
    apply_route: bool
    proxy_of: str | None
    depth: int = 8
    """Bits per sample of the file read, for the ``scale_vt`` route's download format."""


@dataclass
class SegmentFile:
    """One segment or cutaway rendered to FFV1: its frames and where each came from."""

    path: Path
    width: int
    height: int
    head: int
    body: int
    tail: int
    frames: list[tuple[FrameRef, str, Kind]]
    """One entry per stored frame: the source frame, its transform id and its provenance kind."""


@dataclass
class Job:
    """Everything one render shares across segments and renditions."""

    edl: e.Edl
    config: Config
    pack: PackBundle | None
    media: Mapping[str, MediaInfo]
    plan: RenderPlan
    draft: bool
    work_dir: Path
    keep_dir: Path
    """Kept after the render: card PNGs, so reference frames can be made later."""
    cancelled: Callable[[], bool] = lambda: False
    log: WriteLog | None = None
    """Records the intermediates written into ``work_dir``, so only those are ever deleted."""
    transforms: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources_read: dict[str, FileRead] = field(default_factory=dict)
    cards: dict[str, Path] = field(default_factory=dict)
    looks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _read_locks: dict[str, threading.Lock] = field(default_factory=dict)
    """One lock per source, held while its read file is chosen, so two segments never build one proxy at once."""

    @property
    def fps(self) -> Fraction:
        return e.parse_fps(self.plan.fps)

    def check_cancelled(self) -> None:
        if self.cancelled():
            raise Cancelled("the render was cancelled")

    def register(self, transform: dict[str, Any]) -> str:
        tid = transform_id(transform)
        with self._lock:
            existing = self.transforms.get(tid)
            if existing is not None and existing != transform:
                raise ToolError(
                    f"two transforms hash to {tid}; the render cannot name them apart",
                    code="internal",
                )
            self.transforms[tid] = transform
        return tid

    def look_filters(self, look_id: str | None) -> tuple[str, ...]:
        if look_id is None:
            return ()
        with self._lock:
            cached = self.looks.get(look_id)
        if cached is not None:
            return cached
        look = self.edl.looks.get(look_id)
        if look is None:
            raise InvalidInput(
                f"look {look_id} is not in looks",
                fix=f"add {look_id} to looks, or remove it from the segment",
            )
        filters = tuple(_seams.look_filters(look, self.config, self.pack))
        with self._lock:
            self.looks[look_id] = filters
        return filters

    def source_path(self, source_id: str) -> Path:
        return resolve_asset(self.edl.sources[source_id].path, self.config, self.pack)

    def read_for(self, source_id: str) -> FileRead:
        """The file a clip reads for a source, making the draft proxy on first use."""
        with self._lock:
            lock = self._read_locks.setdefault(source_id, threading.Lock())
        with lock:
            return self._read_for(source_id)

    def _read_for(self, source_id: str) -> FileRead:
        with self._lock:
            found = self.sources_read.get(source_id)
        if found is not None:
            return found
        info = self.media[source_id]
        v = info.video
        if v is None:
            raise InvalidInput(
                f"source {source_id} has no video stream",
                fix=f"use a video file for {source_id}",
            )
        path = self.source_path(source_id)
        route = None
        if v.hdr:
            for seg in self.plan.segments:
                if seg.source_id == source_id and seg.hdr_route:
                    route = seg.hdr_route
                    break
            if route is None:
                from cutscene.core.render.plan import hdr_route

                route = hdr_route()
        read: FileRead
        if self.draft and proxy_size(info) is not None:
            proxy = ensure_proxy(path, info, self.config)
            size = proxy_size(info)
            assert size is not None
            read = FileRead(
                path=proxy,
                display=self.config.display_path(proxy),
                width=size[0],
                height=size[1],
                rotation=0,
                matrix="bt709",
                color_range="tv",
                route=route,
                apply_route=False,
                proxy_of=self.config.display_path(path),
            )
        else:
            read = FileRead(
                path=path,
                display=self.config.display_path(path),
                width=v.width,
                height=v.height,
                rotation=v.rotation,
                matrix=input_matrix(v.color_matrix, max(v.stored_width, v.stored_height)),
                color_range=v.color_range if v.color_range in ("tv", "pc") else "tv",
                route=route,
                apply_route=route is not None,
                proxy_of=None,
                depth=source_bit_depth(v.bit_depth, v.pix_fmt),
            )
        with self._lock:
            self.sources_read[source_id] = read
        return read

    def card_png(self, seg: e.CardSegment) -> Path:
        with self._lock:
            found = self.cards.get(seg.id)
        if found is not None:
            return found
        out = self.keep_dir / f"card_{seg.id}.png"
        png = _seams.render_card(seg, self.edl.timeline, self.pack, self.config, out)
        with self._lock:
            self.cards[seg.id] = png
        return png


def handles(plan: RenderPlan) -> tuple[dict[int, int], dict[int, int]]:
    """Head and tail frames per segment index, for the dissolves and spins in the plan."""
    index = {s.id: s.index for s in plan.segments}
    head: dict[int, int] = {}
    tail: dict[int, int] = {}
    for tr in plan.transitions:
        if tr.kind not in ("dissolve", "spin") or tr.into == "end":
            continue
        i = index.get(tr.into)
        if i is None or i == 0:
            continue
        head[i] = tr.cut_frame - tr.start_frame
        tail[i - 1] = tr.end_frame - tr.cut_frame
    return head, tail


def _file_crop(
    crop: tuple[int, int, int, int], src_w: int, src_h: int, read: FileRead
) -> tuple[int, int, int, int]:
    """A crop in source display pixels, carried to the pixels of the file actually read."""
    if read.width == src_w and read.height == src_h:
        return crop
    sx = read.width / src_w
    sy = read.height / src_h
    x, y, w, h = crop
    return e.snap_crop(e.Rect(x * sx, y * sy, w * sx, h * sy), read.width, read.height)


def _is_keyed(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], (list, tuple))


def _clip_frames(
    job: Job,
    *,
    source_id: str,
    indices: Sequence[int],
    crops: Callable[[int], tuple[int, int, int, int]],
    static: bool,
    size: tuple[int, int],
    zoom: float,
    look_id: str | None,
) -> tuple[Iterator[bytes], list[tuple[FrameRef, str, Kind]], tuple[str, ...]]:
    """Frames of a clip or cutaway in output order, from the file the job reads for the source."""
    info = job.media[source_id]
    assert info.video is not None and info.video.fps is not None
    read = job.read_for(source_id)
    look_filters = job.look_filters(look_id)
    fps_text = e.format_fps(e.parse_fps(info.video.fps))
    base: dict[str, Any] = {
        "kind": "clip",
        "file": read.display,
        "size": size,
        "zoom": zoom,
        "look": look_id,
        "look_filters": look_filters,
        "route": read.route,
        "apply_route": read.apply_route,
        "depth": read.depth,
        "rotation": read.rotation if read.proxy_of is None else 0,
        "matrix": read.matrix,
        "color_range": read.color_range,
        "fps": fps_text,
        "proxy_of": read.proxy_of,
    }
    first, last = min(indices), max(indices)
    count = last - first + 1
    refs: list[tuple[FrameRef, str, Kind]] = []
    if static:
        crop = crops(indices[0])
        leaf = Leaf(crop=crop, scaler="ffmpeg", **base)
        tid = job.register(leaf.transform())
        refs = [(FrameRef(source_id=source_id, frame=i), tid, "clip") for i in indices]
        frames, fw, fh = decode_frames(leaf, job.config.open_arg(read.path), first, count)

        def gen_static() -> Iterator[bytes]:
            current: bytes | None = None
            position = first - 1
            try:
                for idx in indices:
                    while position < idx:
                        nxt = next(frames, None)
                        if nxt is None:
                            raise ToolError(
                                f"source {source_id} ended before frame {idx}",
                                code="source_too_short",
                                fix="pick an in and out point inside the source",
                            )
                        current = nxt
                        position += 1
                    assert current is not None
                    yield current
            finally:
                frames.close()

        return gen_static(), refs, look_filters

    crop_of = {i: crops(i) for i in sorted(set(indices))}
    x0 = min(c[0] for c in crop_of.values())
    y0 = min(c[1] for c in crop_of.values())
    x1 = max(c[0] + c[2] for c in crop_of.values())
    y1 = max(c[1] + c[3] for c in crop_of.values())
    region = (x0, y0, x1 - x0, y1 - y0)
    tids: dict[int, str] = {}
    for i, crop in crop_of.items():
        leaf = Leaf(crop=crop, scaler="pillow", region=region, **base)
        tids[i] = job.register(leaf.transform())
    refs = [(FrameRef(source_id=source_id, frame=i), tids[i], "clip") for i in indices]
    probe_leaf = Leaf(crop=crop_of[first], scaler="pillow", region=region, **base)
    frames, fw, fh = decode_frames(
        probe_leaf, job.config.open_arg(read.path), first, count, region=region
    )

    def gen_moving() -> Iterator[bytes]:
        current: np.ndarray | None = None
        position = first - 1
        made: dict[int, bytes] = {}
        try:
            for idx in indices:
                if idx in made:
                    yield made[idx]
                    continue
                while position < idx:
                    nxt = next(frames, None)
                    if nxt is None:
                        raise ToolError(
                            f"source {source_id} ended before frame {idx}",
                            code="source_too_short",
                            fix="pick an in and out point inside the source",
                        )
                    current = np.frombuffer(nxt, dtype=np.uint8).reshape(fh, fw, 3)
                    position += 1
                assert current is not None
                x, y, w, h = crop_of[idx]
                out = crop_resize_rgb(current, (x - x0, y - y0, w, h), size).tobytes()
                made = {idx: out}
                yield out
        finally:
            frames.close()

    return gen_moving(), refs, look_filters


def produce_segment(
    job: Job, index: int, rendition: e.Rendition, planned: PlannedRendition, *, head: int, tail: int
) -> SegmentFile:
    """Render one storyline segment for one rendition to an FFV1 file in the work folder."""
    job.check_cancelled()
    seg = job.edl.video[index]
    pseg = job.plan.segments[index]
    size = (planned.width, planned.height)
    body = pseg.frames
    out = job.work_dir / f"seg_{planned.id}_{index:03d}.mkv"
    fps = job.fps
    if isinstance(seg, e.ClipSegment):
        info = job.media[seg.source]
        v = info.video
        assert v is not None and v.fps is not None
        src_fps = e.parse_fps(v.fps)
        indices = extended_frames(
            seg,
            body=body,
            head=head,
            tail=tail,
            timeline_fps=fps,
            source_fps=src_fps,
            source_frames=v.frames,
        )
        override = rendition.crops.get(seg.id)
        static = not _is_keyed(override if override is not None else seg.crop)
        read = job.read_for(seg.source)
        span = seg.out - seg.in_

        def crop_for(i: int) -> tuple[int, int, int, int]:
            position = 0.0
            if not static and span > 0:
                position = min(max((i / float(src_fps) - seg.in_) / span, 0.0), 1.0)
            c = e.effective_crop(job.edl, seg, rendition, position, v.width, v.height)
            return _file_crop(c, v.width, v.height, read)

        frames, refs, looks = _clip_frames(
            job,
            source_id=seg.source,
            indices=indices,
            crops=crop_for,
            static=static,
            size=size,
            zoom=seg.zoom,
            look_id=seg.look,
        )
        _store_ffv1(job, out, size, fps, frames, looks)
        return SegmentFile(out, size[0], size[1], head, body, tail, refs)

    if isinstance(seg, e.StillSegment):
        path = job.source_path(seg.source)
        image = load_still(path)
        src_w, src_h = image.size
        still_info = job.media.get(seg.source)
        rotation = (
            still_info.video.rotation
            if still_info is not None and still_info.video is not None
            else 0
        )
        look_filters = job.look_filters(seg.look)
        override = rendition.crops.get(seg.id)
        static = not _is_keyed(override if override is not None else seg.crop)
        positions = [0.0] * head
        positions += [(j / (body - 1)) if (body > 1 and not static) else 0.0 for j in range(body)]
        positions += [1.0 if not static else 0.0] * tail
        display = job.config.display_path(path)
        tids: dict[tuple[int, int, int, int], str] = {}
        refs_still: list[tuple[FrameRef, str, Kind]] = []
        order: list[tuple[int, int, int, int]] = []
        for p in positions:
            crop = e.effective_crop(job.edl, seg, rendition, p, src_w, src_h)
            if crop not in tids:
                leaf = Leaf(
                    kind="still",
                    file=display,
                    size=size,
                    crop=crop,
                    zoom=seg.zoom,
                    look=seg.look,
                    look_filters=look_filters,
                    rotation=rotation,
                    scaler="pillow",
                )
                tids[crop] = job.register(leaf.transform())
            order.append(crop)
            refs_still.append((FrameRef(source_id=seg.source, frame=0), tids[crop], "still"))

        def gen_still() -> Iterator[bytes]:
            # One frame in memory at a time: a panned still at 1080x1920 is 6 MB a frame.
            last: tuple[tuple[int, int, int, int], bytes] | None = None
            for crop in order:
                if last is None or last[0] != crop:
                    box = (float(crop[0]), float(crop[1]), float(crop[2]), float(crop[3]))
                    last = (
                        crop,
                        np.asarray(resize_box(image, size, box), dtype=np.uint8).tobytes(),
                    )
                yield last[1]

        _store_ffv1(job, out, size, fps, gen_still(), look_filters)
        return SegmentFile(out, size[0], size[1], head, body, tail, refs_still)

    assert isinstance(seg, e.CardSegment)
    png = job.card_png(seg)
    window = e.graphics_map(job.edl.timeline, rendition).window
    box = (window.x, window.y, window.w, window.h)
    card = load_card(png, job.edl.timeline.background)
    card_bytes = np.asarray(resize_box(card, size, box), dtype=np.uint8).tobytes()
    leaf = Leaf(
        kind="card", file=job.config.display_path(png), size=size, window=box, scaler="pillow"
    )
    tid = job.register(leaf.transform())
    total = head + body + tail
    refs_card: list[tuple[FrameRef, str, Kind]] = [
        (FrameRef(source_id=seg.id, frame=0), tid, "card")
    ] * total

    def gen_card() -> Iterator[bytes]:
        for _ in range(total):
            yield card_bytes

    _store_ffv1(job, out, size, fps, gen_card(), ())
    return SegmentFile(out, size[0], size[1], head, body, tail, refs_card)


def _store_ffv1(
    job: Job,
    out: Path,
    size: tuple[int, int],
    fps: Fraction,
    frames: Iterator[bytes],
    looks: Sequence[str],
) -> None:
    """Grade ``frames`` and store them as the FFV1 intermediate ``out`` in the job's work folder.

    ffmpeg writes through a descriptor to a fresh file that is moved onto
    ``out`` when it finishes (``Config.staged_arg``), and reads each LUT of
    the look from a pinned copy (:func:`cutscene.core.ffmpeg.bound_luts`), so
    no link or moved folder can send the write or the read elsewhere.
    """
    with (
        job.config.staged_arg(out, overwrite=False, log=job.log) as dest,
        ff.bound_luts(looks, job.config) as bound,
    ):
        write_ffv1(
            dest,
            size[0],
            size[1],
            fps,
            frames,
            look_filters=bound.filters,
            cancelled=job.cancelled,
            cwd=bound.cwd,
        )


def produce_cutaway(
    job: Job, number: int, cutaway: PlacedCutaway, rendition_id: str
) -> SegmentFile:
    """Render one cutaway at its placed size for its frames, through the clip pipeline."""
    job.check_cancelled()
    info = job.media.get(cutaway.source_id)
    if info is None or info.video is None or info.video.fps is None:
        raise InvalidInput(
            f"cutaway {cutaway.ref} names source {cutaway.source_id}, which is not a video",
            fix=f"use a video source for the overlay at {cutaway.ref}",
        )
    v = info.video
    src_fps = e.parse_fps(v.fps or "30/1")
    count = max(cutaway.end_frame - cutaway.start_frame, 0)
    indices = constant_frames(
        cutaway.in_s,
        cutaway.speed,
        count,
        timeline_fps=job.fps,
        source_fps=src_fps,
        source_frames=v.frames,
    )
    read = job.read_for(cutaway.source_id)
    if cutaway.crop is not None:
        crop_src = cutaway.crop
    else:
        crop_src = e.snap_crop(
            e.default_crop(v.width, v.height, Fraction(cutaway.w, cutaway.h)), v.width, v.height
        )
    crop = _file_crop(crop_src, v.width, v.height, read)
    size = (cutaway.w, cutaway.h)
    out = job.work_dir / f"cut_{rendition_id}_{number:03d}.mkv"
    if count == 0:
        return SegmentFile(out, size[0], size[1], 0, 0, 0, [])
    frames, refs, looks = _clip_frames(
        job,
        source_id=cutaway.source_id,
        indices=indices,
        crops=lambda _i: crop,
        static=True,
        size=size,
        zoom=1.0,
        look_id=cutaway.look,
    )
    _store_ffv1(job, out, size, job.fps, frames, looks)
    return SegmentFile(out, size[0], size[1], 0, count, 0, refs)


def produce_all(
    job: Job,
    rendition: e.Rendition,
    planned: PlannedRendition,
    cutaways: Sequence[PlacedCutaway],
    *,
    workers: int,
    on_done: Callable[[str], None] | None = None,
) -> tuple[list[SegmentFile], list[SegmentFile]]:
    """Render every segment and cutaway of a rendition, ``workers`` at a time, in a stable order."""
    head, tail = handles(job.plan)
    seg_jobs = [
        (i, head.get(i, 0), tail.get(i, 0))
        for i in range(len(job.edl.video))
        if job.plan.segments[i].frames > 0
    ]

    def run_segment(item: tuple[int, int, int]) -> SegmentFile:
        i, h, t = item
        result = produce_segment(job, i, rendition, planned, head=h, tail=t)
        if on_done is not None:
            on_done(f"segment {job.edl.video[i].id}")
        return result

    def run_cutaway(item: tuple[int, PlacedCutaway]) -> SegmentFile:
        n, c = item
        result = produce_cutaway(job, n, c, planned.id)
        if on_done is not None:
            on_done(f"cutaway {c.ref}")
        return result

    if workers <= 1:
        segs = [run_segment(item) for item in seg_jobs]
        cuts = [run_cutaway(item) for item in enumerate(cutaways)]
        return segs, cuts
    with ThreadPoolExecutor(max_workers=workers) as pool:
        seg_futures = [pool.submit(run_segment, item) for item in seg_jobs]
        cut_futures = [pool.submit(run_cutaway, item) for item in enumerate(cutaways)]
        segs = [f.result() for f in seg_futures]
        cuts = [f.result() for f in cut_futures]
    by_index: dict[int, SegmentFile] = {}
    for (i, _, _), sf in zip(seg_jobs, segs, strict=True):
        by_index[i] = sf
    return [by_index[i] for i, _, _ in seg_jobs], cuts


# ---------------------------------------------------------------- composing frames


class _Reader:
    """Sequential reader of one FFV1 file with random access forward and a one-frame cache."""

    def __init__(self, sf: SegmentFile) -> None:
        self.sf = sf
        self._iter: Generator[bytes, None, None] | None = None
        self._source: safefs.FileArg | None = None
        self._pos = -1
        self._frame: np.ndarray | None = None

    def get(self, index: int) -> Pic:
        if index < 0 or index >= len(self.sf.frames):
            raise ToolError(
                f"frame {index} is outside the {len(self.sf.frames)} frames rendered for {self.sf.path.name}",
                code="internal",
            )
        if self._iter is None and self._pos < index:
            self._source = safefs.open_arg(self.sf.path)
            args: list[Any] = [
                "-i",
                self._source,
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
            self._iter = stream_frames(args, self.sf.width * self.sf.height * 3)
        if index < self._pos:
            raise ToolError("segment frames were requested out of order", code="internal")
        while self._pos < index:
            assert self._iter is not None
            data = next(self._iter, None)
            if data is None:
                raise ToolError(
                    f"{self.sf.path.name} holds fewer frames than were rendered into it",
                    code="internal",
                )
            self._frame = np.frombuffer(data, dtype=np.uint8).reshape(
                self.sf.height, self.sf.width, 3
            )
            self._pos += 1
        assert self._frame is not None
        if index == len(self.sf.frames) - 1:
            # Read to the end, so the decoder exits on its own and its exit status is checked.
            rest = self._iter
            self._iter = None
            if rest is not None:
                for _ in rest:
                    pass
            self._release()
        ref, tid, kind = self.sf.frames[index]
        return Pic(self._frame, [ref], tid, kind)

    def _release(self) -> None:
        if self._source is not None:
            self._source.close()
            self._source = None

    def close(self) -> None:
        if self._iter is not None:
            self._iter.close()
            self._iter = None
        self._release()


@dataclass
class _Graphic:
    g: PlacedGraphic
    rgb: np.ndarray
    alpha: np.ndarray
    opaque: bool


def _load_graphic(g: PlacedGraphic) -> _Graphic:
    with Image.open(g.png) as opened:
        img = opened.convert("RGBA")
    if img.size != (g.w, g.h):
        img = img.resize((g.w, g.h), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = (arr[:, :, 3:4].astype(np.float32)) / np.float32(255.0)
    return _Graphic(g, rgb, alpha, bool(np.all(arr[:, :, 3] == 255)))


def _fade(start: int, end: int, fade_in: int, fade_out: int, f: int) -> float:
    a = 1.0
    if fade_in > 0:
        a = min(a, (f - start + 1) / (fade_in + 1))
    if fade_out > 0:
        a = min(a, (end - f) / (fade_out + 1))
    return max(min(a, 1.0), 0.0)


def compose_rendition(
    job: Job,
    rendition: e.Rendition,
    planned: PlannedRendition,
    segments: Sequence[SegmentFile],
    cutaways: Sequence[tuple[PlacedCutaway, SegmentFile]],
    graphics: Sequence[PlacedGraphic],
    encoder: Proc,
    rows: list[ProvenanceRow],
    *,
    progress: Callable[[int], None] | None = None,
) -> int:
    """Build every output frame of one rendition, write it to ``encoder`` and append its provenance row.

    Returns the number of frames written.
    """
    plan = job.plan
    total = plan.total_frames
    width, height = planned.width, planned.height
    seg_by_index: dict[int, SegmentFile] = {}
    shown = [s for s in plan.segments if s.frames > 0]
    for s, sf in zip(shown, segments, strict=True):
        seg_by_index[s.index] = sf
    readers: dict[int, _Reader] = {}
    cut_readers = [(_Reader(sf), c) for c, sf in cutaways]
    layers = [_load_graphic(g) for g in graphics]

    def reader(i: int) -> _Reader:
        r = readers.get(i)
        if r is None:
            r = _Reader(seg_by_index[i])
            readers[i] = r
        return r

    into: dict[str, Any] = {}
    for tr in plan.transitions:
        into[tr.into] = tr
    edl_trans = {tid: job.edl.transition_into(tid) for tid in into}
    next_shown: dict[int, int | None] = {}
    prev_shown: dict[int, int | None] = {}
    for k, s in enumerate(shown):
        next_shown[s.index] = shown[k + 1].index if k + 1 < len(shown) else None
        prev_shown[s.index] = shown[k - 1].index if k > 0 else None

    def dip_color(target: str) -> tuple[int, int, int]:
        tr = edl_trans.get(target)
        color = getattr(tr, "color", None) or job.edl.timeline.background
        return hex_rgb(color)

    def apply_dip(pic: Pic, color: tuple[int, int, int], amount: float) -> Pic:
        amount = round(amount, 6)
        hex_color = "#{:02X}{:02X}{:02X}".format(*color)
        tid = job.register({"op": "dip", "color": hex_color, "amount": amount, "parts": [pic.tid]})
        return Pic(dip(pic.rgb, color, amount), pic.refs, tid, pic.kind)

    def combine(
        kind: str, target: str, out_pic: Pic, in_pic: Pic, k: int, before: int, after: int
    ) -> Pic:
        if kind == "dissolve":
            alpha = round((k + 0.5) / max(before + after, 1), 6)
            tid = job.register(
                {"op": "dissolve", "alpha": alpha, "parts": [out_pic.tid, in_pic.tid]}
            )
            return Pic(
                blend(out_pic.rgb, in_pic.rgb, alpha), out_pic.refs + in_pic.refs, tid, "blend"
            )
        tr = edl_trans.get(target)
        degrees = float(getattr(tr, "degrees", 40.0))
        out_side, in_side, alpha = spin_params(k, before, after, degrees)
        parts: list[str] = []
        pictures: list[np.ndarray] = []
        refs: list[FrameRef] = []
        kinds: list[Kind] = []
        if out_side is not None:
            pictures.append(spin_frame(out_pic.rgb, out_side["angle"], out_side["blur"]))
            parts.append(out_pic.tid)
            refs += out_pic.refs
            kinds.append(out_pic.kind)
        if in_side is not None:
            pictures.append(spin_frame(in_pic.rgb, in_side["angle"], in_side["blur"]))
            parts.append(in_pic.tid)
            refs += in_pic.refs
            kinds.append(in_pic.kind)
        tid = job.register(
            {"op": "spin", "out": out_side, "in": in_side, "alpha": alpha, "parts": parts}
        )
        if len(pictures) == 2:
            return Pic(blend(pictures[0], pictures[1], alpha), refs, tid, "blend")
        return Pic(pictures[0], refs, tid, kinds[0])

    seg_cursor = 0
    written = 0
    try:
        for f in range(total):
            if f % 8 == 0:
                job.check_cancelled()
            while seg_cursor < len(shown) - 1 and f >= shown[seg_cursor].end_frame:
                prev = shown[seg_cursor].index
                seg_cursor += 1
                before_prev = prev_shown.get(prev)
                if before_prev is not None and before_prev in readers:
                    readers.pop(before_prev).close()
            cur = shown[seg_cursor]
            sf = seg_by_index[cur.index]
            pic = reader(cur.index).get(sf.head + (f - cur.start_frame))

            tr_in = into.get(cur.id)
            if (
                tr_in is not None
                and tr_in.kind in ("dissolve", "spin")
                and prev_shown.get(cur.index) is not None
                and tr_in.cut_frame <= f < tr_in.end_frame
            ):
                p_index = prev_shown[cur.index]
                assert p_index is not None
                psf = seg_by_index[p_index]
                out_pic = reader(p_index).get(psf.head + psf.body + (f - tr_in.cut_frame))
                pic = combine(
                    tr_in.kind,
                    cur.id,
                    out_pic,
                    pic,
                    f - tr_in.start_frame,
                    tr_in.cut_frame - tr_in.start_frame,
                    tr_in.end_frame - tr_in.cut_frame,
                )
            n_index = next_shown.get(cur.index)
            if n_index is not None:
                nxt = job.plan.segments[n_index]
                tr_next = into.get(nxt.id)
                if (
                    tr_next is not None
                    and tr_next.kind in ("dissolve", "spin")
                    and tr_next.start_frame <= f < tr_next.cut_frame
                ):
                    in_pic = reader(n_index).get(f - tr_next.start_frame)
                    pic = combine(
                        tr_next.kind,
                        nxt.id,
                        pic,
                        in_pic,
                        f - tr_next.start_frame,
                        tr_next.cut_frame - tr_next.start_frame,
                        tr_next.end_frame - tr_next.cut_frame,
                    )
            # Dips: up from the color after a cut (or at the start), down to it before one (or at the end).
            if tr_in is not None and tr_in.kind == "dip" and tr_in.cut_frame <= f < tr_in.end_frame:
                n = tr_in.end_frame - tr_in.cut_frame
                k = f - tr_in.cut_frame
                pic = apply_dip(pic, dip_color(cur.id), 1.0 - (k + 1) / (n + 1))
            if n_index is not None:
                nxt = job.plan.segments[n_index]
                tr_next = into.get(nxt.id)
                if (
                    tr_next is not None
                    and tr_next.kind == "dip"
                    and tr_next.start_frame <= f < tr_next.cut_frame
                ):
                    n = tr_next.cut_frame - tr_next.start_frame
                    k = f - tr_next.start_frame
                    pic = apply_dip(pic, dip_color(nxt.id), (k + 1) / (n + 1))
            tr_end = into.get("end")
            if (
                tr_end is not None
                and tr_end.kind == "dip"
                and tr_end.start_frame <= f < tr_end.end_frame
            ):
                n = tr_end.end_frame - tr_end.start_frame
                k = f - tr_end.start_frame
                pic = apply_dip(pic, dip_color("end"), (k + 1) / (n + 1))

            # Cutaways, bottom to top.
            for r, c in cut_readers:
                if not c.start_frame <= f < c.end_frame:
                    continue
                cpic = r.get(f - c.start_frame)
                alpha = round(
                    c.opacity
                    * _fade(c.start_frame, c.end_frame, c.fade_in_frames, c.fade_out_frames, f),
                    6,
                )
                if alpha <= 0.0:
                    continue
                covers = c.x <= 0 and c.y <= 0 and c.x + c.w >= width and c.y + c.h >= height
                if covers and alpha >= 1.0:
                    if c.w == width and c.h == height and c.x == 0 and c.y == 0:
                        pic = Pic(cpic.rgb, cpic.refs, cpic.tid, cpic.kind)
                        continue
                    # The cutaway hides the storyline, so the frame comes from the cutaway alone.
                    canvas = np.zeros((height, width, 3), dtype=np.uint8)
                    canvas = composite_region(canvas, cpic.rgb, c.x, c.y, 1.0)
                    tid = job.register(
                        {
                            "op": "place",
                            "rect": [c.x, c.y, c.w, c.h],
                            "size": [width, height],
                            "parts": [cpic.tid],
                        }
                    )
                    pic = Pic(canvas, cpic.refs, tid, cpic.kind)
                    continue
                canvas = composite_region(pic.rgb.copy(), cpic.rgb, c.x, c.y, alpha)
                tid = job.register(
                    {
                        "op": "cutaway",
                        "rect": [c.x, c.y, c.w, c.h],
                        "alpha": alpha,
                        "parts": [pic.tid, cpic.tid],
                    }
                )
                pic = Pic(canvas, pic.refs + cpic.refs, tid, "blend")

            frame = pic.rgb
            refs, tid, kind = pic.refs, pic.tid, pic.kind
            for layer in layers:
                g = layer.g
                if not g.start_frame <= f < g.end_frame:
                    continue
                factor = g.opacity * _fade(
                    g.start_frame, g.end_frame, g.fade_in_frames, g.fade_out_frames, f
                )
                if factor <= 0.0:
                    continue
                if (
                    g.role == "overlay"
                    and layer.opaque
                    and factor >= 1.0
                    and g.x <= 0
                    and g.y <= 0
                    and g.x + g.w >= width
                    and g.y + g.h >= height
                ):
                    refs = [FrameRef(source_id=g.ref, frame=0)]
                    tid = job.register(
                        {
                            "op": "graphic",
                            "png": job.config.display_path(g.png),
                            "size": [width, height],
                        }
                    )
                    kind = "graphic"
                if not frame.flags.writeable:
                    frame = frame.copy()
                frame = composite_region(
                    frame, layer.rgb, g.x, g.y, layer.alpha * np.float32(factor)
                )
            encoder.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            rows.append(
                ProvenanceRow(
                    out_frame=f, rendition=planned.id, kind=kind, sources=refs, transform_id=tid
                )
            )
            written += 1
            if progress is not None and f % 15 == 0:
                progress(f)
    finally:
        for r in readers.values():
            r.close()
        for r, _ in cut_readers:
            r.close()
    return written
