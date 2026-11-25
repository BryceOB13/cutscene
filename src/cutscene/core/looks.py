"""Looks: the allowlisted grade, its ffmpeg filter strings, and color measurement.

A look in edl/1 is a LUT (a ``.cube`` file), a chain of filters from
``cutscene.core.edl.LOOK_FILTERS``, or a LUT followed by filters. Looks are
text that agents and packs write, so this module is the one place where
caller-supplied text becomes ffmpeg arguments, and it lets through only what
the allowlist names:

- a filter name from ``LOOK_FILTERS``;
- an option name from :data:`LOOK_OPTIONS` for that filter (options that read
  or write files, such as ``curves=psfile`` and ``curves=plot``, are not in it);
- a value that is a number, or a short string of letters, digits, spaces and
  ``. + - * / ( )``, inside the range the filter accepts;
- a LUT that is a ``.cube`` file inside the pack or the allowed roots.

Every value is escaped for both levels of ffmpeg's filtergraph syntax, so a
path with spaces, colons or quotes stays one value.

Public functions:

- :func:`check_look` gives the validator (M4) and the photo pipeline (P1) the
  same test without raising.
- :func:`look_filters` gives the renderer (M5) the filter strings in order.
- :func:`apply_look` grades a still through the same filters (P1).
- :func:`lab_patch` and :func:`delta_e2000` measure color drift for the
  ``looks_consistent`` check (M8) and the carousel spread check (P1).

Error codes: ``look_not_allowed`` (refused: a filter, option or LUT outside the
allowlist), ``invalid_input`` (an option value of the wrong type or out of
range, an empty patch), ``look_failed`` (ffmpeg returned a graded still of
the wrong size).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cutscene.core.edl import LOOK_FILTERS, Look
from cutscene.errors import InvalidInput, PathRefused, Refused, ToolError

if TYPE_CHECKING:
    from PIL import Image

    from cutscene.config import Config
    from cutscene.schemas.pack import PackBundle

__all__ = [
    "EXPRESSION_OPTIONS",
    "LOOK_OPTIONS",
    "apply_look",
    "check_look",
    "delta_e2000",
    "escape_filter_value",
    "expression_problem",
    "lab_patch",
    "look_filters",
    "srgb_to_lab",
]

_Kind = Literal["expr", "float", "int", "bool", "rational", "flags", "text"]


@dataclass(frozen=True)
class _Opt:
    """One filter option: its type, its range, and the names it accepts in place of a number."""

    kind: _Kind
    low: float | None = None
    high: float | None = None
    names: tuple[str, ...] = ()


def _opts(kind: _Kind, low: float | None, high: float | None, *names: str) -> _Opt:
    return _Opt(kind, low, high, tuple(names))


_UNSHARP_SIZE = _opts("int", 3, 23)
_UNSHARP_AMOUNT = _opts("float", -2, 5)
_NOISE_SEED = _opts("int", -1, 2147483647)
_NOISE_STRENGTH = _opts("int", 0, 100)
_NOISE_FLAGS = _opts("flags", None, None)

# Read from ``ffmpeg -h filter=<name>`` (ffmpeg 8.1) and the filter
# documentation. Ranges for expression options (eq, hue, vignette) apply when
# the value is a plain number; an expression string is passed through.
_OPTIONS: dict[str, dict[str, _Opt]] = {
    "eq": {
        "contrast": _opts("expr", -1000, 1000),
        "brightness": _opts("expr", -1, 1),
        "saturation": _opts("expr", 0, 3),
        "gamma": _opts("expr", 0.1, 10),
        "gamma_r": _opts("expr", 0.1, 10),
        "gamma_g": _opts("expr", 0.1, 10),
        "gamma_b": _opts("expr", 0.1, 10),
        "gamma_weight": _opts("expr", 0, 1),
        "eval": _opts("int", 0, 1, "init", "frame"),
    },
    "curves": {
        "preset": _opts(
            "int",
            0,
            10,
            "none",
            "color_negative",
            "cross_process",
            "darker",
            "increase_contrast",
            "lighter",
            "linear_contrast",
            "medium_contrast",
            "negative",
            "strong_contrast",
            "vintage",
        ),
        "master": _Opt("text"),
        "m": _Opt("text"),
        "red": _Opt("text"),
        "r": _Opt("text"),
        "green": _Opt("text"),
        "g": _Opt("text"),
        "blue": _Opt("text"),
        "b": _Opt("text"),
        "all": _Opt("text"),
        "interp": _opts("int", 0, 1, "natural", "pchip"),
    },
    "colorbalance": {
        **{name: _opts("float", -1, 1) for name in ("rs", "gs", "bs", "rm", "gm", "bm")},
        **{name: _opts("float", -1, 1) for name in ("rh", "gh", "bh")},
        "pl": _Opt("bool"),
    },
    "colortemperature": {
        "temperature": _opts("float", 1000, 40000),
        "mix": _opts("float", 0, 1),
        "pl": _opts("float", 0, 1),
    },
    "hue": {
        "h": _opts("expr", None, None),
        "s": _opts("expr", -10, 10),
        "b": _opts("expr", -10, 10),
    },
    "vibrance": {
        "intensity": _opts("float", -2, 2),
        "rbal": _opts("float", -10, 10),
        "gbal": _opts("float", -10, 10),
        "bbal": _opts("float", -10, 10),
        "rlum": _opts("float", 0, 1),
        "glum": _opts("float", 0, 1),
        "blum": _opts("float", 0, 1),
        "alternate": _Opt("bool"),
    },
    "unsharp": {
        **{
            name: _UNSHARP_SIZE
            for name in (
                "luma_msize_x",
                "lx",
                "luma_msize_y",
                "ly",
                "chroma_msize_x",
                "cx",
                "chroma_msize_y",
                "cy",
                "alpha_msize_x",
                "ax",
                "alpha_msize_y",
                "ay",
            )
        },
        **{
            name: _UNSHARP_AMOUNT
            for name in (
                "luma_amount",
                "la",
                "chroma_amount",
                "ca",
                "alpha_amount",
                "aa",
            )
        },
    },
    "vignette": {
        "angle": _opts("expr", 0, math.pi / 2),
        "a": _opts("expr", 0, math.pi / 2),
        "x0": _opts("expr", None, None),
        "y0": _opts("expr", None, None),
        "mode": _opts("int", 0, 1, "forward", "backward"),
        "eval": _opts("int", 0, 1, "init", "frame"),
        "dither": _Opt("bool"),
        "aspect": _opts("rational", 0, None),
    },
    "noise": {
        **{f"{c}_seed": _NOISE_SEED for c in ("all", "c0", "c1", "c2", "c3")},
        **{f"{c}_strength": _NOISE_STRENGTH for c in ("all", "c0", "c1", "c2", "c3")},
        **{f"{c}s": _NOISE_STRENGTH for c in ("all", "c0", "c1", "c2", "c3")},
        **{f"{c}_flags": _NOISE_FLAGS for c in ("all", "c0", "c1", "c2", "c3")},
        **{f"{c}f": _NOISE_FLAGS for c in ("all", "c0", "c1", "c2", "c3")},
    },
    "gblur": {
        "sigma": _opts("float", 0, 1024),
        "steps": _opts("int", 1, 6),
        "planes": _opts("int", 0, 15),
    },
}

LOOK_OPTIONS: dict[str, frozenset[str]] = {name: frozenset(_OPTIONS[name]) for name in LOOK_FILTERS}
"""The option names each allowlisted filter takes. Options that read or write files are left out."""

EXPRESSION_OPTIONS: dict[str, frozenset[str]] = {
    name: frozenset(option for option, spec in _OPTIONS[name].items() if spec.kind == "expr")
    for name in LOOK_FILTERS
}
"""The options of each filter that take an ffmpeg expression (:func:`expression_problem` checks them)."""

_ARG_TEXT = re.compile(r"^[A-Za-z0-9_.+\-*/() ]{1,200}$")
_NOISE_FLAG_TEXT = re.compile(r"^[aptu]([+][aptu])*$")
_RATIONAL_TEXT = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:/[0-9]+(?:\.[0-9]+)?)?$")
_BOOL_TEXT = {"true": "1", "false": "0", "1": "1", "0": "0"}

EXPRESSION_FUNCTIONS = frozenset(
    {
        "abs", "acos", "asin", "atan", "atan2", "between", "bitand", "bitor", "ceil", "clip",
        "cos", "cosh", "eq", "exp", "floor", "gauss", "gt", "gte", "hypot", "if", "ifnot",
        "isinf", "isnan", "lerp", "log", "lt", "lte", "max", "min", "mod", "not", "pow",
        "round", "sgn", "sin", "sinh", "sqrt", "squish", "tan", "tanh", "trunc",
    }
)  # fmt: skip
"""Functions an expression may call: pure ones, whose value depends only on their arguments.

``time`` (the wall clock), ``random``, ``ld`` and ``st`` (stored state),
``while``, ``root``, ``taylor`` and ``print`` are left out, as is every name not
listed, so an expression cannot grade two frames differently."""

EXPRESSION_CONSTANTS = frozenset({"PI", "E", "PHI"})
"""Constants every expression may name."""

FRAME_SIZE_NAMES: dict[str, frozenset[str]] = {"vignette": frozenset({"w", "h", "W", "H"})}
"""Names a filter's expressions may use that are the same on every frame: the frame's size."""

_EXPR_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_EXPR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def expression_problem(filter_name: str, option: str, text: str) -> str | None:
    """What makes an expression option unsafe to render, or ``None``.

    An expression may hold numbers, operators, parentheses, the constants
    ``PI``, ``E`` and ``PHI``, the pure functions of
    :data:`EXPRESSION_FUNCTIONS` and, for ``vignette``, the frame size. Any
    other name is refused: the frame variables (``n``, ``t``, ``pos``,
    ``pts``), ``time`` (the wall clock), ``random`` and the stored state of
    ``ld`` and ``st`` would grade frames differently, so ``reference_frame``
    and the provenance check would rebuild another picture than the one
    delivered.
    """
    names = _EXPR_NAME.findall(_EXPR_NUMBER.sub(" ", text))
    allowed = (
        EXPRESSION_FUNCTIONS | EXPRESSION_CONSTANTS | FRAME_SIZE_NAMES.get(filter_name, frozenset())
    )
    unknown = sorted({name for name in names if name not in allowed})
    if not unknown:
        return None
    shown = ", ".join(unknown[:3]) + (f" and {len(unknown) - 3} more" if len(unknown) > 3 else "")
    return (
        f"{filter_name} {option} uses {shown}; an expression may use numbers, PI, E, PHI and "
        "pure functions such as sin, abs or floor, so every frame gets the same grade"
    )


PROBLEMS_LISTED = 3
"""Problems a refused look lists in its error at most; the rest are counted (``validate_edl``
returns them all), so the envelope stays within the 500 tokens of docs/internals/contracts.md section 2."""

# ---------------------------------------------------------------- checking


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


_NUMBER_TEXT = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$")


def _numeric(opt: _Opt, value: Any) -> float | None:
    """The value as a number: a JSON number, or for numeric options a string such as "1.5"."""
    number = _num(value)
    if number is not None or opt.kind in ("text", "flags") or not isinstance(value, str):
        return number
    return float(value) if _NUMBER_TEXT.match(value.strip()) else None


def _range_text(opt: _Opt) -> str:
    if opt.low is not None and opt.high is not None:
        return f"from {_fmt_number(opt.low)} to {_fmt_number(opt.high)}"
    if opt.low is not None:
        return f"at least {_fmt_number(opt.low)}"
    if opt.high is not None:
        return f"at most {_fmt_number(opt.high)}"
    return "any number"


def _in_range(opt: _Opt, value: float) -> bool:
    if not math.isfinite(value):
        return False
    if opt.low is not None and value < opt.low - 1e-12:
        return False
    return not (opt.high is not None and value > opt.high + 1e-12)


def _value_problem(filter_name: str, option: str, opt: _Opt, value: Any) -> str | None:
    """What is wrong with one option value, or ``None``.

    A string that is a plain number counts as that number for every option
    except curve points and noise flags, so ``"1.5"`` and ``1.5`` pass or fail
    alike.
    """
    if _num(value) is None and not isinstance(value, str):
        return f"{filter_name} {option} must be a number or a short text value, not {type(value).__name__}"
    if isinstance(value, str) and not _ARG_TEXT.match(value):
        return (
            f"{filter_name} {option} value {value!r} has characters outside letters, digits, "
            "spaces and . + - * / ( )"
        )
    number = _numeric(opt, value)
    if opt.kind == "bool":
        if number is not None:
            return None if number in (0.0, 1.0) else f"{filter_name} {option} takes 0 or 1"
        return None if str(value).lower() in _BOOL_TEXT else f"{filter_name} {option} takes 0 or 1"
    if opt.kind == "flags":
        if isinstance(value, str) and _NOISE_FLAG_TEXT.match(value):
            return None
        return f"{filter_name} {option} takes flags a, p, t or u joined with +, such as t+u"
    if opt.kind == "text":
        if number is not None:
            return f"{filter_name} {option} takes points such as '0/0 0.5/0.58 1/1', not a number"
        return None
    if opt.kind == "rational":
        if number is not None:
            return (
                None
                if _in_range(opt, number)
                else f"{filter_name} {option} must be {_range_text(opt)}"
            )
        if isinstance(value, str) and _RATIONAL_TEXT.match(value):
            return None
        return f"{filter_name} {option} takes a number or a ratio such as 16/9"
    if opt.kind in ("int", "float"):
        if number is None:
            if opt.names and value in opt.names:
                return None
            named = f", or one of {', '.join(opt.names)}" if opt.names else ""
            return f"{filter_name} {option} takes a number {_range_text(opt)}{named}, not {value!r}"
        if opt.kind == "int" and number != int(number):
            return f"{filter_name} {option} takes a whole number {_range_text(opt)}"
        if not _in_range(opt, number):
            return f"{filter_name} {option} is {_fmt_number(number)}; it must be {_range_text(opt)}"
        if filter_name == "unsharp" and opt is _UNSHARP_SIZE and int(number) % 2 == 0:
            return f"unsharp {option} must be odd, from 3 to 23"
        return None
    # "expr": a plain number is range-checked; an expression's names are checked
    # by expression_problem, as a refusal (_look_problems).
    if number is not None and not _in_range(opt, number):
        return f"{filter_name} {option} is {_fmt_number(number)}; it must be {_range_text(opt)}"
    return None


def check_look(look: Look) -> list[tuple[str, str]]:
    """Every problem with a look as ``(pointer relative to the look, problem)``; ``[]`` when it is fine.

    Pointers are RFC 6901 paths inside the look, such as ``/filters/1/name``
    or ``/filters/0/args/contrast``; the validator prefixes the look's own
    pointer. The test is the same one :func:`look_filters` applies, minus the
    LUT's location, which needs the configuration.
    """
    return [(pointer, problem) for pointer, problem, _ in _look_problems(look)]


def _look_problems(look: Look) -> list[tuple[str, str, bool]]:
    """``(pointer, problem, refused)``: ``refused`` is true for anything outside the allowlist."""
    problems: list[tuple[str, str, bool]] = []
    if look.lut is not None and not str(look.lut).lower().endswith(".cube"):
        problems.append(("/lut", f"the LUT {look.lut} is not a .cube file", True))
    allowed_names = ", ".join(LOOK_FILTERS)
    for i, flt in enumerate(look.filters):
        name = str(flt.name)
        if name not in LOOK_OPTIONS:
            problems.append(
                (
                    f"/filters/{i}/name",
                    f"{name} is not an allowed look filter; use one of {allowed_names}",
                    True,
                )
            )
            continue
        specs = _OPTIONS[name]
        args: Mapping[str, Any] = flt.args or {}
        for option, value in args.items():
            spec = specs.get(str(option))
            if spec is None:
                takes = ", ".join(sorted(specs))
                problems.append(
                    (
                        f"/filters/{i}/args/{_escape_pointer(str(option))}",
                        f"{name} takes no option {option}; it takes {takes}",
                        True,
                    )
                )
                continue
            where = f"/filters/{i}/args/{_escape_pointer(str(option))}"
            problem = _value_problem(name, str(option), spec, value)
            if problem:
                problems.append((where, problem, False))
                continue
            if spec.kind == "expr" and isinstance(value, str) and _numeric(spec, value) is None:
                # A name off the expression allowlist is refused like a filter off
                # the look allowlist: it would grade frames differently.
                unsafe = expression_problem(name, str(option), value)
                if unsafe:
                    problems.append((where, unsafe, True))
    return problems


def _escape_pointer(part: str) -> str:
    return part.replace("~", "~0").replace("/", "~1")


# ---------------------------------------------------------------- filter strings


def _fmt_number(value: float | int) -> str:
    """A number as ffmpeg reads it: whole numbers without a decimal point, others in shortest form."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    text = repr(float(value))
    if "e" in text or "E" in text:
        text = f"{value:.12f}".rstrip("0").rstrip(".")
    return text


def escape_filter_value(value: str) -> str:
    """Escape a value for both levels of ffmpeg's filtergraph syntax.

    Level one is the filter's option list, where ``\\``, ``'`` and ``:`` are
    special. Level two is the filtergraph, where ``\\``, ``'``, ``[``, ``]``,
    ``,`` and ``;`` are special. Each level prefixes its special characters
    with a backslash, in that order, so the filter receives ``value``
    unchanged.
    """
    first = re.sub(r"([\\':])", r"\\\1", value)
    return re.sub(r"([\\'\[\],;])", r"\\\1", first)


def _format_value(filter_name: str, option: str, value: Any) -> str:
    spec = _OPTIONS[filter_name][option]
    number = _numeric(spec, value)
    if spec.kind == "bool":
        if number is not None:
            return "1" if number else "0"
        return _BOOL_TEXT[str(value).lower()]
    if number is not None:
        return _fmt_number(int(number) if spec.kind == "int" else number)
    return escape_filter_value(str(value))


def _resolve_lut(ref: str, config: Config, pack: PackBundle | None) -> Path:
    from cutscene.schemas.pack import resolve_asset

    if not ref.lower().endswith(".cube"):
        raise Refused(
            f"the LUT {ref} is not a .cube file",
            code="look_not_allowed",
            fix="set lut to a .cube file inside the pack or the footage roots, such as pack:looks/warm.cube",
        )
    try:
        path = resolve_asset(ref, config, pack)
    except PathRefused as exc:
        raise Refused(
            f"the LUT {ref} is outside the pack and the allowed roots: {exc.message}",
            code="look_not_allowed",
            fix="put the .cube file inside the pack (pack:looks/<name>.cube) or a footage root",
            details={"path": ref},
        ) from None
    if path.suffix.lower() != ".cube" or not path.is_file():
        raise Refused(
            f"the LUT {ref} resolves to {config.display_path(path)}, which is not a .cube file",
            code="look_not_allowed",
            fix="set lut to a .cube file, such as pack:looks/warm.cube",
        )
    return path


def look_filters(look: Look, *, config: Config, pack: PackBundle | None) -> list[str]:
    """The look as ffmpeg filter strings, in order: the LUT first, then one string per filter.

    A LUT becomes ``lut3d=file=<path>:interp=tetrahedral`` with the path
    resolved through the pack or the roots and escaped. Each filter becomes
    ``name`` or ``name=option=value:option=value`` with options in the order
    the look lists them.

    Raises :class:`cutscene.errors.Refused` with code ``look_not_allowed`` for
    a filter outside ``LOOK_FILTERS``, an option outside :data:`LOOK_OPTIONS`,
    or a LUT that is not a ``.cube`` file inside the pack or the roots, and
    :class:`cutscene.errors.InvalidInput` for a value of the wrong type or out
    of range.
    """
    problems = _look_problems(look)
    listed: dict[str, Any] = {
        "problems": [{"path": p, "message": m[:200]} for p, m, _ in problems[:PROBLEMS_LISTED]]
    }
    if len(problems) > PROBLEMS_LISTED:
        listed["problems_left_out"] = len(problems) - PROBLEMS_LISTED
    refusals = [(p, m) for p, m, refused in problems if refused]
    if refusals:
        pointer, message = refusals[0]
        raise Refused(
            message,
            code="look_not_allowed",
            fix=f"remove or replace the look entry at {pointer}; allowed filters: "
            + ", ".join(LOOK_FILTERS),
            details=listed,
        )
    if problems:
        pointer, message, _ = problems[0]
        raise InvalidInput(
            message,
            fix=f"change the value at {pointer} to one the filter accepts",
            details=listed,
        )
    out: list[str] = []
    if look.lut is not None:
        lut = _resolve_lut(str(look.lut), config, pack)
        out.append(f"lut3d=file={escape_filter_value(str(lut))}:interp=tetrahedral")
    for flt in look.filters:
        name = str(flt.name)
        if not flt.args:
            out.append(name)
            continue
        parts = [f"{key}={_format_value(name, str(key), value)}" for key, value in flt.args.items()]
        out.append(f"{name}=" + ":".join(parts))
    return out


# ---------------------------------------------------------------- grading stills


def apply_look(
    image: Image.Image, look: Look, *, config: Config, pack: PackBundle | None
) -> Image.Image:
    """Grade a still through the same filters a clip gets, and return a new image.

    The picture goes to ffmpeg as 8-bit RGB through a pipe, passes the chain
    from :func:`look_filters`, and comes back as 8-bit RGB at the same size.
    ffmpeg converts to YUV only for the filters that need it (``eq``,
    ``hue``, ``vignette``), with accurate rounding and full chroma
    interpolation; an identity ``eq`` measured a mean error of 0.4 levels
    (at most 2) on random pixels, and an identity LUT 0.003 levels.
    An alpha channel is kept as it was. A look with no LUT and no filters
    returns an unchanged copy.
    """
    from PIL import Image as PILImage

    from cutscene.core import ffmpeg as ff

    chain = look_filters(look, config=config, pack=pack)
    if not chain:
        return image.copy()
    for entry in chain:
        ff.require(entry.split("=", 1)[0])
    alpha = None
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        rgb = rgba.convert("RGB")
    else:
        rgb = image.convert("RGB")
    width, height = rgb.size
    with ff.bound_luts(chain, config) as bound:
        result = _grade_still(ff, bound.filters, bound.cwd, rgb, width, height)
    expected = width * height * 3
    data = result.stdout[:expected]
    if len(data) != expected:
        raise ToolError(
            f"ffmpeg returned {len(data)} bytes for a {width}x{height} graded still; expected {expected}",
            code="look_failed",
        )
    graded = PILImage.frombytes("RGB", (width, height), data)
    if alpha is not None:
        graded.putalpha(alpha)
    return graded


# ---------------------------------------------------------------- color measurement

_D65 = (0.95047, 1.0, 1.08883)
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def _linearize(values: np.ndarray) -> np.ndarray:
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def _xyz_to_lab(xyz: np.ndarray) -> tuple[float, float, float]:
    ratios = np.asarray(xyz, dtype=np.float64) / np.asarray(_D65)
    delta = 6.0 / 29.0
    f = np.where(ratios > delta**3, np.cbrt(ratios), ratios / (3 * delta**2) + 4.0 / 29.0)
    lightness = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return float(lightness), float(a), float(b)


def srgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """CIELAB (D65) of one sRGB color given as 0 to 255 values."""
    values = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    return _xyz_to_lab(_SRGB_TO_XYZ @ _linearize(values))


def lab_patch(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float]:
    """The CIELAB color (D65 white) of a patch of an sRGB picture.

    ``image`` is a height x width array with 3 or 4 channels in RGB order (a
    fourth channel is ignored) or a single gray channel: ``uint8`` values from
    0 to 255, or floats from 0 to 1. ``box`` is ``(x, y, w, h)`` in pixels and
    is clipped to the picture. The patch's pixels are averaged in linear light
    and the mean is converted to Lab, so noise and grain do not bias the
    result. Raises :class:`cutscene.errors.InvalidInput` when the box holds no
    pixels.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise InvalidInput(
            f"lab_patch needs a height x width x 3 picture, not shape {tuple(arr.shape)}",
            fix="pass an RGB array such as numpy.asarray(image.convert('RGB'))",
        )
    height, width = arr.shape[0], arr.shape[1]
    x, y, w, h = (int(v) for v in box)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, width), min(y + h, height)
    if x1 <= x0 or y1 <= y0:
        raise InvalidInput(
            f"the patch {list(box)} holds no pixels of a {width}x{height} picture",
            fix=f"use a box inside the picture, such as [0, 0, {width}, {height}]",
        )
    patch = arr[y0:y1, x0:x1, :3]
    if np.issubdtype(patch.dtype, np.integer):
        scale = 255.0 if patch.dtype.itemsize == 1 else 65535.0
        values = patch.astype(np.float64) / scale
    else:
        values = np.clip(patch.astype(np.float64), 0.0, 1.0)
    linear = _linearize(values).reshape(-1, 3).mean(axis=0)
    return _xyz_to_lab(_SRGB_TO_XYZ @ linear)


def delta_e2000(lab_a: tuple[float, float, float], lab_b: tuple[float, float, float]) -> float:
    """The CIEDE2000 color difference between two CIELAB colors (kL = kC = kH = 1).

    Implemented as in Sharma, Wu and Dalal, "The CIEDE2000 Color-Difference
    Formula: Implementation Notes, Supplementary Test Data, and Mathematical
    Observations" (Color Research and Application, 2005), including its
    handling of hue angles when a chroma is zero.
    """
    l1, a1, b1 = (float(v) for v in lab_a)
    l2, a2, b2 = (float(v) for v in lab_b)
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_mean = (c1 + c2) / 2.0
    c7 = c_mean**7
    g = 0.5 * (1.0 - math.sqrt(c7 / (c7 + 25.0**7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    def hue(b: float, ap: float) -> float:
        if b == 0.0 and ap == 0.0:
            return 0.0
        angle = math.degrees(math.atan2(b, ap))
        return angle + 360.0 if angle < 0 else angle

    h1p, h2p = hue(b1, a1p), hue(b2, a2p)
    d_lp = l2 - l1
    d_cp = c2p - c1p
    if c1p * c2p == 0.0:
        d_hp = 0.0
    else:
        d_hp = h2p - h1p
        if d_hp > 180.0:
            d_hp -= 360.0
        elif d_hp < -180.0:
            d_hp += 360.0
    d_big_hp = 2.0 * math.sqrt(c1p * c2p) * math.sin(math.radians(d_hp / 2.0))

    lp_mean = (l1 + l2) / 2.0
    cp_mean = (c1p + c2p) / 2.0
    if c1p * c2p == 0.0:
        hp_mean = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_mean = (h1p + h2p) / 2.0
    elif h1p + h2p < 360.0:
        hp_mean = (h1p + h2p + 360.0) / 2.0
    else:
        hp_mean = (h1p + h2p - 360.0) / 2.0

    t = (
        1.0
        - 0.17 * math.cos(math.radians(hp_mean - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_mean))
        + 0.32 * math.cos(math.radians(3.0 * hp_mean + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_mean - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((hp_mean - 275.0) / 25.0) ** 2))
    cp7 = cp_mean**7
    r_c = 2.0 * math.sqrt(cp7 / (cp7 + 25.0**7))
    s_l = 1.0 + (0.015 * (lp_mean - 50.0) ** 2) / math.sqrt(20.0 + (lp_mean - 50.0) ** 2)
    s_c = 1.0 + 0.045 * cp_mean
    s_h = 1.0 + 0.015 * cp_mean * t
    r_t = -math.sin(math.radians(2.0 * d_theta)) * r_c
    term_l = d_lp / s_l
    term_c = d_cp / s_c
    term_h = d_big_hp / s_h
    return math.sqrt(term_l**2 + term_c**2 + term_h**2 + r_t * term_c * term_h)


def _grade_still(
    ff: Any,
    chain: Sequence[str],
    cwd: int | None,
    rgb: Image.Image,
    width: int,
    height: int,
) -> Any:
    """Run one RGB picture through ``chain`` (inside LUT folder ``cwd``, when given) and return the ffmpeg result."""
    vf = ",".join([*chain, "format=rgb24"])
    return ff.run_ffmpeg(
        [
            "-sws_flags",
            "accurate_rnd+full_chroma_int+bitexact",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-i",
            "-",
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdin=rgb.tobytes(),
        timeout_s=120.0,
        cwd=cwd,
    )
