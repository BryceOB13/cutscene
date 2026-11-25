"""Write the generated parts of the docs from the code, or check that they are current.

Usage, from the repository root:

    uv run python docs/internals/generate.py          # rewrite the generated blocks
    uv run python docs/internals/generate.py --check  # exit 1 if any block is stale

A generated block sits between two HTML comments in a docs page::

    <!-- BEGIN GENERATED: name -->
    ...
    <!-- END GENERATED: name -->

Everything outside the markers is written by hand and left alone. Each block
comes from one source in the code: the JSON Schema files under ``schema/``,
the validator's rule table, the renderer's feature list, the check registry and
check sets, the tool table, the profile table and the task folders. Token
counts use tiktoken's ``o200k_base`` encoding, so the ``dev`` extra must be
installed.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "src"))

MARK = re.compile(
    r"(<!-- BEGIN GENERATED: (?P<name>[a-z0-9-]+) -->\n)(?P<body>.*?)(<!-- END GENERATED: (?P=name) -->)",
    re.DOTALL,
)


# ------------------------------------------------------------------ JSON Schema helpers


def _cell(text: object) -> str:
    """Text made safe for one Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _type_of(prop: Mapping[str, Any], defs: Mapping[str, Any], link: bool = True) -> str:
    """A short type for one JSON Schema property; a reference links to its heading when ``link``."""
    if "$ref" in prop:
        name = prop["$ref"].rsplit("/", 1)[-1]
        return f"[{name}](#{name.lower()})" if link else name
    if "const" in prop:
        return f"`{json.dumps(prop['const'])}`"
    if "enum" in prop:
        return " or ".join(f"`{json.dumps(v)}`" for v in prop["enum"])
    for key in ("anyOf", "oneOf"):
        if key in prop:
            parts = [p for p in prop[key] if p.get("type") != "null"]
            text = " or ".join(dict.fromkeys(_type_of(p, defs, link) for p in parts))
            return text + (" or null" if len(parts) < len(prop[key]) else "")
    kind = prop.get("type")
    if kind == "array":
        if "prefixItems" in prop:
            inner = ", ".join(_type_of(p, defs, link) for p in prop["prefixItems"])
            return f"[{inner}]"
        items = prop.get("items")
        return f"array of {_type_of(items, defs, link)}" if items else "array"
    if kind == "object":
        extra = prop.get("additionalProperties")
        if isinstance(extra, dict):
            return f"object of {_type_of(extra, defs, link)}"
        return "object"
    return str(kind) if kind else "any"


def _default_of(prop: Mapping[str, Any], required: bool) -> str:
    if required:
        return "required"
    if "default" not in prop:
        return ""
    return f"`{json.dumps(prop['default'])}`"


def _fields_table(model: Mapping[str, Any], defs: Mapping[str, Any]) -> list[str]:
    required = set(model.get("required", ()))
    lines = [
        "| Field | Type | Unit | Default | Description |",
        "|---|---|---|---|---|",
    ]
    for name, prop in model.get("properties", {}).items():
        unit = prop.get("x-unit", "")
        lines.append(
            "| `{}` | {} | {} | {} | {} |".format(
                name,
                _cell(_type_of(prop, defs)),
                _cell(unit if unit != "none" else ""),
                _cell(_default_of(prop, name in required)),
                _cell(prop.get("description", "")),
            )
        )
    return lines


def _schema_reference(path: Path, top_heading: str) -> list[str]:
    """Field tables for a schema file: the top level, then every definition."""
    schema = json.loads(path.read_text(encoding="utf-8"))
    defs = schema.get("$defs", {})
    out = [f"### {top_heading}", "", schema.get("description", ""), ""]
    out += _fields_table(schema, defs)
    for name in sorted(defs):
        model = defs[name]
        out += ["", f"### {name}", ""]
        if model.get("description"):
            out += [model["description"], ""]
        if model.get("properties"):
            out += _fields_table(model, defs)
        elif "enum" in model:
            out.append("One of " + ", ".join(f"`{v}`" for v in model["enum"]) + ".")
    return out


# ------------------------------------------------------------------ blocks


def block_edl_fields() -> str:
    return "\n".join(_schema_reference(ROOT / "schema" / "edl-1.schema.json", "Top level"))


def block_edl_features() -> str:
    from cutscene.core.edl import FEATURES
    from cutscene.core.render import RENDERED_FEATURES

    lines = [
        f"{len(FEATURES)} features; the renderer implements {len(RENDERED_FEATURES)} of them.",
        "",
        "| Feature | Used when the edit has | Rendered |",
        "|---|---|---|",
    ]
    for name, what in FEATURES.items():
        lines.append(
            f"| `{name}` | {_cell(what)} | {'yes' if name in RENDERED_FEATURES else 'no'} |"
        )
    return "\n".join(lines)


def block_edl_rules() -> str:
    from cutscene.core.validate import RULES

    stages: dict[str, list[tuple[str, Any]]] = {}
    for rule, info in RULES.items():
        stages.setdefault(info.stage, []).append((rule, info))
    lines = [f"{len(RULES)} rule ids.", ""]
    for stage, rows in stages.items():
        lines += [
            f"**Stage `{stage}`** ({len(rows)})",
            "",
            "| Rule | Severity | What it reports |",
            "|---|---|---|",
        ]
        lines += [f"| `{r}` | {i.severity} | {_cell(i.description)} |" for r, i in rows]
        lines.append("")
    return "\n".join(lines).rstrip()


def block_look_filters() -> str:
    from cutscene.core.edl import LOOK_FILTERS

    return ", ".join(f"`{f}`" for f in LOOK_FILTERS) + f" ({len(LOOK_FILTERS)} filters)."


def _first_paragraph(fn: Callable[..., Any]) -> str:
    return (inspect.getdoc(fn) or "").split("\n\n")[0].replace("\n", " ")


def _check_sets() -> dict[str, dict[str, dict[str, Any]]]:
    folder = ROOT / "src" / "cutscene" / "core" / "checks" / "sets"
    sets: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        label = f"{data['name']}@{data['version']}"
        sets[label] = {c["name"]: c.get("params", {}) for c in data["checks"]}
    return sets


def block_checks() -> str:
    from cutscene.core.checks import CHECKS
    from cutscene.schemas.checks import CHECK_NAMES

    sets = _check_sets()
    labels = list(sets)
    lines = [
        f"{len(CHECK_NAMES)} named checks. Columns on the right say which check set runs each one.",
        "",
        "| Check | Layer | Per rendition | Needs | What it measures | " + " | ".join(labels) + " |",
        "|---|---|---|---|---|" + "---|" * len(labels),
    ]
    for name in CHECK_NAMES:
        info = CHECKS[name]
        needs = ", ".join(sorted(info.needs)) or "the files"
        marks = []
        for label in labels:
            if name not in sets[label]:
                marks.append("")
            else:
                params = sets[label][name]
                marks.append(
                    "yes"
                    + (
                        "; " + ", ".join(f"`{k} = {v}`" for k, v in params.items())
                        if params
                        else ""
                    )
                )
        lines.append(
            f"| `{name}` | {info.layer} | {'yes' if info.per_rendition else 'no'} | {needs} | "
            f"{_cell(_first_paragraph(info.fn))} | " + " | ".join(marks) + " |"
        )
    return "\n".join(lines)


def block_style_checks() -> str:
    from cutscene.core.checks import CHECKS

    names = [n for n, i in CHECKS.items() if i.layer == "style"]
    return (
        f"{len(names)} style targets can be checked: "
        + ", ".join(f"`{n.removeprefix('style_')}`" for n in names)
        + "."
    )


def block_photo_checks() -> str:
    from cutscene.photo.checks import PHOTO_CHECKS

    lines = ["| Check | Layer |", "|---|---|"]
    lines += [f"| `{n}` | {layer} |" for n, layer in PHOTO_CHECKS.items()]
    return "\n".join(lines)


def _tokens(value: Any) -> int:
    from cutscene.tokens import json_tokens

    return json_tokens(value)


def block_tools() -> str:
    from cutscene.mcp.server import listed_tools
    from cutscene.tools.registry import load_tools
    from cutscene.tools.table import ALL_TOOLS_BUDGET, CORE_TOOLS_BUDGET, TOOL_TABLE

    load_tools()
    entries = {e["name"]: e for e in listed_tools("all", result_mode="structured")}
    lines = [
        "| Tool | CLI command | Listed by default | Writes files | Tokens in tools/list | What it does |",
        "|---|---|---|---|---|---|",
    ]
    for row in TOOL_TABLE:
        lines.append(
            f"| `{row.name}` | `cutscene {row.cli}` | {'yes' if row.core else 'with `--tools all`'} | "
            f"{'yes' if row.writes else 'no'} | {_tokens(entries[row.name])} | {_cell(row.summary)} |"
        )
    sizes = {
        (t, m): _tokens({"tools": listed_tools(t, result_mode=m)})
        for t in ("core", "all")
        for m in ("text", "structured")
    }
    lines += [
        "",
        "Size of the whole `tools/list` response, counted with `o200k_base` on compact JSON:",
        "",
        "| Tools listed | `--result-mode text` (default) | `--result-mode structured` |",
        "|---|---|---|",
        f"| core ({sum(r.core for r in TOOL_TABLE)} tools, default) | {sizes['core', 'text']:,} | {sizes['core', 'structured']:,} |",
        f"| all ({len(TOOL_TABLE)} tools, `--tools all`) | {sizes['all', 'text']:,} | {sizes['all', 'structured']:,} |",
        "",
        f"`tests/test_tool_budget.py` fails the build when the core list passes {CORE_TOOLS_BUDGET:,} "
        f"tokens or the full list passes {ALL_TOOLS_BUDGET:,}. The per-tool column counts each "
        "entry with its output schema, as `--result-mode structured` serves it.",
    ]
    return "\n".join(lines)


def block_tool_inputs() -> str:
    from cutscene.tools.table import TOOL_TABLE

    out: list[str] = []
    for row in TOOL_TABLE:
        schema = row.input.model_json_schema()
        defs = schema.get("$defs", {})
        out += [f"#### `{row.name}`", "", _cell(row.summary), ""]
        out += [
            "| Input | Type | Default | Description |",
            "|---|---|---|---|",
        ]
        required = set(schema.get("required", ()))
        for name, prop in schema.get("properties", {}).items():
            out.append(
                f"| `{name}` | {_cell(_type_of(prop, defs, link=False))} | "
                f"{_cell(_default_of(prop, name in required))} | {_cell(prop.get('description', ''))} |"
            )
        out.append("")
    return "\n".join(out).rstrip()


def block_profiles() -> str:
    from cutscene.profiles import PROFILE_SETTINGS, ProfileSettings

    names = list(PROFILE_SETTINGS)
    short = {"token_min": "lean", "quality_max": "quality", "token_max": "max"}
    lines = [
        "| Setting | "
        + " | ".join(f"`{short.get(n, n)}` ({n})" for n in names)
        + " | What it controls |",
        "|---|" + "---|" * len(names) + "---|",
    ]
    for field, info in ProfileSettings.model_fields.items():
        if field == "profile":
            continue
        values = [getattr(PROFILE_SETTINGS[n], field) for n in names]
        cells = ["" if v is None else f"`{v}`" for v in values]
        lines.append(
            f"| `{field}` | " + " | ".join(cells) + f" | {_cell(info.description or '')} |"
        )
    return "\n".join(lines)


def block_guide_sizes() -> str:
    from cutscene.profiles import GUIDE_BUDGET, INSTRUCTIONS_BUDGET, guide, server_instructions
    from cutscene.tokens import count_tokens

    lines = [
        "| Profile | Agent guide (`cutscene guide`) | MCP server instructions |",
        "|---|---|---|",
    ]
    for name in ("lean", "quality", "max"):
        lines.append(
            f"| `{name}` | {count_tokens(guide(name))} tokens | {count_tokens(server_instructions(name))} tokens |"
        )
    lines += [
        "",
        f"Limits held by tests: {GUIDE_BUDGET} tokens for a guide, {INSTRUCTIONS_BUDGET} for the server instructions.",
    ]
    return "\n".join(lines)


def block_result_budgets() -> str:
    from cutscene.profiles import RESULT_BUDGETS, RESULT_CEILING_CHARS, RESULT_CEILING_TOKENS

    parts = {
        "per_issue": "per issue",
        "per_row": "per table row",
        "per_file": "per file",
        "per_check_listed": "per check listed",
    }
    lines = ["| Tool or command | Budget |", "|---|---|"]
    for name, b in RESULT_BUDGETS.items():
        terms = [f"{b.base} tokens"]
        terms += [f"{getattr(b, k)} {label}" for k, label in parts.items() if getattr(b, k)]
        if b.plus_budget_tokens:
            terms.append("the call's own `budget_tokens`")
        lines.append(f"| `{name}` | {' + '.join(terms)} |")
    lines += [
        "",
        f"No result passes {RESULT_CEILING_TOKENS:,} tokens or {RESULT_CEILING_CHARS:,} characters, "
        "whatever its input.",
    ]
    return "\n".join(lines)


def block_pack_fields() -> str:
    return "\n".join(_schema_reference(ROOT / "schema" / "pack-1.schema.json", "pack.toml"))


def block_post_fields() -> str:
    return "\n".join(_schema_reference(ROOT / "schema" / "post-1.schema.json", "Top level"))


def block_tasks() -> str:
    lines = [
        "| Task | Family | What it asks | Renditions | Default set |",
        "|---|---|---|---|---|",
    ]
    for task_toml in sorted((ROOT / "tasks").glob("*/task.toml")):
        data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        renditions = ", ".join(r["id"] for r in data.get("spec", {}).get("renditions", []))
        renditions = renditions or "slides (post/1)"
        lines.append(
            f"| `{data['id']}` | {data['family']} | {_cell(data['title'])} | {renditions} | {data['set']} |"
        )
    return "\n".join(lines)


BLOCKS: dict[str, Callable[[], str]] = {
    "edl-fields": block_edl_fields,
    "edl-features": block_edl_features,
    "edl-rules": block_edl_rules,
    "look-filters": block_look_filters,
    "checks": block_checks,
    "style-checks": block_style_checks,
    "photo-checks": block_photo_checks,
    "tools": block_tools,
    "tool-inputs": block_tool_inputs,
    "profiles": block_profiles,
    "guide-sizes": block_guide_sizes,
    "result-budgets": block_result_budgets,
    "pack-fields": block_pack_fields,
    "post-fields": block_post_fields,
    "tasks": block_tasks,
}


def render(text: str, cache: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in BLOCKS:
            raise SystemExit(f"unknown generated block {name!r}")
        if name not in cache:
            cache[name] = BLOCKS[name]().rstrip() + "\n"
        return match.group(1) + cache[name] + match.group(4)

    return MARK.sub(replace, text)


def pages() -> Iterable[Path]:
    return sorted(p for p in DOCS.rglob("*.md") if "assets" not in p.relative_to(DOCS).parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a block is stale")
    args = parser.parse_args(argv)
    cache: dict[str, str] = {}
    stale = []
    for page in pages():
        old = page.read_text(encoding="utf-8")
        new = render(old, cache)
        if new != old:
            stale.append(page.relative_to(ROOT))
            if not args.check:
                page.write_text(new, encoding="utf-8")
    verb = "stale" if args.check else "rewrote"
    for path in stale:
        print(f"{verb}: {path}")
    if not stale:
        print("generated blocks are current")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
