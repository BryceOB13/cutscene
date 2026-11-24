"""Configuration lookup, allowed roots, symlink-safe resolution and the cache."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cutscene import config as cfg
from cutscene.errors import InvalidInput, NotFound, PathRefused


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- lookup order


def test_defaults_when_no_file(tmp_path: Path) -> None:
    c = cfg.load_config(cwd=tmp_path, env={})
    assert c.source is None
    assert c.base_dir == tmp_path
    assert c.footage_roots == (tmp_path,)
    assert c.output_root == tmp_path / "out"
    assert c.cache_dir == tmp_path / "out" / ".cache"
    assert c.pack_dirs == (tmp_path / "local" / "packs", tmp_path / "packs")


def test_lookup_order_explicit_then_env_then_cwd(tmp_path: Path) -> None:
    explicit = _write(tmp_path / "a" / "explicit.toml", '[roots]\noutput = "from_explicit"\n')
    from_env = _write(tmp_path / "b" / "env.toml", '[roots]\noutput = "from_env"\n')
    _write(tmp_path / "cutscene.toml", '[roots]\noutput = "from_cwd"\n')
    env = {cfg.ENV_CONFIG: str(from_env)}

    assert cfg.load_config(explicit, cwd=tmp_path, env=env).output_root == (
        tmp_path / "a" / "from_explicit"
    )
    assert cfg.load_config(cwd=tmp_path, env=env).output_root == tmp_path / "b" / "from_env"
    assert cfg.load_config(cwd=tmp_path, env={}).output_root == tmp_path / "from_cwd"
    assert cfg.load_config(cwd=tmp_path / "a", env={}).source is None


def test_relative_paths_resolve_against_the_file(tmp_path: Path) -> None:
    file = _write(
        tmp_path / "proj" / "cutscene.toml",
        '[roots]\nfootage = ["footage", "../shared"]\noutput = "renders"\npacks = ["mypacks"]\n'
        '[cache]\ndir = "tmp/cache"\n[asr]\nengine = "faster-whisper"\nmodel = "small"\n',
    )
    c = cfg.load_config(file, env={})
    assert c.source == file
    assert c.footage_roots == (tmp_path / "proj" / "footage", tmp_path / "proj" / ".." / "shared")
    assert c.output_root == tmp_path / "proj" / "renders"
    assert c.cache_dir == tmp_path / "proj" / "tmp" / "cache"
    assert c.pack_dirs == (tmp_path / "proj" / "mypacks",)
    assert (c.asr_engine, c.asr_model) == ("faster-whisper", "small")


def test_cache_env_override(tmp_path: Path) -> None:
    c = cfg.load_config(cwd=tmp_path, env={cfg.ENV_CACHE_DIR: str(tmp_path / "elsewhere")})
    assert c.cache_dir == tmp_path / "elsewhere"


def test_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        cfg.load_config(tmp_path / "nope.toml", env={})
    with pytest.raises(NotFound):
        cfg.load_config(cwd=tmp_path, env={cfg.ENV_CONFIG: str(tmp_path / "nope.toml")})
    bad = _write(tmp_path / "bad.toml", "[roots\n")
    with pytest.raises(InvalidInput):
        cfg.load_config(bad, env={})
    unknown = _write(tmp_path / "unknown.toml", '[roots]\nfootages = ["x"]\n')
    with pytest.raises(InvalidInput) as err:
        cfg.load_config(unknown, env={})
    assert "roots.footages" in err.value.message
    assert err.value.details["problems"]


# ---------------------------------------------------------------- roots


@pytest.fixture
def rooted(tmp_path: Path) -> cfg.Config:
    (tmp_path / "footage").mkdir()
    (tmp_path / "footage" / "a.mov").write_bytes(b"x")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "canary.txt").write_text("CANARY", encoding="utf-8")
    return cfg.explicit_config([tmp_path / "footage"], tmp_path / "out", base_dir=tmp_path, env={})


def test_read_inside_root(rooted: cfg.Config, tmp_path: Path) -> None:
    assert rooted.resolve_read("footage/a.mov", kind="file") == (
        (tmp_path / "footage" / "a.mov").resolve()
    )
    assert rooted.can_read(tmp_path / "footage" / "a.mov")
    with pytest.raises(NotFound):
        rooted.resolve_read("footage/missing.mov")
    with pytest.raises(NotFound):
        rooted.resolve_read("footage", kind="file")
    assert rooted.resolve_read("footage/missing.mov", must_exist=False).name == "missing.mov"


def test_read_outside_root_is_refused(rooted: cfg.Config, tmp_path: Path) -> None:
    with pytest.raises(PathRefused) as err:
        rooted.resolve_read(tmp_path / "secret" / "canary.txt")
    assert err.value.status == "refused"
    assert err.value.code == "path_outside_roots"
    assert not rooted.can_read(tmp_path / "secret" / "canary.txt")


def test_dotdot_is_resolved_before_the_root_test(rooted: cfg.Config) -> None:
    with pytest.raises(PathRefused):
        rooted.resolve_read("footage/../secret/canary.txt")
    with pytest.raises(PathRefused):
        rooted.resolve_write("out/../secret/x.mp4")


def test_symlink_out_of_a_root_is_refused(rooted: cfg.Config, tmp_path: Path) -> None:
    link = tmp_path / "footage" / "link.txt"
    link.symlink_to(tmp_path / "secret" / "canary.txt")
    with pytest.raises(PathRefused):
        rooted.resolve_read(link)
    folder_link = tmp_path / "footage" / "dir"
    folder_link.symlink_to(tmp_path / "secret", target_is_directory=True)
    with pytest.raises(PathRefused):
        rooted.resolve_read("footage/dir/canary.txt")
    (tmp_path / "out").mkdir()
    out_link = tmp_path / "out" / "escape"
    out_link.symlink_to(tmp_path / "secret", target_is_directory=True)
    with pytest.raises(PathRefused):
        rooted.resolve_write("out/escape/render.mp4")


def test_symlink_that_stays_inside_is_allowed(rooted: cfg.Config, tmp_path: Path) -> None:
    link = tmp_path / "footage" / "alias.mov"
    link.symlink_to(tmp_path / "footage" / "a.mov")
    assert rooted.resolve_read(link) == (tmp_path / "footage" / "a.mov").resolve()


def test_writes_only_under_output_and_cache(rooted: cfg.Config, tmp_path: Path) -> None:
    assert rooted.resolve_write("out/render/a.mp4") == (
        (tmp_path / "out" / "render" / "a.mp4").resolve()
    )
    assert rooted.resolve_write(rooted.cache_dir / "probe" / "x.json")
    with pytest.raises(PathRefused):
        rooted.resolve_write("footage/a.mov")
    with pytest.raises(PathRefused):
        rooted.resolve_write(tmp_path / "elsewhere.mp4")
    assert not rooted.can_write("footage/new.mov")
    assert rooted.can_write("out/x")


def test_nul_and_empty_paths(rooted: cfg.Config) -> None:
    with pytest.raises(PathRefused):
        rooted.resolve_read("footage/a\x00.mov")
    with pytest.raises(InvalidInput):
        rooted.resolve_read("  ")


def test_no_roots_refuses_everything_and_names_the_flag(tmp_path: Path) -> None:
    c = cfg.explicit_config(base_dir=tmp_path, env={})
    assert c.footage_roots == ()
    assert c.output_root is None
    (tmp_path / "a.mov").write_bytes(b"x")
    with pytest.raises(PathRefused) as read_err:
        c.resolve_read(tmp_path / "a.mov")
    assert read_err.value.code == "no_roots"
    assert "--root" in (read_err.value.fix or "")
    with pytest.raises(PathRefused) as write_err:
        c.resolve_write(tmp_path / "out" / "a.mp4")
    assert write_err.value.code == "no_output_root"
    assert "--out" in (write_err.value.fix or "")


def test_explicit_config_reads_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / "cutscene.toml", '[roots]\noutput = "from_file"\n')
    monkeypatch.chdir(tmp_path)
    c = cfg.explicit_config(["footage"], "out", env={})
    assert c.source is None
    assert c.output_root == tmp_path.resolve() / "out" or c.output_root == Path.cwd() / "out"
    assert c.cache_dir == c.output_root / ".cache"


def test_explicit_config_expands_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    c = cfg.explicit_config(["~/Footage"], "~/renders", base_dir=tmp_path, env={})
    assert c.footage_roots == (tmp_path / "Footage",)
    assert c.output_root == tmp_path / "renders"


def test_user_cache_when_there_is_no_output_root(tmp_path: Path) -> None:
    c = cfg.explicit_config(base_dir=tmp_path, env={"XDG_CACHE_HOME": str(tmp_path / "xdg")})
    assert c.cache_dir == tmp_path / "xdg" / "cutscene"


def test_with_roots_moves_the_default_cache(tmp_path: Path) -> None:
    base = cfg.default_config(tmp_path, env={})
    moved = base.with_roots([tmp_path / "f1", "f2"], tmp_path / "renders")
    assert moved.footage_roots == (tmp_path / "f1", tmp_path / "f2")
    assert moved.output_root == tmp_path / "renders"
    assert moved.cache_dir == tmp_path / "renders" / ".cache"
    pinned = cfg.default_config(tmp_path, env={cfg.ENV_CACHE_DIR: str(tmp_path / "c")})
    assert pinned.with_roots([], tmp_path / "renders").cache_dir == tmp_path / "c"


def test_own_data_folders_are_not_read_roots(tmp_path: Path) -> None:
    c = cfg.explicit_config([tmp_path], tmp_path / "out", base_dir=tmp_path, env={})
    tasks = cfg.data_dir("tasks")
    assert tasks not in c.read_roots()
    with pytest.raises(PathRefused):
        c.resolve_read(tasks / "CANARY.md", must_exist=False)


# ---------------------------------------------------------------- display, cache, data


def test_display_path(rooted: cfg.Config, tmp_path: Path) -> None:
    assert rooted.display_path(tmp_path / "footage" / "a.mov") == "footage/a.mov"
    assert rooted.display_path("footage/a.mov") == "footage/a.mov"
    assert rooted.display_path(tmp_path) == "."
    outside = Path(os.sep) / "somewhere" / "else.mov"
    assert rooted.display_path(outside) == outside.as_posix()


def test_cache_key_and_path(rooted: cfg.Config) -> None:
    key = cfg.cache_key("sha", 1, {"a": 2})
    assert key == cfg.cache_key("sha", 1, {"a": 2})
    assert key != cfg.cache_key("sha", 2, {"a": 2})
    assert len(key) == cfg.CACHE_KEY_LENGTH == 16
    assert all(ch in "0123456789abcdef" for ch in key)
    path = rooted.cache_path("probe", key, ".json")
    assert path == rooted.cache_dir / "probe" / f"{key}.json"
    assert path.parent.is_dir()
    with pytest.raises(ValueError):
        rooted.cache_path("../escape", key)
    with pytest.raises(ValueError):
        rooted.cache_path("probe", "../x")


def test_data_dir_points_into_the_checkout() -> None:
    schema = cfg.data_dir("schema")
    assert schema.is_dir()
    assert (schema / "edl-1.schema.json").is_file()
    with pytest.raises(ValueError):
        cfg.data_dir("secrets")


def test_pack_search_dirs_end_with_the_builtin_packs(rooted: cfg.Config) -> None:
    dirs = rooted.pack_search_dirs()
    assert dirs[-1] == cfg.data_dir("packs")


def test_describe_is_json_ready(rooted: cfg.Config) -> None:
    import json

    text = json.dumps(rooted.describe())
    assert "footage" in text
