"""The path policy end to end: every path form that could leave a root, for reads, writes and deletes.

Each test builds ``footage/`` (read root), ``out/`` (write root) and
``outside/`` (neither) under ``tmp_path`` and checks that nothing outside is
read, written, moved or deleted, whatever the path looks like: absolute,
relative, ``..``, symbolic links to files and folders at any depth, hard links,
case and Unicode variants, a link swapped in between the check and the use,
and a folder moved away while a file is written.
"""

from __future__ import annotations

import json
import os
import shutil
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pytest

from cutscene import config as cfg
from cutscene import safefs
from cutscene.errors import NotFound, PathRefused, Refused
from cutscene.tokens import json_tokens
from cutscene.tools.registry import envelope_for_exception

CANARY = "OUTSIDE_CANARY_4417"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "footage" / "deep" / "er").mkdir(parents=True)
    (tmp_path / "footage" / "a.mov").write_bytes(b"inside")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text(CANARY, encoding="utf-8")
    (tmp_path / "outside" / "victim.json").write_text(CANARY, encoding="utf-8")
    return tmp_path


@pytest.fixture
def conf(tree: Path) -> cfg.Config:
    return cfg.explicit_config([tree / "footage"], tree / "out", base_dir=tree, env={})


def _outside_untouched(tree: Path, *, expect: set[str] | None = None) -> None:
    outside = tree / "outside"
    names = {p.name for p in outside.iterdir()}
    assert names == (expect or {"secret.txt", "victim.json"}), names
    for name in ("secret.txt", "victim.json"):
        if (outside / name).exists():
            assert (outside / name).read_text(encoding="utf-8") == CANARY


def _case_insensitive(folder: Path) -> bool:
    probe = folder / "CaseProbe"
    probe.mkdir()
    try:
        return (folder / "caseprobe").exists()
    finally:
        probe.rmdir()


# ---------------------------------------------------------------- reads


@pytest.mark.parametrize(
    "path",
    [
        "outside/secret.txt",
        "footage/../outside/secret.txt",
        "footage/deep/../../outside/secret.txt",
        "./footage/./deep/er/../../../outside/secret.txt",
    ],
)
def test_relative_and_dotdot_reads_are_refused(conf: cfg.Config, tree: Path, path: str) -> None:
    with pytest.raises(PathRefused):
        conf.resolve_read(path)
    with pytest.raises(PathRefused):
        conf.read_bytes(path)
    assert not conf.can_read(path)


def test_absolute_read_outside_is_refused(conf: cfg.Config, tree: Path) -> None:
    with pytest.raises(PathRefused):
        conf.read_text(tree / "outside" / "secret.txt")


def test_file_and_folder_links_at_any_depth_are_refused(conf: cfg.Config, tree: Path) -> None:
    (tree / "footage" / "link.txt").symlink_to(tree / "outside" / "secret.txt")
    (tree / "footage" / "deep" / "er" / "dir").symlink_to(tree / "outside")
    # A chain of links that stays inside until its last hop.
    (tree / "footage" / "hop2").symlink_to(tree / "outside" / "secret.txt")
    (tree / "footage" / "deep" / "hop1").symlink_to(tree / "footage" / "hop2")
    for path in ("footage/link.txt", "footage/deep/er/dir/secret.txt", "footage/deep/hop1"):
        with pytest.raises(PathRefused):
            conf.resolve_read(path)
        with pytest.raises(PathRefused):
            conf.open_read(path)
        assert not conf.can_read(path)


def test_a_link_loop_is_refused(conf: cfg.Config, tree: Path) -> None:
    (tree / "footage" / "loop_a").symlink_to(tree / "footage" / "loop_b")
    (tree / "footage" / "loop_b").symlink_to(tree / "footage" / "loop_a")
    with pytest.raises(PathRefused):
        conf.resolve_read("footage/loop_a")


def test_a_link_that_stays_inside_reads(conf: cfg.Config, tree: Path) -> None:
    (tree / "footage" / "alias.mov").symlink_to(tree / "footage" / "a.mov")
    assert conf.read_bytes("footage/alias.mov") == b"inside"


def test_a_hard_link_to_a_file_outside_the_roots_is_not_read(conf: cfg.Config, tree: Path) -> None:
    """Review finding: a hard link inside a root carried an outside file's bytes into a result.

    A file with more than one link is refused for reading, by the path check
    and by the open itself, whichever name it is reached by.
    """
    os.link(tree / "outside" / "secret.txt", tree / "footage" / "twin.txt")
    assert conf.can_read(tree / "footage" / "twin.txt")
    for read in (
        lambda: conf.read_bytes("footage/twin.txt"),
        lambda: conf.resolve_read("footage/twin.txt"),
        lambda: conf.open_arg("footage/twin.txt"),
        lambda: safefs.open_read(tree / "footage" / "twin.txt"),
    ):
        with pytest.raises(PathRefused) as caught:
            read()
        assert caught.value.code == "link_in_the_way"


def test_a_link_swapped_in_after_the_check_is_not_followed(conf: cfg.Config, tree: Path) -> None:
    (tree / "footage" / "deep" / "er" / "clip.txt").write_text("fine", encoding="utf-8")
    real = conf.resolve_read("footage/deep/er/clip.txt")
    # Between the check and the use, the folder becomes a link to outside.
    (tree / "footage" / "deep" / "er").rename(tree / "footage" / "deep" / "moved")
    (tree / "outside" / "clip.txt").write_text(CANARY, encoding="utf-8")
    (tree / "footage" / "deep" / "er").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        safefs.open_read(real)
    with pytest.raises(PathRefused):
        conf.recheck(real)


def test_reading_a_fifo_or_folder_is_refused_without_blocking(conf: cfg.Config, tree: Path) -> None:
    os.mkfifo(tree / "footage" / "pipe")
    with pytest.raises(NotFound):
        conf.read_bytes("footage/pipe")
    with pytest.raises(NotFound):
        conf.read_bytes("footage/deep")


def test_builtin_packs_are_readable_only_when_asked(conf: cfg.Config) -> None:
    builtin = cfg.data_dir("packs")
    candidates = sorted(builtin.glob("*/pack.toml"))
    if not candidates:
        pytest.skip("no built-in pack in this checkout")
    with pytest.raises(PathRefused):
        conf.resolve_read(candidates[0])
    assert conf.read_text(candidates[0], builtin_packs=True)
    with pytest.raises(PathRefused):
        conf.resolve_read(cfg.data_dir("tasks"), must_exist=False, builtin_packs=True)


def test_case_variants_resolve_to_the_stored_spelling(conf: cfg.Config, tree: Path) -> None:
    if not _case_insensitive(tree):
        pytest.skip("this volume is case-sensitive; case variants name different files")
    real = conf.resolve_read("FOOTAGE/A.MOV", kind="file")
    assert real == (tree / "footage" / "a.mov")
    assert conf.read_bytes("Footage/Deep/../A.mov") == b"inside"
    with pytest.raises(PathRefused):
        conf.resolve_read("FOOTAGE/../OUTSIDE/SECRET.TXT")
    # A write to an output root that does not exist yet, spelled in another case.
    written = conf.write_bytes("OUT/new.bin", b"x")
    assert written.parent == tree / "out"
    assert (tree / "out" / "new.bin").read_bytes() == b"x"
    with pytest.raises(PathRefused):
        conf.write_bytes("OUTSIDE/new.bin", b"x")
    _outside_untouched(tree)


def test_unicode_forms_name_the_same_folder(tree: Path) -> None:
    composed = unicodedata.normalize("NFC", "café")
    decomposed = unicodedata.normalize("NFD", composed)
    (tree / composed).mkdir()
    if not (tree / decomposed).exists():
        pytest.skip("this file system keeps the two Unicode forms apart")
    conf = cfg.explicit_config([tree / composed], tree / "out", base_dir=tree, env={})
    (tree / composed / "f.txt").write_text("ok", encoding="utf-8")
    assert conf.read_text(tree / decomposed / "f.txt") == "ok"


# ---------------------------------------------------------------- writes


@pytest.mark.parametrize(
    "path",
    ["outside/new.bin", "out/../outside/new.bin", "footage/new.bin", "out/a/../../outside/n.bin"],
)
def test_writes_outside_the_write_roots_are_refused(
    conf: cfg.Config, tree: Path, path: str
) -> None:
    with pytest.raises(PathRefused):
        conf.write_bytes(path, b"x")
    with pytest.raises(PathRefused):
        conf.make_dirs(path)
    assert not (tree / "footage" / "new.bin").exists()
    _outside_untouched(tree)


def test_a_link_at_the_target_name_is_refused(conf: cfg.Config, tree: Path) -> None:
    (tree / "out").mkdir()
    (tree / "out" / "plan.json").symlink_to(tree / "outside" / "victim.json")
    (tree / "out" / "inner.json").write_text("{}", encoding="utf-8")
    (tree / "out" / "alias.json").symlink_to(tree / "out" / "inner.json")
    for name in ("out/plan.json", "out/alias.json"):
        with pytest.raises(PathRefused):
            conf.write_text(name, "{}")
        with pytest.raises(PathRefused), conf.open_write(name) as handle:
            handle.write(b"{}")
    assert (tree / "out" / "inner.json").read_text(encoding="utf-8") == "{}"
    _outside_untouched(tree)


def test_a_folder_link_at_any_depth_is_refused(conf: cfg.Config, tree: Path) -> None:
    (tree / "out" / "r1" / "deep").mkdir(parents=True)
    (tree / "out" / "r1" / "deep" / "stems").symlink_to(tree / "outside")
    (tree / "out" / "draft").symlink_to(tree / "outside")
    for path in ("out/r1/deep/stems/voice.wav", "out/draft/edit.mp4", "out/draft/x/y.json"):
        with pytest.raises(PathRefused):
            conf.write_bytes(path, b"data")
        with pytest.raises(PathRefused):
            conf.make_dirs(Path(path).parent)
    _outside_untouched(tree)


def test_a_hard_link_at_the_target_is_refused_and_the_other_file_kept(
    conf: cfg.Config, tree: Path
) -> None:
    (tree / "out").mkdir()
    os.link(tree / "outside" / "victim.json", tree / "out" / "edl.json")
    with pytest.raises(PathRefused) as err:
        conf.write_text("out/edl.json", "{}", overwrite=True)
    assert err.value.code == "link_in_the_way"
    _outside_untouched(tree)


def test_a_write_replaces_the_entry_and_never_writes_into_it(conf: cfg.Config, tree: Path) -> None:
    target = conf.write_text("out/r/receipt.json", "first")
    before = target.stat().st_ino
    conf.write_text("out/r/receipt.json", "second")
    assert target.read_text(encoding="utf-8") == "second"
    assert target.stat().st_ino != before
    assert sorted(p.name for p in target.parent.iterdir()) == ["receipt.json"]


def test_overwrite_false_refuses_an_existing_file(conf: cfg.Config, tree: Path) -> None:
    conf.write_text("out/final.mp4", "one")
    with pytest.raises(Refused) as err:
        conf.write_text("out/final.mp4", "two", overwrite=False)
    assert err.value.code == "exists"
    assert (tree / "out" / "final.mp4").read_text(encoding="utf-8") == "one"


def test_a_planted_temp_name_cannot_capture_the_write(
    conf: cfg.Config, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tree / "out").mkdir()
    names = iter(["aaaaaaaaaaaa", "bbbbbbbbbbbb"])
    monkeypatch.setattr(safefs.secrets, "token_hex", lambda n: next(names))
    for guess in (".receipt.json.aaaaaaaaaaaa.part", "receipt.json.tmp", "receipt.json.part"):
        (tree / "out" / guess).symlink_to(tree / "outside" / "victim.json")
    conf.write_text("out/receipt.json", "real")
    assert (tree / "out" / "receipt.json").read_text(encoding="utf-8") == "real"
    _outside_untouched(tree)


def test_a_folder_moved_out_during_the_write_is_detected(conf: cfg.Config, tree: Path) -> None:
    (tree / "out" / "r").mkdir(parents=True)
    with pytest.raises(PathRefused), conf.open_write("out/r/plan.json") as handle:
        handle.write(b"{}")
        (tree / "out" / "r").rename(tree / "outside" / "r")
    assert not (tree / "outside" / "r" / "plan.json").exists()
    assert list((tree / "outside" / "r").iterdir()) == []


def test_a_link_swapped_into_the_path_after_the_check_is_refused(
    conf: cfg.Config, tree: Path
) -> None:
    real = conf.resolve_write("out/r6/edit.mp4")
    (tree / "out").mkdir()
    (tree / "out" / "r6").symlink_to(tree / "outside")
    with pytest.raises(PathRefused), safefs.open_write(real) as handle:
        handle.write(b"x")
    with pytest.raises(PathRefused):
        conf.recheck(real, write=True)
    _outside_untouched(tree)


def test_staged_output_for_a_program_that_writes_by_name(conf: cfg.Config, tree: Path) -> None:
    with conf.staged_output("out/r/edit_master.mp4") as temp:
        assert temp.parent == tree / "out" / "r"
        assert temp.suffix == ".mp4" and temp.name.startswith(".edit_master.mp4.")
        temp.write_bytes(b"video")
    assert (tree / "out" / "r" / "edit_master.mp4").read_bytes() == b"video"
    assert sorted(p.name for p in (tree / "out" / "r").iterdir()) == ["edit_master.mp4"]
    # The temporary file replaced by a link while the program ran: refused, link left alone.
    with pytest.raises(PathRefused), conf.staged_output("out/r/second.mp4") as temp:
        temp.unlink()
        temp.symlink_to(tree / "outside" / "victim.json")
    assert not (tree / "out" / "r" / "second.mp4").exists()
    _outside_untouched(tree)
    # An error inside the block leaves nothing behind.
    with pytest.raises(RuntimeError), conf.staged_output("out/r/third.mp4") as temp:
        temp.write_bytes(b"partial")
        raise RuntimeError("ffmpeg failed")
    names = sorted(p.name for p in (tree / "out" / "r").iterdir())
    assert "third.mp4" not in names and not any(n.startswith(".third") for n in names)


# ---------------------------------------------------------------- roots and the cache


def test_a_cache_root_planted_as_a_link_before_first_use_is_refused(
    conf: cfg.Config, tree: Path
) -> None:
    (tree / "out").mkdir()
    (tree / "out" / ".cache").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        conf.cache_path("probe", cfg.cache_key("x"), ".json")
    with pytest.raises(PathRefused):
        conf.resolve_write("out/.cache/r1/edit.mp4")
    with pytest.raises(PathRefused):
        conf.resolve_read("out/.cache/secret.txt")
    _outside_untouched(tree)


def test_a_cache_namespace_link_is_refused(conf: cfg.Config, tree: Path) -> None:
    (conf.cache_dir).mkdir(parents=True)
    (conf.cache_dir / "probe").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        conf.cache_path("probe", cfg.cache_key("y"), ".entry.json")
    assert conf.cache_path("sheets", cfg.cache_key("y"), ".png").parent.is_dir()
    _outside_untouched(tree)


def test_an_output_root_replaced_by_a_link_after_the_build_is_refused(
    conf: cfg.Config, tree: Path
) -> None:
    (tree / "out").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        conf.write_text("out/x.json", "{}")
    with pytest.raises(PathRefused):
        conf.cache_path("probe", cfg.cache_key("z"))
    _outside_untouched(tree)


def test_a_copy_with_new_roots_pins_them(conf: cfg.Config, tree: Path) -> None:
    moved = conf.with_roots([tree / "footage"], tree / "renders")
    (tree / "renders").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        moved.write_text("renders/a.json", "{}")
    _outside_untouched(tree)


def test_cache_paths_reject_odd_suffixes(conf: cfg.Config) -> None:
    key = cfg.cache_key("s")
    with pytest.raises(ValueError):
        conf.cache_path("probe", key, "/../../x")
    assert conf.cache_path("probe", key, ".entry.json").name == f"{key}.entry.json"


# ---------------------------------------------------------------- deletion


def test_remove_deletes_only_what_this_run_created(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    mine = conf.write_text("out/r/mine.json", "{}", log=log)
    (tree / "out" / "r" / "theirs.mp4").write_bytes(b"user file")
    with pytest.raises(Refused) as err:
        conf.remove("out/r/theirs.mp4", log)
    assert err.value.code == "not_created_here"
    assert (tree / "out" / "r" / "theirs.mp4").exists()
    assert conf.remove(mine, log) is True
    assert not mine.exists()
    assert conf.remove(mine, log) is False


def test_remove_refuses_a_file_replaced_since_it_was_written(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    path = conf.write_text("out/r/plan.json", "{}", log=log)
    path.unlink()
    path.write_text("someone else's", encoding="utf-8")
    with pytest.raises(Refused):
        conf.remove(path, log)
    assert path.read_text(encoding="utf-8") == "someone else's"


def test_remove_refuses_a_file_rewritten_in_place(conf: cfg.Config, tree: Path) -> None:
    # The same inode with other bytes: what Linux gives a person's file written
    # where the run's file was just deleted, and what an in-place rewrite gives.
    log = cfg.WriteLog()
    path = conf.write_text("out/r/plan.json", "{}", log=log)
    before = path.stat().st_ino
    with open(path, "r+", encoding="utf-8") as handle:
        handle.write("someone else's")
    assert path.stat().st_ino == before
    with pytest.raises(Refused):
        conf.remove(path, log)
    assert path.read_text(encoding="utf-8") == "someone else's"


def test_remove_of_a_link_removes_the_link_only(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    conf.make_dirs("out/r", log=log)
    (tree / "out" / "r" / "link").symlink_to(tree / "outside" / "victim.json")
    with pytest.raises(Refused):
        conf.remove("out/r/link", log)
    _outside_untouched(tree)


def test_remove_tree_takes_only_a_work_folder_this_run_made(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    work = conf.work_dir("render", log)
    assert work.parent == conf.cache_path("render", "k").parent
    (work / "seg_000.mkv").write_bytes(b"ffv1")
    (work / "nested").mkdir()
    (work / "nested" / "escape").symlink_to(tree / "outside")
    (work / "file_link").symlink_to(tree / "outside" / "secret.txt")
    assert conf.remove_tree(work, log) is True
    assert not work.exists()
    _outside_untouched(tree)
    other = tree / "out" / ".cache" / "render" / "not-mine"
    other.mkdir()
    with pytest.raises(Refused):
        conf.remove_tree(other, log)
    assert other.is_dir()


def test_clear_written_removes_the_last_runs_files_and_nothing_else(
    conf: cfg.Config, tree: Path
) -> None:
    log = cfg.WriteLog()
    draft = tree / "out" / "draft"
    for name in ("edit_master.mp4", "receipt.json", "plan.json", "stems/voice.wav"):
        conf.write_bytes(f"out/draft/{name}", b"run one", log=log)
    conf.write_manifest("out/draft", log)
    manifest = json.loads((draft / safefs.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert sorted(f["path"] for f in manifest["files"]) == [
        "edit_master.mp4",
        "plan.json",
        "receipt.json",
        "stems/voice.wav",
    ]
    (draft / "my_own_cut.mp4").write_bytes(b"a person's file")
    (draft / "plan.json").write_bytes(b"edited by hand")
    (draft / "receipt.json").unlink()
    (draft / "receipt.json").symlink_to(tree / "outside" / "victim.json")
    result = conf.clear_written("out/draft")
    assert result.removed == ["edit_master.mp4", "stems/voice.wav"]
    assert result.kept == ["plan.json", "receipt.json"]
    assert sorted(p.name for p in draft.iterdir()) == [
        "my_own_cut.mp4",
        "plan.json",
        "receipt.json",
    ]
    _outside_untouched(tree)


def test_clear_written_ignores_entries_that_climb_out(conf: cfg.Config, tree: Path) -> None:
    (tree / "out" / "draft").mkdir(parents=True)
    stat = (tree / "outside" / "victim.json").stat()
    entries = [
        {
            "path": "../../outside/victim.json",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ino": stat.st_ino,
        },
        {
            "path": str(tree / "outside" / "victim.json"),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ino": stat.st_ino,
        },
    ]
    (tree / "out" / "draft" / safefs.MANIFEST_NAME).write_text(
        json.dumps({"schema": safefs.MANIFEST_SCHEMA, "files": entries}), encoding="utf-8"
    )
    assert conf.clear_written("out/draft").removed == []
    _outside_untouched(tree)


def test_a_draft_folder_that_is_a_link_is_refused(conf: cfg.Config, tree: Path) -> None:
    (tree / "out").mkdir()
    (tree / "out" / "draft").symlink_to(tree / "outside")
    (tree / "outside" / "unrelated.mp4").write_bytes(b"preserve me")
    with pytest.raises(PathRefused):
        conf.clear_written("out/draft")
    assert (tree / "outside" / "unrelated.mp4").read_bytes() == b"preserve me"


def test_a_manifest_that_is_a_link_is_not_read(conf: cfg.Config, tree: Path) -> None:
    (tree / "out" / "draft").mkdir(parents=True)
    (tree / "out" / "draft" / safefs.MANIFEST_NAME).symlink_to(tree / "outside" / "victim.json")
    with pytest.raises(PathRefused):
        conf.clear_written("out/draft")
    _outside_untouched(tree)


# ---------------------------------------------------------------- envelopes


def test_refusals_of_long_paths_fit_the_error_budget(conf: cfg.Config, tree: Path) -> None:
    long_path = "/" + "x" * 4000 + "/secret.mov"
    for call in (
        lambda: conf.resolve_read(long_path),
        lambda: conf.resolve_write(long_path),
        lambda: conf.write_text(long_path, "x"),
        lambda: conf.resolve_read("footage/" + "y" * 4000),
    ):
        with pytest.raises((PathRefused, NotFound)) as err:
            call()
        envelope = envelope_for_exception(err.value)
        assert json_tokens(envelope.to_compact_dict()) <= 500


def test_a_refusal_lists_at_most_twenty_roots(tree: Path) -> None:
    roots = []
    for i in range(40):
        (tree / f"f{i:02d}").mkdir()
        roots.append(tree / f"f{i:02d}")
    conf = cfg.explicit_config(roots, tree / "out", base_dir=tree, env={})
    with pytest.raises(PathRefused) as err:
        conf.resolve_read(tree / "outside" / "secret.txt")
    assert len(err.value.details["roots"]) == cfg.ROOTS_LISTED
    assert err.value.details["roots_left_out"] == 42 - cfg.ROOTS_LISTED
    envelope = envelope_for_exception(err.value)
    assert json_tokens(envelope.to_compact_dict()) <= 500


# ---------------------------------------------------------------- the command line


@pytest.fixture
def in_tree(tree: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    (tree / cfg.CONFIG_FILENAME).write_text(
        '[roots]\nfootage = ["footage"]\noutput = "out"\npacks = []\n', encoding="utf-8"
    )
    monkeypatch.chdir(tree)
    monkeypatch.delenv(cfg.ENV_CONFIG, raising=False)
    monkeypatch.delenv(cfg.ENV_CACHE_DIR, raising=False)
    yield tree


def test_cli_json_at_file_outside_the_roots_is_refused(
    in_tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene import cli

    secret = in_tree / "outside" / "payload.json"
    secret.write_text(json.dumps({"paths": [CANARY]}), encoding="utf-8")
    for argv in (["probe", "--json", f"@{secret}"], ["probe", "--json", "@outside/payload.json"]):
        assert cli.main(argv) == 3
        captured = capsys.readouterr()
        assert CANARY not in captured.out + captured.err
        assert json.loads(captured.out)["error"]["code"] == "path_outside_roots"
        assert "outside the allowed roots" in captured.err
    (in_tree / "footage" / "payload.json").write_text(
        json.dumps({"paths": ["footage/a.mov"]}), encoding="utf-8"
    )
    cli.main(["probe", "--json", "@footage/payload.json"])
    captured = capsys.readouterr()
    assert "outside the allowed roots" not in captured.err


def test_cli_schema_write_goes_through_the_write_roots(
    in_tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene import cli

    assert cli.main(["schema", "--write", str(in_tree / "outside" / "s")]) == 3
    assert not (in_tree / "outside" / "s").exists()
    assert cli.main(["schema", "--write", "out/s"]) == 0
    assert cli.main(["schema", "--check", "out/s"]) == 0
    capsys.readouterr()


def test_cli_scan_reads_only_inside_the_roots(
    in_tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cutscene import cli

    assert cli.main(["scan", "outside"]) == 3
    assert cli.main(["scan", str(in_tree / "outside")]) == 3
    assert CANARY not in "".join(capsys.readouterr())


# ---------------------------------------------------------------- appends, ledgers, edit lists


def test_open_append_creates_appends_and_refuses_links(conf: cfg.Config, tree: Path) -> None:
    with conf.open_append("out/runs/ledger.jsonl") as handle:
        handle.write(b"one\n")
    with conf.open_append("out/runs/ledger.jsonl") as handle:
        handle.write(b"two\n")
    assert (tree / "out" / "runs" / "ledger.jsonl").read_bytes() == b"one\ntwo\n"
    (tree / "out" / "runs" / "linked.jsonl").symlink_to(tree / "outside" / "victim.json")
    os.link(tree / "outside" / "secret.txt", tree / "out" / "runs" / "hard.jsonl")
    for name in ("out/runs/linked.jsonl", "out/runs/hard.jsonl", "outside/new.jsonl"):
        with pytest.raises(PathRefused):
            conf.open_append(name)
    _outside_untouched(tree)


def test_ledgers_never_follow_links(conf: cfg.Config, tree: Path) -> None:
    from cutscene.schemas.results import read_ledger, write_ledger

    runs = tree / "out" / "runs" / "r1"
    runs.mkdir(parents=True)
    (runs / "ledger.jsonl").symlink_to(tree / "outside" / "secret.txt")
    with pytest.raises(PathRefused):
        read_ledger(runs / "ledger.jsonl", config=conf)
    with pytest.raises(PathRefused):
        write_ledger(runs / "ledger.jsonl", [], config=conf)
    # Without a config the old predictable scratch name is gone: a link planted there is ignored.
    (runs / "other.jsonl.tmp").symlink_to(tree / "outside" / "victim.json")
    write_ledger(runs / "other.jsonl", [])
    assert (runs / "other.jsonl").read_bytes() == b""
    assert read_ledger(runs / "missing.jsonl", config=conf) == []
    _outside_untouched(tree)


def test_an_edit_list_or_spec_through_a_link_is_refused(conf: cfg.Config, tree: Path) -> None:
    from cutscene.core.edl import load_edl
    from cutscene.schemas.task import load_spec

    (tree / "outside" / "edit.json").write_text("{}", encoding="utf-8")
    (tree / "footage" / "edit.json").symlink_to(tree / "outside" / "edit.json")
    (tree / "footage" / "spec.toml").symlink_to(tree / "outside" / "secret.txt")
    with pytest.raises(PathRefused):
        load_edl("footage/edit.json", conf)
    with pytest.raises(PathRefused):
        load_spec("footage/spec.toml", conf)


def test_the_call_log_is_never_written_through_a_link(conf: cfg.Config, tree: Path) -> None:
    from cutscene.tools import registry as reg

    log = tree / "out" / "calls.jsonl"
    log.parent.mkdir(parents=True)
    log.symlink_to(tree / "outside" / "victim.json")
    ctx = reg.ToolContext.create(conf, call_log=log, surface="test")
    envelope = reg.envelope_for_exception(PathRefused("x"))
    reg._log_call(ctx, "probe", envelope, [])
    _outside_untouched(tree)


def test_links_an_export_makes_are_tracked_and_cleared(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    link = conf.make_link("out/proj/public/media", "footage/deep", log=log)
    assert link.is_symlink() and os.readlink(link) == str(tree / "footage" / "deep")
    with pytest.raises(PathRefused):
        conf.make_link("out/proj/public/escape", tree / "outside")
    with pytest.raises(Refused) as err:
        conf.make_link("out/proj/public/media", "footage/a.mov")
    assert err.value.code == "exists"
    (tree / "out" / "proj" / "public" / "theirs").symlink_to(tree / "footage" / "a.mov")
    conf.write_manifest("out/proj", log)
    result = conf.clear_written("out/proj")
    assert result.removed == ["public/media"]
    assert (tree / "out" / "proj" / "public" / "theirs").is_symlink()
    assert (tree / "footage" / "deep").is_dir()


# ---------------------------------------------------------------- first code review: S1, S2 and envelopes
#
# Each test below reproduces a finding of the first code review of the core modules
# (commit 6ae2b95), where the bad behaviour was observed. Every one fails on
# that commit's config.

CACHE_NAMESPACES = (
    "probe",
    "transcribe",
    "sheets",
    "beats",
    "proxy",
    "text",
    "audio",
    "validate",
    "context",
    "estimate",
    "reference",
    "render",
    "config",
)

CARD_EDL = {
    "schema": "edl/1",
    "timeline": {"width": 64, "height": 64, "fps": "30/1"},
    "sources": {},
    "video": [{"id": "card", "kind": "card", "text": "x", "duration": 0.5}],
}


def _tree_names(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_s1_a_planted_cache_root_names_the_root_that_moved(conf: cfg.Config, tree: Path) -> None:
    """S1: ``resolve_write('out/.cache/r1')`` returned a path under ``outside/``."""
    (tree / "out").mkdir()
    (tree / "outside" / "anything").mkdir()
    (tree / "out" / ".cache").symlink_to(tree / "outside" / "anything")
    for call in (
        lambda: conf.resolve_write("out/.cache/r1"),
        lambda: conf.resolve_read("out/.cache/r1", must_exist=False),
        lambda: conf.write_text("out/.cache/r1/plan.json", "{}"),
        lambda: conf.work_dir("render", cfg.WriteLog()),
    ):
        with pytest.raises(PathRefused):
            call()
    with pytest.raises(PathRefused) as err:
        conf.resolve_write("out/.cache/r1")
    assert err.value.code == "link_in_the_way"
    assert err.value.details["root"] == "out/.cache"
    assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500
    assert _tree_names(tree / "outside" / "anything") == []
    assert conf.can_write("out/x.json")


def test_s1_an_explicit_cache_folder_planted_as_a_link_is_refused(tree: Path) -> None:
    """S1, with ``[cache] dir`` set: the cache root is pinned too, not only the derived one."""
    conf = cfg.explicit_config(
        [tree / "footage"], tree / "out", base_dir=tree, cache_dir=tree / "out" / "cache", env={}
    )
    (tree / "out").mkdir()
    (tree / "out" / "cache").symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        conf.cache_path("probe", cfg.cache_key("e"), ".json")
    with pytest.raises(PathRefused) as err:
        conf.resolve_write("out/cache/probe/x.json")
    assert err.value.code == "link_in_the_way"
    with pytest.raises(PathRefused):
        conf.resolve_read("out/cache/secret.txt")
    _outside_untouched(tree)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are not on PATH",
)
def test_s1_render_into_a_planted_cache_writes_nothing_outside(
    conf: cfg.Config, tree: Path
) -> None:
    """S1 end to end: render with ``out_dir: out/.cache/r1`` wrote its master, edl.json, plan.json,
    provenance.csv, receipt.json and stems/ outside the output root, and returned ok."""
    from cutscene.tools.registry import ToolContext, call_tool

    (tree / "out").mkdir()
    (tree / "outside" / "anything").mkdir()
    (tree / "out" / ".cache").symlink_to(tree / "outside" / "anything")
    envelope = call_tool(
        "render",
        {"edl": CARD_EDL, "out_dir": "out/.cache/r1", "draft": False},
        ToolContext.create(conf),
    )
    assert envelope.status == "refused", envelope.to_compact_dict()
    assert _tree_names(tree / "outside" / "anything") == []
    _outside_untouched(tree, expect={"secret.txt", "victim.json", "anything"})
    assert json_tokens(envelope.to_compact_dict()) <= 500


@pytest.mark.parametrize("namespace", CACHE_NAMESPACES)
def test_s2_every_cache_namespace_link_is_refused(
    conf: cfg.Config, tree: Path, namespace: str
) -> None:
    """S2: ``cache_path`` ran ``mkdir`` and returned a path through any namespace link."""
    conf.cache_dir.mkdir(parents=True)
    (conf.cache_dir / namespace).symlink_to(tree / "outside")
    with pytest.raises(PathRefused):
        conf.cache_path(namespace, cfg.cache_key(namespace), ".json")
    with pytest.raises(PathRefused):
        conf.work_dir(namespace, cfg.WriteLog())
    with pytest.raises(PathRefused):
        conf.write_text(conf.cache_dir / namespace / "x.json", "{}")
    _outside_untouched(tree)


def test_s2_a_namespace_link_planted_deeper_in_the_cache_root_is_refused(
    conf: cfg.Config, tree: Path
) -> None:
    """S2, one level up: the cache folder's parent chain is walked without following links."""
    (tree / "out").mkdir()
    (tree / "elsewhere").mkdir()
    (tree / "elsewhere" / "probe").symlink_to(tree / "outside")
    (tree / "out" / ".cache").symlink_to(tree / "elsewhere")
    with pytest.raises(PathRefused):
        conf.cache_path("probe", cfg.cache_key("d"), ".json")
    _outside_untouched(tree)


def _plant_namespace(config: cfg.Config, outside: Path, namespace: str) -> Path:
    target = outside / namespace
    target.mkdir(parents=True)
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    (config.cache_dir / namespace).symlink_to(target, target_is_directory=True)
    return target


def test_s2_contact_sheet_through_a_linked_namespace_writes_nothing_outside(
    tool_config: cfg.Config, tool_ctx: object, tmp_path: Path
) -> None:
    """S2 end to end: contact_sheet wrote ``<key>.png`` and ``<key>.json`` outside, then returned refused."""
    from cutscene.tools.registry import call_tool

    target = _plant_namespace(tool_config, tmp_path / "outside", "sheets")
    envelope = call_tool("contact_sheet", {"paths": ["clips"]}, tool_ctx)  # type: ignore[arg-type]
    assert envelope.status != "ok", envelope.to_compact_dict()
    assert _tree_names(target) == []
    assert json_tokens(envelope.to_compact_dict()) <= 500


def test_s2_probe_through_a_linked_namespace_writes_nothing_outside(
    tool_config: cfg.Config, tool_ctx: object, tmp_path: Path
) -> None:
    """S2 end to end (the review's repro_paths): probe returned ok and left its entries outside."""
    from cutscene.tools.registry import call_tool

    target = _plant_namespace(tool_config, tmp_path / "outside", "probe")
    envelope = call_tool("probe", {"paths": ["clips"]}, tool_ctx)  # type: ignore[arg-type]
    assert _tree_names(target) == [], envelope.to_compact_dict()


def test_e3_a_refusal_with_long_roots_fits_the_budget_and_writes_them_all(tree: Path) -> None:
    """Twenty long roots made a 2,500-token refusal; now the list is cut and the rest go to a detail file."""
    far = tree / ("long_" + "d" * 60) / ("deeper_" + "e" * 60)
    roots = []
    for i in range(25):
        root = far / f"footage_root_number_{i:02d}_with_a_long_descriptive_name"
        root.mkdir(parents=True)
        roots.append(root)
    conf = cfg.explicit_config(roots, tree / "out", base_dir=tree / "project", env={})
    with pytest.raises(PathRefused) as err:
        conf.resolve_read(tree / "outside" / "secret.txt")
    details = err.value.details
    assert details["roots_left_out"] == 27 - len(details["roots"])
    assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500
    detail_files = sorted((conf.cache_dir / "config").glob("*.roots.json"))
    assert len(detail_files) == 1 and details["detail"].endswith(".roots.json")
    written = json.loads(detail_files[0].read_text(encoding="utf-8"))
    assert written["read_roots"][:25] == [str(r) for r in roots]
    _outside_untouched(tree)


def test_e3_a_path_in_another_script_is_cut_by_tokens(conf: cfg.Config, tree: Path) -> None:
    """160 characters of CJK are about 160 tokens, and the path is shown twice."""
    path = "/" + "影片" * 400 + "/x.mov"
    for call in (
        lambda: conf.resolve_read(path),
        lambda: conf.resolve_write(path),
        lambda: conf.resolve_read("footage/" + "影" * 400, kind="file"),
    ):
        with pytest.raises((PathRefused, NotFound)) as err:
            call()
        assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500


def test_e3_a_config_file_with_many_problems_fits_the_budget(tree: Path) -> None:
    """A config file with 300 unknown keys made an 11,780-token error."""
    from cutscene.errors import InvalidInput

    source = tree / cfg.CONFIG_FILENAME
    source.write_text(
        "[roots]\n" + "".join(f"bad_key_{i}_{'z' * 50} = 1\n" for i in range(300)),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInput) as err:
        cfg.load_config(source, env={})
    details = err.value.details
    assert "300 problem(s)" in str(err.value)
    assert details["problems_left_out"] == 300 - len(details["problems"]) > 0
    assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500
    source.write_text("[" + "k" * 3000 + "]\nx = 1\n", encoding="utf-8")
    with pytest.raises(InvalidInput) as err:
        cfg.load_config(source, env={})
    assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500
    source.write_text("[roots\n" + "x" * 5000, encoding="utf-8")
    with pytest.raises(InvalidInput) as err:
        cfg.load_config(source, env={})
    assert json_tokens(envelope_for_exception(err.value).to_compact_dict()) <= 500
    deep = tree / ("q" * 200) / ("r" * 200) / ("影" * 200) / "missing.toml"
    with pytest.raises(NotFound) as missing:
        cfg.load_config(deep, env={})
    assert json_tokens(envelope_for_exception(missing.value).to_compact_dict()) <= 500


# ---------------------------------------------------------------- files handed to ffmpeg


def test_a_folder_swapped_while_ffmpeg_writes_sends_nothing_outside(
    conf: cfg.Config, tree: Path
) -> None:
    """Review finding: a render output was swapped for a link between the last check and ffmpeg's open.

    The program now writes through a descriptor to a file created in the
    walked folder, so swapping the folder for a link to ``outside/`` cannot
    move the bytes; the move into place then sees the folder has moved and
    refuses, and nothing outside changes.
    """
    from cutscene.core import ffmpeg as ff

    draft = tree / "out" / "r" / "draft"
    draft.mkdir(parents=True)
    with pytest.raises(PathRefused):
        with conf.staged_arg("out/r/draft/clip_9x16.mp4", finish=ff.faststart_copy) as arg:
            temp_name = next(p.name for p in draft.iterdir() if p.name.endswith(".part.mp4"))
            (tree / "outside" / temp_name).symlink_to(tree / "outside" / "victim.json")
            draft.rename(tree / "out" / "r" / "hold")
            draft.symlink_to(tree / "outside")
            ff.run_ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=64x48:r=10:d=0.5",
                    "-c:v",
                    "mpeg4",
                    "-f",
                    "mp4",
                    "-y",
                    arg,
                ]
            )
    (tree / "outside" / temp_name).unlink()
    _outside_untouched(tree)
    assert not (tree / "outside" / "clip_9x16.mp4").exists()


def test_a_temporary_output_replaced_by_a_link_is_refused(conf: cfg.Config, tree: Path) -> None:
    out = tree / "out"
    out.mkdir()
    with pytest.raises(PathRefused) as caught:
        with conf.staged_arg("out/plan.bin") as arg:
            os.write(arg.fd, b"mine")
            temp = next(p for p in out.iterdir() if ".part" in p.name)
            temp.unlink()
            temp.symlink_to(tree / "outside" / "victim.json")
    assert caught.value.code == "link_in_the_way"
    assert not (out / "plan.bin").exists()
    _outside_untouched(tree)


def test_the_runner_refuses_a_descriptor_it_was_not_handed(conf: cfg.Config, tree: Path) -> None:
    from cutscene.core import ffmpeg as ff

    with conf.open_arg("footage/a.mov") as arg:
        named = str(arg)
        with pytest.raises(ValueError, match="no open file was handed over"):
            ff.run_ffmpeg(["-i", named, "-f", "null", "-"])
        with pytest.raises(ValueError, match="once for each use"):
            ff.run_ffmpeg(["-i", arg, "-i", arg, "-f", "null", "-"])
    with conf.staged_arg("out/x.mp4") as out:
        with pytest.raises(ValueError, match="faststart"):
            ff.run_ffmpeg(["-f", "lavfi", "-i", "color", "-movflags", "+faststart", out])
        os.write(out.fd, b"x")


# ---------------------------------------------------------------- the manifest


def test_a_forged_manifest_deletes_nothing(conf: cfg.Config, tree: Path) -> None:
    """Review finding: a hand-written manifest listing a person's file (real size, time, inode) removed it."""
    draft = tree / "out" / "r" / "draft"
    draft.mkdir(parents=True)
    notes = draft / "my_notes.txt"
    notes.write_text("mine", encoding="utf-8")
    st = notes.stat()
    forged = {
        "schema": safefs.MANIFEST_SCHEMA,
        "folder": [os.stat(draft).st_dev, os.stat(draft).st_ino],
        "files": [
            {
                "path": "my_notes.txt",
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ino": st.st_ino,
            }
        ],
        "mac": "0" * 64,
    }
    (draft / safefs.MANIFEST_NAME).write_text(json.dumps(forged), encoding="utf-8")
    assert conf.read_manifest("out/r/draft") is None
    assert conf.clear_written("out/r/draft").removed == []
    assert notes.read_text(encoding="utf-8") == "mine"


def test_a_manifest_copied_from_another_folder_is_not_trusted(conf: cfg.Config, tree: Path) -> None:
    log = cfg.WriteLog()
    conf.write_bytes("out/a/clip.mp4", b"one", log=log)
    conf.write_manifest("out/a", log)
    (tree / "out" / "b").mkdir()
    (tree / "out" / "b" / "clip.mp4").write_bytes(b"one")
    shutil.copy(
        tree / "out" / "a" / safefs.MANIFEST_NAME, tree / "out" / "b" / safefs.MANIFEST_NAME
    )
    assert conf.clear_written("out/b").removed == []
    assert (tree / "out" / "b" / "clip.mp4").exists()


def test_clear_written_with_select_removes_only_the_named_kinds(
    conf: cfg.Config, tree: Path
) -> None:
    log = cfg.WriteLog()
    for name in ("edit_master.mp4", "notes.txt"):
        conf.write_bytes(f"out/d/{name}", b"x", log=log)
    conf.write_manifest("out/d", log)
    result = conf.clear_written("out/d", select=lambda rel: rel.endswith(".mp4"))
    assert result.removed == ["edit_master.mp4"]
    assert result.kept == ["notes.txt"]
    assert (tree / "out" / "d" / "notes.txt").exists()
