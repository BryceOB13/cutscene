"""Gate (g): every URL is refused for agents, person-only flags need a terminal, and the fetch path is fenced.

No test reaches a platform: the fetch tests run a stub ``yt-dlp`` that writes
a generated clip.
"""

from __future__ import annotations

import io
import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from cutscene.config import Config
from cutscene.errors import Refused, Unavailable
from cutscene.reference import fetch as fetch_mod
from cutscene.reference.fetch import FETCH_HOSTS, USE_FILE_MESSAGE, classify_url, fetch
from cutscene.tokens import json_tokens
from cutscene.tools.registry import ToolContext, call_tool, get_command

URLS = [
    "https://www.youtube.com/watch?v=abc123",
    "https://youtu.be/abc123",
    "https://music.youtube.com/watch?v=abc",
    "https://m.youtube.com/shorts/abc",
    "https://www.tiktok.com/@someone/video/123",
    "https://vm.tiktok.com/ZMabc/",
    "https://www.instagram.com/reel/abc/",
    "https://www.pinterest.com/pin/1234567890/",
    "http://example.com/clip.mp4",
]


def _envelope(url: str, ctx: ToolContext) -> dict[str, object]:
    return call_tool("reference_analyze", {"video": url}, ctx).to_compact_dict()


@pytest.mark.parametrize("url", URLS)
def test_every_url_through_the_tool_is_refused_with_use_file(url: str, tool_config: Config) -> None:
    for surface in ("cli", "mcp"):
        env = _envelope(url, ToolContext.create(tool_config, surface=surface))
        assert env["status"] == "refused"
        error = env["error"]
        assert isinstance(error, dict)
        assert error["code"] == "use_file"
        assert error["message"] == USE_FILE_MESSAGE
        assert json_tokens(env) <= 500


def test_a_board_url_is_not_one_video(tool_config: Config) -> None:
    env = _envelope("https://www.pinterest.com/someone/boards/", ToolContext.create(tool_config))
    assert env["status"] == "refused"
    assert env["error"]["code"] == "not_one_video"  # type: ignore[index]


def test_classify_url_hosts_and_paths() -> None:
    assert classify_url("https://www.pinterest.com/pin/123/").allowed
    assert classify_url("https://pin.it/abcd").allowed
    assert classify_url("https://uk.pinterest.co.uk/pin/9/").allowed
    for url in URLS[:7]:
        assert classify_url(url).reason == "use_file"
    assert classify_url("http://www.pinterest.com/pin/1/").reason == "use_file"
    assert classify_url("https://www.pinterest.com/search/pins/?q=x").reason == "not_one_video"
    assert classify_url("https://www.pinterest.com/pin/1/?list=2").reason == "not_one_video"
    assert classify_url("https://evilpinterest.com/pin/1/").reason == "use_file"
    assert "youtube.com" not in FETCH_HOSTS and "tiktok.com" not in FETCH_HOSTS


def test_agent_facing_messages_name_no_switch_or_installer() -> None:
    """A string test over every message an agent can receive from this module."""
    import cutscene.reference as ref_pkg
    from cutscene.reference import measure

    sources = [Path(m.__file__).read_text(encoding="utf-8") for m in (fetch_mod, ref_pkg, measure)]
    messages = []
    for text in sources:
        for line in text.splitlines():
            if "fix=" in line or "message" in line.lower() or "raise " in line:
                messages.append(line.lower())
    joined = "\n".join(messages)
    for banned in (
        "pip install yt",
        "brew install yt",
        "--fetch",
        "allow-fetch",
        "curl_cffi",
        "impersonat",
        "cookies",
    ):
        assert banned not in joined, banned
    assert fetch_mod.USE_FILE_MESSAGE.endswith("pass the file.")


def _run(
    name: str, argv: list[str], ctx: ToolContext, capsys: pytest.CaptureFixture[str]
) -> tuple[int, dict[str, object]]:
    import cutscene.reference  # noqa: F401 - registers the refs commands

    spec = get_command(name)
    assert spec is not None
    code = spec.fn(argv, ctx)
    out = capsys.readouterr().out.strip().splitlines()
    return code, (json.loads(out[-1]) if out and out[-1].startswith("{") else {})


@pytest.mark.parametrize("flag", ["--own", "--show-agent", "--fetch"])
def test_person_flags_are_refused_without_a_terminal(
    flag: str,
    tool_config: Config,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    code, env = _run("refs add", ["clips/wide.mp4", flag], ToolContext.create(tool_config), capsys)
    assert code == 3
    assert env["status"] == "refused"
    assert env["error"]["code"] == "needs_person"  # type: ignore[index]


def test_fetch_refuses_without_approval(tool_config: Config) -> None:
    with pytest.raises(Refused) as info:
        fetch("https://www.pinterest.com/pin/1/", config=tool_config)
    assert info.value.code == "use_file"


def test_no_ytdlp_is_unavailable(tool_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(fetch_mod, "_ytdlp_setting", lambda _cfg: None)
    with pytest.raises(Unavailable) as info:
        fetch("https://www.pinterest.com/pin/1/", config=tool_config, approved=True)
    assert info.value.code == "fetch_missing"
    assert info.value.message == "No yt-dlp is installed. Pass a file."
    assert info.value.fix == "Pass a file."


STUB = textwrap.dedent(
    """\
    #!{python}
    import json, os, shutil, sys
    args = sys.argv[1:]
    if "--version" in args:
        print("{version}")
        sys.exit(0)
    url = args[-1]
    if "-J" in args:
        print(json.dumps({{"extractor_key": os.environ.get("STUB_EXTRACTOR", "Pinterest"), "id": "1", "title": "t"}}))
        sys.exit(0)
    folder = args[args.index("-P") + 1]
    shutil.copyfile({clip!r}, os.path.join(folder, "ref.mp4"))
    """
)


@pytest.fixture
def stub_ytdlp(tmp_path: Path, synth_set, monkeypatch: pytest.MonkeyPatch) -> Path:  # type: ignore[no-untyped-def]
    exe = tmp_path / "bin" / "yt-dlp"
    exe.parent.mkdir()
    exe.write_text(
        STUB.format(python=sys.executable, version="2026.11.20", clip=str(synth_set.path("talk"))),
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(fetch_mod, "_ytdlp_setting", lambda _cfg: str(exe))
    return exe


def test_stub_fetch_refuses_other_hosts_and_extractors(
    stub_ytdlp: Path, tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    for url in URLS[:7]:
        with pytest.raises(Refused) as info:
            fetch(url, config=tool_config, approved=True)
        assert info.value.code == "use_file"
    monkeypatch.setenv("STUB_EXTRACTOR", "Youtube")
    with pytest.raises(Refused) as info:
        fetch("https://www.pinterest.com/pin/77/", config=tool_config, approved=True)
    assert info.value.code == "unsupported_host"


def test_stub_fetch_rate_limit_and_retention(
    stub_ytdlp: Path,
    tool_config: Config,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    got = fetch("https://www.pinterest.com/pin/88/", config=tool_config, approved=True)
    assert (
        Path(got.path).is_file()
        and got.platform == "pinterest"
        and got.ytdlp_version == "2026.11.20"
    )
    with pytest.raises(Refused) as info:
        fetch("https://www.pinterest.com/pin/89/", config=tool_config, approved=True)
    assert info.value.code == "rate_limited"
    assert Path(got.path).parent.parent.name == "tmp"
    Path(got.path).unlink()
    Path(got.path).parent.rmdir()

    # A person approves a fetch at a (simulated) terminal: the file is measured and deleted.
    stamps = tool_config.cache_path("reference", "fetchtimes", ".json")
    stamps.write_text("[]", encoding="utf-8")

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", Terminal("pinterest\n"))
    from cutscene.reference._detect import text

    monkeypatch.setattr(text, "DISABLED_REASON", "text recognition needs macOS")
    code, env = _run(
        "refs add",
        ["https://www.pinterest.com/pin/90/", "--fetch", "--no-asr"],
        ToolContext.create(tool_config),
        capsys,
    )
    assert code == 0, env
    result = env["result"]
    assert isinstance(result, dict)
    assert result["source"].endswith("(deleted)")
    root = tool_config.cache_dir / "reference"
    assert not list(root.glob("tmp/*/ref.*")), "the fetched media must be gone"
    assert (root / "tmp").is_dir() and not list((root / "tmp").iterdir())
    assert not list(root.glob("*/evidence/sheet.jpg")), "no sheet without --show-agent"
    for cap in root.glob("*/evidence/captions.json"):
        assert json.loads(cap.read_text(encoding="utf-8"))["text_kept"] is False
    profile = next(root.glob("*/profile.json"))
    src = json.loads(profile.read_text(encoding="utf-8"))["source"]
    assert (
        src["url"] == "https://www.pinterest.com/pin/90/" and src["ytdlp_version"] == "2026.11.20"
    )
    assert "sheet" not in json.dumps(env)


def test_a_fetched_reference_keeps_no_transcript(
    tool_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transcript M2 caches for a fetched file is deleted; a saved file's stays cached."""
    from cutscene.core import transcribe as m2
    from cutscene.reference import measure

    folder = tool_config.cache_path("transcribe", "kept").parent
    (folder / "earlier.json").write_text("{}", encoding="utf-8")

    def fake(path: Path, *, config: Config, **_kw: object) -> str:
        (folder / "heard.json").write_text('{"text": "spoken words"}', encoding="utf-8")
        return "transcript"

    monkeypatch.setattr(m2, "transcribe_file", fake)
    assert measure._transcribe(Path("ref.mp4"), tool_config, None, forget=True) == "transcript"
    assert not (folder / "heard.json").exists()
    assert (folder / "earlier.json").exists()
    measure._transcribe(Path("own.mp4"), tool_config, None, forget=False)
    assert (folder / "heard.json").exists()


def test_deleting_a_fetch_removes_the_pieces_yt_dlp_left(tool_config: Config) -> None:
    from cutscene.reference import measure
    from cutscene.reference.fetch import fetch_folder

    folder = fetch_folder(tool_config, "0123456789abcdef")
    assert folder == tool_config.cache_dir / "reference" / "tmp" / "0123456789abcdef"
    (folder / "ref.mp4").write_bytes(b"video")
    (folder / "ref.f251.webm.part").write_bytes(b"piece")
    measure._delete_fetched(folder / "ref.mp4")
    assert not folder.exists() and folder.parent.is_dir()


def test_a_linked_tmp_folder_is_refused(tool_config: Config, tmp_path: Path) -> None:
    from cutscene.reference.fetch import fetch_folder

    outside = tmp_path / "outside"
    outside.mkdir()
    link = tool_config.cache_path("reference", "tmp")
    if link.is_dir() and not link.is_symlink():
        link.rmdir()
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(Refused) as info:
        fetch_folder(tool_config, "0123456789abcdef")
    assert info.value.code == "path_outside_roots"
    assert not list(outside.iterdir())
