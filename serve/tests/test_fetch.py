"""`vox-serve fetch`, with the network and the engine both faked.

The real download needs ~11 GB and an engine checkout, so what is pinned here
is the contract: which call is made with which arguments, where the directory
comes from, and that a machine with no engine checkout still gets its weights and
leaves with exit code 0.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from vox_serve import fetch
from vox_serve.settings import Settings

FORBIDDEN = ("torch", "torchaudio", "fastapi", "indextts", "uvicorn", "huggingface_hub")


class Recorder:
    """Collects every call the fakes see, plus the CWD at the aux-models call."""

    def __init__(self) -> None:
        self.snapshots: list[dict[str, Any]] = []
        self.aux: list[tuple[str, str]] = []

    def snapshot_download(self, **kwargs: Any) -> str:
        self.snapshots.append(kwargs)
        return str(kwargs["local_dir"])

    def ensure_models_available(self, directory: str) -> None:
        self.aux.append((directory, str(Path.cwd())))


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, recorder: Recorder) -> Recorder:
    """A stand-in for `huggingface_hub`, so no network and no real download."""
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=recorder.snapshot_download),
    )
    return recorder


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, recorder: Recorder, tmp_path: Path) -> Path:
    """An engine checkout: the directory marker plus an importable fake module."""
    root = tmp_path / "engine"
    (root / "indextts" / "utils").mkdir(parents=True)
    for name in ("indextts", "indextts.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    mod = types.ModuleType("indextts.utils.model_download")
    mod.ensure_models_available = recorder.ensure_models_available  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "indextts.utils.model_download", mod)
    return root


def test_the_checkpoints_dir_follows_the_backend_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset means <VOX_IDX_ROOT>/checkpoints, the same fallback the backend uses."""
    monkeypatch.setenv("VOX_IDX_ROOT", str(tmp_path / "engine"))
    monkeypatch.delenv("VOX_IDX_CHECKPOINTS", raising=False)
    assert fetch.checkpoints_dir(Settings()) == tmp_path / "engine" / "checkpoints"

    monkeypatch.setenv("VOX_IDX_CHECKPOINTS", str(tmp_path / "weights"))
    assert fetch.checkpoints_dir(Settings()) == tmp_path / "weights"


def test_an_explicit_directory_wins_over_the_settings(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    assert fetch.checkpoints_dir(Settings(), target) == target


def test_the_base_weights_go_to_the_repo_root_of_the_checkpoints_dir(
    hub: Recorder, engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOX_IDX_ROOT", str(engine))
    target = tmp_path / "weights"

    assert fetch.run(target, settings=Settings()) == 0

    assert hub.snapshots == [
        {"repo_id": fetch.DEFAULT_REPO, "revision": None, "local_dir": str(target)}
    ]
    assert target.is_dir()


def test_the_repo_and_revision_are_passed_through(
    hub: Recorder, engine: Path, tmp_path: Path
) -> None:
    fetch.run(tmp_path / "w", "IndexTeam/IndexTTS-2.5", "v1.2.3", Settings())
    assert hub.snapshots[0]["repo_id"] == "IndexTeam/IndexTTS-2.5"
    assert hub.snapshots[0]["revision"] == "v1.2.3"


def test_the_engine_is_asked_for_its_aux_models_with_the_checkpoints_dir(
    hub: Recorder, engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine puts them in <dir>/hf_cache, keyed off the CWD it runs under."""
    monkeypatch.setenv("VOX_IDX_ROOT", str(engine))
    target = tmp_path / "weights"

    fetch.run(target, settings=Settings())

    assert hub.aux == [(str(target), str(engine.resolve()))]


def test_the_cwd_is_handed_back(engine: Path, recorder: Recorder) -> None:
    before = Path.cwd()
    assert fetch.ensure_aux_models(Path("/tmp"), engine) is True
    assert Path.cwd() == before


def test_no_engine_checkout_is_not_a_failure(
    hub: Recorder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Outside the image there is no engine, and the base weights are the point."""
    monkeypatch.setenv("VOX_IDX_ROOT", str(tmp_path / "nope"))
    target = tmp_path / "weights"

    assert fetch.run(target, settings=Settings()) == 0

    assert len(hub.snapshots) == 1
    assert hub.aux == []
    out = capsys.readouterr().out
    assert "first start" in out
    assert str(target) in out


def test_an_unimportable_engine_module_falls_back_the_same_way(
    hub: Recorder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The marker directory exists but the module does not: a partial checkout."""
    root = tmp_path / "engine"
    (root / "indextts").mkdir(parents=True)
    monkeypatch.setenv("VOX_IDX_ROOT", str(root))

    assert fetch.run(tmp_path / "w", settings=Settings()) == 0
    assert hub.aux == []
    assert "first start" in capsys.readouterr().out


def test_the_reported_size_is_what_is_on_disk(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"x" * 10)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y" * 6)
    assert fetch.disk_usage(tmp_path) == (16, 2)
    assert fetch.human(16) == "16.0 B"
    assert fetch.human(3 * 1024**3) == "3.0 GiB"


# -- the CLI ----------------------------------------------------------------


def test_no_subcommand_runs_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    monkeypatch.setattr(entry, "create_app", lambda settings: "app")

    assert entry.main([]) == 0
    assert seen["app"] == "app"


def test_the_serve_subcommand_runs_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    monkeypatch.setattr(entry, "create_app", lambda settings: "app")

    assert entry.main(["serve"]) == 0
    assert seen["app"] == "app"


def test_the_fetch_subcommand_reaches_the_fetcher(monkeypatch: pytest.MonkeyPatch) -> None:
    import vox_serve.__main__ as entry

    seen: dict[str, Any] = {}
    monkeypatch.setattr(entry.fetch, "run", lambda *a: seen.update(args=a) or 0)
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **kw: pytest.fail("server started"))

    assert entry.main(["fetch", "--checkpoints", "/w", "--repo", "r", "--revision", "v"]) == 0
    assert seen["args"][:3] == ("/w", "r", "v")
    assert isinstance(seen["args"][3], Settings)


def test_fetch_advertises_its_flags() -> None:
    import vox_serve.__main__ as entry

    with pytest.raises(SystemExit):
        entry._parser().parse_args(["fetch", "--help"])


def test_importing_fetch_pulls_in_nothing_heavy() -> None:
    """`vox-serve fetch` runs on a machine with no GPU stack installed."""
    code = (
        "import vox_serve.fetch, sys;"
        f"leaked=[m for m in {FORBIDDEN!r} if m in sys.modules];"
        "print(','.join(leaked))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"vox_serve.fetch imported {out.stdout.strip()}"


def test_a_failed_download_is_one_line_and_a_non_zero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(**_: Any) -> str:
        raise OSError("connection reset\n  by peer")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=refuse)
    )
    assert fetch.run(tmp_path / "weights", settings=Settings()) == 1
    err = capsys.readouterr().err
    assert (
        err
        == f"vox-serve fetch: downloading {fetch.DEFAULT_REPO} failed: connection reset by peer\n"
    )


def test_an_engine_that_cannot_fetch_its_aux_models_fails_the_same_way(
    hub: Recorder,
    engine: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(directory: str) -> None:
        raise RuntimeError("w2v-bert is gated")

    monkeypatch.setattr(
        sys.modules["indextts.utils.model_download"], "ensure_models_available", refuse
    )
    monkeypatch.setenv("VOX_IDX_ROOT", str(engine))
    assert fetch.run(tmp_path / "weights", settings=Settings()) == 1
    assert "auxiliary models" in capsys.readouterr().err


def test_a_missing_hub_client_says_which_extra_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # makes the import fail
    assert fetch.run(tmp_path / "weights", settings=Settings()) == 1
    assert "vox-serve[indextts]" in capsys.readouterr().err
