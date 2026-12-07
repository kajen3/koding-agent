"""Running bash commands, and the observation text the model reads about them."""

import asyncio
import time
from pathlib import Path

import pytest

from koding_agent.core import BashCall, BashResult
from koding_agent.core.limits import MAX_OUTPUT_CHARS
from koding_agent.core.tools.bash import format_bash_result, run_bash_tool, truncate


def bash(cmd: str) -> BashCall:
    return BashCall(id="1", cmd=cmd)


@pytest.mark.parametrize(
    "cmd,stdout,stderr,returncode",
    [
        pytest.param(
            "echo out; echo err >&2; exit 3", "out\n", "err\n", 3, id="streams-apart"
        ),
        pytest.param(r"printf '\377'", "\ufffd", "", 0, id="invalid-utf8-replaced"),
    ],
)
async def test_run_bash_tool_keeps_streams_apart(
    cmd: str, stdout: str, stderr: str, returncode: int
) -> None:
    result = await run_bash_tool(bash(cmd), timeout=5)

    assert result == BashResult.completed(cmd, stdout, stderr, returncode)


async def test_run_bash_tool_times_out() -> None:
    start = time.monotonic()

    result = await run_bash_tool(bash("sleep 5"), timeout=0.1)

    assert result == BashResult.timeout("sleep 5")
    assert time.monotonic() - start < 1


async def test_run_bash_tool_reports_a_command_python_cannot_start() -> None:
    """A null byte cannot reach the shell; that is a failed result, not a crash."""
    result = await run_bash_tool(bash("echo a\x00b"), timeout=1)

    assert result == BashResult.not_started("echo a\x00b", "embedded null byte")
    assert result.status == "failed"


async def test_run_bash_tool_reports_a_shell_the_os_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out of PIDs (the container's --pids-limit) is a failed result, not a crash."""

    async def no_pids(*_: object, **__: object) -> None:
        raise BlockingIOError(11, "Resource temporarily unavailable")

    monkeypatch.setattr(asyncio, "create_subprocess_shell", no_pids)

    result = await run_bash_tool(bash("ls"), timeout=1)

    assert result == BashResult.not_started(
        "ls", "[Errno 11] Resource temporarily unavailable"
    )


async def test_run_bash_tool_timeout_kills_child_processes(tmp_path: Path) -> None:
    """Killing only the shell would leave its children running unseen."""
    marker = tmp_path / "marker"

    await run_bash_tool(bash(f"(sleep 0.3; touch {marker}) & wait"), timeout=0.1)
    await asyncio.sleep(0.5)

    assert not marker.exists()


@pytest.mark.parametrize(
    "result,present,absent",
    [
        pytest.param(
            BashResult.completed("pwd", stdout="/repo", stderr="", returncode=0),
            ["pwd", "exit code 0", "stdout", "/repo", "stderr"],
            [],
            id="success",
        ),
        pytest.param(
            BashResult.completed(
                "ls nope", stdout="", stderr="no such file", returncode=2
            ),
            ["ls nope", "exit code 2", "stdout", "stderr", "no such file"],
            [],
            id="failure",
        ),
        pytest.param(
            BashResult.timeout("sleep 999", stdout="partial", stderr="oops"),
            ["sleep 999", "time limit"],
            ["exit code", "partial", "oops"],
            id="timeout-hides-output",
        ),
        pytest.param(
            BashResult.not_started("ls", "[Errno 11] Resource temporarily unavailable"),
            ["ls", "could not be started", "Resource temporarily unavailable"],
            ["exit code", "time limit"],
            id="not-started",
        ),
    ],
)
def test_format_bash_result(
    result: BashResult, present: list[str], absent: list[str]
) -> None:
    """Both streams are always labelled; a timeout discards output and exit code."""
    observation = format_bash_result(result)

    for part in present:
        assert part in observation
    for part in absent:
        assert part not in observation


@pytest.mark.parametrize(
    "text,limit,expected",
    [
        pytest.param("abc", 3, "abc", id="at-limit-unchanged"),
        pytest.param(
            "abcdef", 3, "abc\n[... truncated: showing 3 of 6 characters]", id="cut"
        ),
    ],
)
def test_truncate(text: str, limit: int, expected: str) -> None:
    assert truncate(text, limit) == expected


def test_format_bash_result_truncates_each_stream() -> None:
    """The model's context is what we pay for, so long output is cut before it."""
    long = "x" * (MAX_OUTPUT_CHARS + 1)
    result = BashResult.completed("cat big", stdout=long, stderr=long, returncode=0)

    observation = format_bash_result(result)

    assert long not in observation
    assert observation.count("[... truncated") == 2


@pytest.mark.parametrize(
    "result,status",
    [
        pytest.param(BashResult.completed("true", "", "", 0), "ok", id="exit-0"),
        pytest.param(BashResult.completed("false", "", "", 1), "failed", id="exit-1"),
        pytest.param(BashResult.timeout("sleep 9"), "failed", id="timeout"),
    ],
)
def test_bash_result_status(result: BashResult, status: str) -> None:
    assert result.status == status
