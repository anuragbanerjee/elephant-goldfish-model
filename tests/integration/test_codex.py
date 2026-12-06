# Copyright 2026 Google LLC.
# SPDX-License-Identifier: Apache-2.0

"""Native Codex integration is disabled pending reviewed isolated client boundaries."""

import json
import os
import pathlib
import shutil
import shlex
import stat
import subprocess
import uuid
import zipfile
from collections.abc import Iterator

import pytest


InstalledPlugin = tuple[str, str, pathlib.Path, pathlib.Path]


pytestmark = pytest.mark.skipif(
    os.environ.get("EGM_CODEX_LIVE") != "1",
    reason="Native Codex integration is disabled pending reviewed isolated client boundaries",
)


def cli(*args: str) -> dict:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )


@pytest.fixture(scope="module")
def installed_plugin(
    repo_root: pathlib.Path, tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[InstalledPlugin]:
    """Refuse live Codex installation until isolated client boundaries are reviewed."""
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )
    yield


def read_trace(thread_id: str) -> list[dict]:
    """Read only the trace identified by this test's native thread event."""
    codex_home = pathlib.Path(
        os.environ.get("CODEX_HOME", pathlib.Path.home() / ".codex")
    )
    sessions = codex_home / "sessions"
    paths = list(sessions.rglob(f"*{thread_id}.jsonl"))
    assert len(paths) == 1, f"Expected one retained Codex trace for {thread_id}"
    return [
        json.loads(line) for line in paths[0].read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def child_traces(trace: list[dict]) -> dict[str, list[dict]]:
    """Use native activity events; never trust a parent-written completion file."""
    activities = [
        e["payload"]["item"] for e in trace
        if e["type"] == "event_msg"
        and e["payload"].get("type") == "item_completed"
        and e["payload"].get("item", {}).get("type") == "SubAgentActivity"
    ]
    started = {a["agent_thread_id"] for a in activities if a["kind"] == "started"}
    completed = {a["agent_thread_id"] for a in activities if a["kind"] == "completed"}
    assert started, "No native SubAgentActivity launch evidence; check CLI trace schema"
    assert started <= completed, "Native reviewers did not all complete"
    children = {thread_id: read_trace(thread_id) for thread_id in started}
    for child in children.values():
        assert any(
            e["type"] == "event_msg"
            and e["payload"].get("type") == "task_complete"
            for e in child
        ), "Child has no completed turn"
    return children


def assert_isolated_spawns(trace: list[dict]) -> None:
    spawns = [
        json.loads(e["payload"]["arguments"]) for e in trace
        if e["type"] == "response_item"
        and e["payload"].get("type") == "function_call"
        and e["payload"].get("name", "").split("__")[-1] == "spawn_agent"
    ]
    assert spawns, "No native spawn tool arguments retained in trace"
    assert all(s.get("fork_context") is False or s.get("fork_turns") == "none"
               for s in spawns), "Reviewer inherited parent turns"


def capture_read_inventory(
    root: pathlib.Path, relative_paths: list[str],
) -> dict[pathlib.Path, str]:
    """Capture bounded trusted files before starting the candidate."""
    if (not root.is_absolute() or not 1 <= len(relative_paths) <= 16
            or os.open not in os.supports_dir_fd
            or not hasattr(os, "O_NOFOLLOW")):
        raise ValueError("A bounded inventory and no-follow directory access are required")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, directory_flags)
    expected = {}
    try:
        for name in relative_paths:
            relative = pathlib.Path(name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Expected read escapes the installed root")
            target = root / relative
            if target in expected:
                raise ValueError("Duplicate expected read")
            directory_fd = os.dup(root_fd)
            try:
                for part in relative.parts[:-1]:
                    child_fd = os.open(part, directory_flags, dir_fd=directory_fd)
                    os.close(directory_fd)
                    directory_fd = child_fd
                descriptor = os.open(
                    relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory_fd,
                )
                with os.fdopen(descriptor, "rb") as source:
                    before = os.fstat(source.fileno())
                    if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                            or before.st_size > 1_048_576):
                        raise ValueError("Expected read is not a bounded regular file")
                    content = source.read(1_048_577)
                    after = os.fstat(source.fileno())
                if (not content or len(content) != before.st_size
                        or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                        != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                    raise ValueError("Expected read changed during inventory capture")
                expected[target] = content.decode("utf-8")
            finally:
                os.close(directory_fd)
    finally:
        os.close(root_fd)
    return expected


def successful_reads(
    trace: list[dict], expected: dict[pathlib.Path, str],
) -> set[pathlib.Path]:
    """Match one completed literal read to its trusted pre-dispatch contents."""
    paths = set()
    for event in trace:
        if (event.get("type") != "event_msg"
                or event.get("payload", {}).get("type") != "item_completed"):
            continue
        item = event["payload"].get("item", {})
        commands = item.get("parsed_cmd", [])
        if (item.get("type") != "CommandExecution"
                or item.get("status") != "completed"
                or type(item.get("exit_code")) is not int
                or item["exit_code"] != 0
                or not isinstance(commands, list) or len(commands) != 1):
            continue
        command = commands[0]
        if not isinstance(command, dict) or command.get("type") not in {"read", "unknown"}:
            continue
        raw = command.get("cmd")
        if not isinstance(raw, str) or any(char in raw for char in "$`|;&<>*?{}()\n\r"):
            continue
        try:
            args = shlex.split(raw)
        except ValueError:
            continue
        if len(args) == 3 and args[:2] == ["cat", "--"]:
            args = ["cat", args[2]]
        if len(args) != 2 or args[0] != "cat":
            continue
        path = pathlib.Path(args[1])
        if not path.is_absolute() or ".." in path.parts or path not in expected:
            continue
        if command["type"] == "read" and command.get("path") != str(path):
            continue
        if expected[path] and item.get("aggregated_output") == expected[path]:
            paths.add(path)
    return paths


def run_codex(
    installed_plugin: InstalledPlugin, workspace: pathlib.Path, prompt: str,
) -> list[dict]:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )


def test_fresh_context_isolation(
    installed_plugin: InstalledPlugin, tmp_path: pathlib.Path,
) -> None:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )


def test_brainstorm_draft_review(
    installed_plugin: InstalledPlugin, tmp_path: pathlib.Path,
) -> None:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )
