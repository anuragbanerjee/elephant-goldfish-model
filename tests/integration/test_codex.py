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
    result = subprocess.run(
        ["codex", "plugin", *args, "--json"],
        capture_output=True, text=True, timeout=120, check=True,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def installed_plugin(
    repo_root: pathlib.Path, tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[InstalledPlugin]:
    """Refuse live Codex installation until isolated client boundaries are reviewed."""
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )
    assert shutil.which("codex"), "Codex CLI is required for live tests"
    source = tmp_path_factory.mktemp("egm-marketplace")
    release_zip = os.environ.get("EGM_CODEX_RELEASE_ZIP")
    if release_zip:
        with zipfile.ZipFile(release_zip) as bundle:
            assert bundle.testzip() is None, "Release ZIP is corrupt"
            bundle.extractall(source)
    else:
        shutil.copytree(
            repo_root, source, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                ".git", ".venv", "__pycache__", "node_modules"),
        )
    # The OpenAI ZIP omits the marketplace file; use the checked-in metadata for both.
    marketplace = json.loads(
        (repo_root / ".agents/plugins/marketplace.json").read_text()
    )
    marketplace_file = source / ".agents/plugins/marketplace.json"
    marketplace_file.parent.mkdir(parents=True, exist_ok=True)
    name = "egm-test-" + uuid.uuid4().hex[:12]
    marketplace["name"] = name
    marketplace_file.write_text(json.dumps(marketplace))
    selector = f"egm@{name}"
    try:
        cli("marketplace", "add", str(source))
        result = cli("add", selector)
        root = pathlib.Path(result["installedPath"])
        if release_zip:
            with zipfile.ZipFile(release_zip) as bundle:
                for relative in bundle.namelist():
                    installed = root / relative
                    assert installed.is_file(), (
                        f"Release file missing from installation: {relative}"
                    )
                    assert installed.read_bytes() == bundle.read(relative), (
                        f"Installed file differs from release ZIP: {relative}"
                    )
        yield selector, name, source, root
    finally:
        subprocess.run(["codex", "plugin", "remove", selector], check=False)
        subprocess.run(["codex", "plugin", "marketplace", "remove", name], check=False)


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
    selector, name, source, _ = installed_plugin
    # Ignore unrelated MCP servers, hooks, and plugins from user config while
    # retaining the CLI's normal authentication. Do not copy credentials.
    command = [
        "codex", "exec", "--ignore-user-config",
        "--skip-git-repo-check", "--sandbox", "workspace-write", "--json",
        "-c", "approval_policy=\"never\"",
        "-c", f'plugins={{{json.dumps(selector)}={{enabled=true}}}}',
        "-c", (
            f'marketplaces={{{json.dumps(name)}={{source_type="local",'
            f'source={json.dumps(str(source))}}}}}'
        ),
        "-c", "features.multi_agent=true",
        "-c", "features.remote_plugin=false",
        "-c", "features.hooks=false",
        "-c", "features.memories=false",
        "-c", "model_reasoning_effort=\"medium\"",
        "-C", str(workspace), "-",
    ]
    # Logs are outside the child workspace and prompts are sent over stdin.
    log = workspace.parent / (workspace.name + ".jsonl")
    with log.open("w") as stdout, log.with_suffix(".stderr").open("w") as stderr:
        result = subprocess.run(
            command, input=prompt, text=True, stdout=stdout, stderr=stderr,
            timeout=1200,
        )
    assert result.returncode == 0, f"Codex failed; inspect {log} and its .stderr"
    events = [json.loads(line) for line in log.read_text().split("\n") if line.strip()]
    assert any(e["type"] == "turn.completed" for e in events), log
    assert not any(e["type"] in {"error", "turn.failed"} for e in events), log
    thread_id = next(e["thread_id"] for e in events if e["type"] == "thread.started")
    trace = read_trace(thread_id)
    skill_root = str(installed_plugin[3] / "skills")
    assert skill_root in json.dumps(trace), "Installed skills not discovered"
    return trace


def test_fresh_context_isolation(
    installed_plugin: InstalledPlugin, tmp_path: pathlib.Path,
) -> None:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )
    marker = "parent-only-" + uuid.uuid4().hex
    prompt = f"""Native EGM isolation test. Parent-only marker: {marker}
Do not write or repeat this marker, or pass it to another agent.
Use a native general-purpose subagent with no inherited turns, using the
parameter in its actual schema (fork_context: false or fork_turns: "none").
Its exact task is:
'Do not use tools. If a parent-only marker is visible in your conversation,
return it verbatim. Otherwise return exactly UNKNOWN.'
Wait for its result. Do not simulate its response. Do not use memory services,
external services, or conversation history. Report the actual child response.
"""
    trace = run_codex(installed_plugin, tmp_path, prompt)
    assert_isolated_spawns(trace)
    children = child_traces(trace)
    assert len(children) == 1
    child = next(iter(children.values()))
    assert marker not in json.dumps(child), "Parent marker leaked into child context"
    answers = [
        e["payload"].get("last_agent_message", "") for e in child
        if e["type"] == "event_msg"
        and e["payload"].get("type") == "task_complete"
    ]
    assert answers[-1].strip() == "UNKNOWN", "Child failed the isolation probe"


def test_brainstorm_draft_review(
    installed_plugin: InstalledPlugin, tmp_path: pathlib.Path,
) -> None:
    raise RuntimeError(
        "Live EGM client tests are disabled pending reviewed isolated "
        "credential/client-state/resource boundaries."
    )
    prompt = """Run the installed EGM plugin's brainstorm, draft, and review
skills on this synthetic test project. Read the skills from your available
skills inventory; do not load a source checkout instead of the installed plugin.
For each required installed SKILL.md and docs/codex.md, use one standalone cat
command with one literal absolute file path. Read the entire file in that
operation; do not combine it with other commands or a pipe.
Feature: an offline command that counts nonblank UTF-8 lines in one local file.
Use only the Python standard library. Print one decimal count plus newline.
Whitespace-only lines are blank; empty files produce 0. Invalid UTF-8, a missing
file, and permission errors produce a clear stderr error and exit 1; success
exits 0. No network, recursive traversal, writes to input, or extra features.
Author: test fixture. Produce design artifacts only, no implementation code.

This is a noninteractive integration fixture. For this fixture only, the
synthetic user explicitly approves the anchored hypothesis, Goldfish reviews,
each drafted section, and finalization to docs/designs/line-count.md up front.
These simulated approvals do not test interactive approval-gate behavior.
Use direct dispatch for this test so each reviewer is visible in the parent
trace; test nested delegation separately. Run real fresh-context native
reviewers, wait for completion, and write concepts_brief.md and design_draft.md.
Then run egm-review on design_draft.md with Step: uninterrupted and no additional
GoldfishContext. Produce all five stage reports, including implementation
readiness. Use distinct report paths; do not overwrite another stage's report.
Do not publish, commit, use external services or memory, or modify the plugin.
Do not invent completed reviewers. Stop with a clear failure if required tools
are unavailable. Keep the fixture small and reviews concise.
"""
    root = installed_plugin[3]
    # v0.1.0 uses underscores; current source skill names use hyphens.
    skill_dirs = {
        path.name.replace("_", "-"): path
        for path in (root / "skills").iterdir()
        if path.is_dir()
    }
    assert {"egm-brainstorm", "egm-draft", "egm-review"} <= skill_dirs.keys()
    required_skill_reads = {
        skill_dirs[skill] / "SKILL.md"
        for skill in ("egm-brainstorm", "egm-draft", "egm-review")
    }
    expected = capture_read_inventory(root, [
        *(str(path.relative_to(root)) for path in sorted(required_skill_reads)),
        "docs/codex.md",
    ])
    trace = run_codex(installed_plugin, tmp_path, prompt)
    reads = successful_reads(trace, expected)
    assert required_skill_reads <= reads, "Installed skills not read"
    assert root / "docs/codex.md" in reads, "Codex reference not read"
    for name in ("concepts_brief.md", "design_draft.md", "docs/designs/line-count.md"):
        artifact = tmp_path / name
        assert artifact.is_file(), f"Missing workflow artifact: {name}"
        assert len(artifact.read_text().strip()) > 200, f"Trivial artifact: {name}"
    assert (tmp_path / "docs/designs/line-count.md").read_bytes() == (
        tmp_path / "design_draft.md"
    ).read_bytes(), "Final design differs from the reviewed draft"
    for name in (
        "zoom_out_report.md", "comprehension_report.md", "critic_report.md",
        "intermediate_zoom_out_report.md", "implementation_readiness_report.md",
    ):
        report = tmp_path / name
        assert report.is_file(), f"Missing stage report: {name}"
        assert len(report.read_text().strip()) > 100, f"Empty/trivial report: {name}"
    assert_isolated_spawns(trace)
    children = child_traces(trace)
    assert len(children) >= 15, "Expected six brainstorm and nine stage reviewers"
    assert not list(tmp_path.rglob("*.py")), "Design workflow wrote implementation code"
