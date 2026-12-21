"""CPU candidates must pass every CI lane before replacing the verified pin."""

import base64
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "vllm_cpu_ci", ROOT / ".github/scripts/vllm_cpu_ci.py"
)
ci = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ci)

VERSION = "0.35.1.dev202612160153"


@pytest.fixture
def api(monkeypatch):
    calls = []
    pin = {"version": VERSION, "run_id": 1}
    issues = []
    for key, value in {
        "GITHUB_RUN_ID": "2",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "example/proxy",
        "GITHUB_SHA": "a" * 40,
    }.items():
        monkeypatch.setenv(key, value)

    def request(method, path, data=None):
        calls.append((method, path, data))
        if method == "GET" and path.startswith("/contents/"):
            return {
                "sha": "file-sha",
                "content": base64.b64encode(json.dumps(pin).encode()).decode(),
            }
        if method == "GET":
            return issues
        return {}

    monkeypatch.setattr(ci, "github", request)
    return calls, pin, issues


def test_latest_resolves_a_compatible_prerelease(monkeypatch):
    def run(command, **kwargs):
        assert "--pre" in command
        assert "--only-binary=:all:" in command
        assert "--isolated" in command
        assert kwargs["check"]
        return subprocess.CompletedProcess(command, 0, json.dumps({"latest": VERSION}))

    monkeypatch.setattr(ci.subprocess, "run", run)
    assert ci.resolve(latest=True) == VERSION


def test_pinned_resolution_never_falls_back_to_latest(monkeypatch):
    def unavailable(*args):
        raise HTTPError("https://api.github.com", 404, "Not Found", None, None)

    monkeypatch.setattr(ci, "github", unavailable)
    with pytest.raises(HTTPError):
        ci.resolve()


def test_invalid_remote_pin_fails_closed(api):
    _, pin, _ = api
    pin["version"] = "latest"
    with pytest.raises(ValueError):
        ci.resolve()


def test_explicit_version_cli_writes_exact_output(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(SPEC.origin), "resolve", "--version", VERSION],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.strip() == VERSION
    assert output.read_text() == f"version={VERSION}\n"


@pytest.mark.parametrize("value", ["", "latest", "1.0\nversion=bad", "1.0.0;echo bad"])
def test_invalid_versions_are_rejected(value):
    with pytest.raises(ValueError):
        ci.validate_version(value)


def test_success_promotes_exact_candidate_and_closes_tracking_issue(api):
    calls, _, issues = api
    issues.append({"number": 7, "title": ci.ISSUE_TITLE, "body": ci.ISSUE_MARKER})
    candidate = "0.35.1.dev202612170001"
    assert ci.report(
        candidate, {"resolve": "success", "cpu": "success", "scheduler": "success"}
    )
    write = next(data for method, _, data in calls if method == "PUT")
    promoted = json.loads(base64.b64decode(write["content"]))
    assert promoted["version"] == candidate
    assert promoted["source_sha"] == "a" * 40
    assert promoted["run_id"] == 2
    assert write["sha"] == "file-sha"
    assert write["branch"] == ci.PIN_BRANCH
    assert ("PATCH", "/issues/7", {"state": "closed"}) in calls


@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped", ""])
@pytest.mark.parametrize("lane", ["resolve", "cpu", "scheduler"])
def test_any_unsuccessful_lane_keeps_the_pin_and_reports(api, lane, result):
    calls, _, _ = api
    statuses = dict.fromkeys(("resolve", "cpu", "scheduler"), "success")
    statuses[lane] = result
    assert not ci.report(VERSION, statuses)
    assert not any(method == "PUT" for method, _, _ in calls)
    issue = next(data for method, path, data in calls if path == "/issues")
    assert VERSION in issue["body"]
    assert result in issue["body"]


def test_missing_lane_is_not_success(api):
    calls, _, _ = api
    assert not ci.report(VERSION, {"resolve": "success", "cpu": "success"})
    assert not any(method == "PUT" for method, _, _ in calls)


def test_repeated_failure_comments_without_creating_duplicate_issue(api):
    calls, _, issues = api
    issues.extend(
        [
            {"number": 6, "title": ci.ISSUE_TITLE, "body": "Unrelated human issue"},
            {"number": 7, "title": ci.ISSUE_TITLE, "body": ci.ISSUE_MARKER},
        ]
    )
    assert not ci.report("", {"resolve": "failure"})
    assert any(path == "/issues/7/comments" for _, path, _ in calls)
    assert not any(path == "/issues" for _, path, _ in calls)


def test_old_rerun_cannot_replace_newer_pin_or_issue(api):
    calls, pin, _ = api
    pin["run_id"] = 3
    with pytest.raises(ValueError, match="older nightly"):
        ci.report(VERSION, dict.fromkeys(("resolve", "cpu", "scheduler"), "success"))
    assert all(method == "GET" for method, _, _ in calls)


def test_pin_publication_failure_is_not_reported_as_recovery(api, monkeypatch):
    calls, _, issues = api
    issues.append({"number": 7, "title": ci.ISSUE_TITLE, "body": ci.ISSUE_MARKER})
    original = ci.github

    def denied(method, path, data=None):
        if method == "PUT":
            raise HTTPError("https://api.github.com", 403, "Forbidden", None, None)
        return original(method, path, data)

    monkeypatch.setattr(ci, "github", denied)
    with pytest.raises(HTTPError):
        ci.report(VERSION, dict.fromkeys(("resolve", "cpu", "scheduler"), "success"))
    assert not any(method == "PATCH" for method, _, _ in calls)
