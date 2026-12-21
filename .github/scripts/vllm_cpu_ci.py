#!/usr/bin/env python
"""Resolve and promote CPU nightlies independently of the ordinary CI lane."""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

PIN_BRANCH = "ci-vllm-cpu-pin"
PIN_PATH = ".github/vllm-cpu-pin.json"
ISSUE_TITLE = "[CI] vLLM CPU nightly compatibility"
ISSUE_MARKER = "<!-- xpyd-vllm-cpu-nightly -->"


def github(method, path, data=None):
    request = Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}{path}",
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method=method,
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def validate_version(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.+-]*", value
    ):
        raise ValueError(f"Invalid vLLM CPU version: {value!r}")
    return value


def read_pin():
    file = github("GET", f"/contents/{PIN_PATH}?ref={PIN_BRANCH}")
    pin = json.loads(base64.b64decode(file["content"]))
    validate_version(pin["version"])
    return pin, file["sha"]


def resolve(version="", latest=False):
    if version:
        return validate_version(version)
    if not latest:
        return read_pin()[0]["version"]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "index",
            "versions",
            "vllm-cpu-nightly",
            "--pre",
            "--only-binary=:all:",
            "--json",
            "--index-url",
            "https://pypi.org/simple",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return validate_version(json.loads(result.stdout)["latest"])


def tracking_issue():
    page = 1
    while True:
        issues = github("GET", f"/issues?state=open&per_page=100&page={page}")
        for issue in issues:
            if (
                "pull_request" not in issue
                and issue["title"] == ISSUE_TITLE
                and ISSUE_MARKER in (issue["body"] or "")
            ):
                return issue["number"]
        if len(issues) < 100:
            return None
        page += 1


def report(candidate, statuses):
    pin, file_sha = read_pin()
    run_id = int(os.environ["GITHUB_RUN_ID"])
    if int(pin.get("run_id", 0)) > run_id:
        raise ValueError("Refusing to publish results from an older nightly run")

    run_url = (
        f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
        f"/actions/runs/{run_id}/attempts/{os.environ['GITHUB_RUN_ATTEMPT']}"
    )
    passed = all(
        statuses.get(name) == "success" for name in ("resolve", "cpu", "scheduler")
    )
    if passed:
        record = {
            "version": validate_version(candidate),
            "source_sha": os.environ["GITHUB_SHA"],
            "run_id": run_id,
            "run_url": run_url,
        }
        github(
            "PUT",
            f"/contents/{PIN_PATH}",
            {
                "branch": PIN_BRANCH,
                "sha": file_sha,
                "message": f"ci: pin verified vLLM CPU {candidate}",
                "content": base64.b64encode(
                    (json.dumps(record, indent=2) + "\n").encode()
                ).decode(),
            },
        )

    issue = tracking_issue()
    if passed:
        if issue is not None:
            github(
                "POST",
                f"/issues/{issue}/comments",
                {"body": f"Resolved: `{candidate}` passed all CPU tests.\n\n{run_url}"},
            )
            github("PATCH", f"/issues/{issue}", {"state": "closed"})
        return True

    body = (
        f"{ISSUE_MARKER}\n"
        f"Candidate: `{candidate or 'unresolved'}`\n\n"
        f"Last verified version: `{pin['version']}` (unchanged).\n\n"
        f"Source: `{os.environ['GITHUB_SHA']}`\n\n"
        f"Run and failure logs: {run_url}\n\n"
        "| Check | Result |\n| --- | --- |\n"
        + "\n".join(
            f"| {name} | {statuses.get(name, 'missing')} |"
            for name in ("resolve", "cpu", "scheduler")
        )
    )
    if issue is None:
        github("POST", "/issues", {"title": ISSUE_TITLE, "body": body})
    else:
        github("POST", f"/issues/{issue}/comments", {"body": body})
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    resolver = commands.add_parser("resolve")
    selection = resolver.add_mutually_exclusive_group()
    selection.add_argument("--version", default="")
    selection.add_argument("--latest", action="store_true")
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "resolve":
        version = resolve(args.version, args.latest)
        if output := os.environ.get("GITHUB_OUTPUT"):
            with Path(output).open("a") as file:
                file.write(f"version={version}\n")
        print(version)
        return 0
    return (
        0
        if report(
            os.environ["CANDIDATE_VERSION"],
            {
                "resolve": os.environ["RESOLVE_RESULT"],
                "cpu": os.environ["CPU_RESULT"],
                "scheduler": os.environ["SCHEDULER_RESULT"],
            },
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
