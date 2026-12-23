"""Every download is pinned, so a loosened version fails here and not on someone's machine."""

import re
from pathlib import Path

import pytest

from nuc_assistant import stt

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["requirements.txt", "requirements-dev.txt", "constraints.txt"])
def test_python_packages_have_exact_versions(name):
    lines = [line.split("#")[0].strip() for line in (REPO / name).read_text().splitlines()]
    loose = [line for line in lines if line and not re.fullmatch(r"[\w.-]+==[\w.]+", line)]
    assert loose == []


def test_setup_downloads_only_through_the_checksum():
    script = (REPO / "setup.sh").read_text()
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))
    # The one curl allowed to reach the internet is the one inside fetch()
    outside_fetch = re.sub(r"^fetch\(\) \{.*?^\}", "", code, count=1, flags=re.M | re.S)
    assert outside_fetch != code
    commands = re.findall(r"\b(?:curl|wget)\b(?:[^\n]*\\\n)*[^\n]*", outside_fetch.replace("    curl git", ""))
    assert [c for c in commands if "http://localhost:" not in c] == []
    assert not re.search(r"/(?:resolve|raw)/(?:main|master)/|/releases/latest", code)


def test_whisper_versions_are_commits():
    assert all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in stt.REVISIONS.values())
