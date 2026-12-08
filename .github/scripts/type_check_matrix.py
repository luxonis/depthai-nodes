"""Resolve the supported version boundaries used by the Pyright CI jobs."""

import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def minimum_version(specifiers: SpecifierSet) -> Version:
    bounds = [
        Version(specifier.version)
        for specifier in specifiers
        if specifier.operator in {">=", "~=", "=="} and "*" not in specifier.version
    ]
    if not bounds or max(bounds) not in specifiers:
        raise ValueError(f"Cannot determine an inclusive minimum from {specifiers}")
    return max(bounds)


def build_matrix(root: Path, releases: dict) -> dict[str, list[str]]:
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    python_specifiers = SpecifierSet(project["requires-python"])
    minimum_python = minimum_version(python_specifiers)
    default_python = Version((root / ".python-version").read_text().strip())
    if default_python not in python_specifiers:
        raise ValueError("Default Python does not satisfy requires-python")

    requirements = [
        Requirement(line.split(" #", 1)[0].strip())
        for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    (depthai,) = [req for req in requirements if req.name.lower() == "depthai"]
    minimum_depthai = minimum_version(depthai.specifier)
    stable_releases = [
        Version(version)
        for version, files in releases.items()
        if not Version(version).is_prerelease
        and not Version(version).is_devrelease
        and Version(version) in depthai.specifier
        and any(not file.get("yanked", False) for file in files)
    ]
    if minimum_depthai not in stable_releases:
        raise ValueError("Minimum DepthAI has no non-yanked stable distribution")
    latest_depthai = max(stable_releases)
    return {
        "python": list(dict.fromkeys(map(str, (minimum_python, default_python)))),
        "depthai": list(dict.fromkeys(map(str, (minimum_depthai, latest_depthai)))),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    with urlopen("https://pypi.org/pypi/depthai/json", timeout=30) as response:
        releases = json.load(response)["releases"]
    matrix = build_matrix(root, releases)
    serialized = json.dumps(matrix)
    print(serialized)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"matrix={serialized}\n")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(
                "Pyright versions resolved for this run:\n\n"
                f"- Python: {', '.join(matrix['python'])}\n"
                f"- DepthAI: {', '.join(matrix['depthai'])}\n"
            )


if __name__ == "__main__":
    main()
