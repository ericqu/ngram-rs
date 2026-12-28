"""Run the plugin test-suite against several Python polars releases.

The plugin wheel is built once (see `make polars_compat`) and installed, together
with one specific polars release, into a throw-away uv environment per version.
The results are printed and, with --readme, written into the README between the
`<!-- polars-compat:start -->` / `<!-- polars-compat:end -->` markers.

By default the versions tested are: the minimum declared in pyproject.toml, plus
the latest patch of every minor release from that minimum up to the newest one
on PyPI. Use --versions to test an explicit list, --pre to add the newest
pre-release when it is newer than the latest stable release.

Must be run from the repository root (the tests read files relative to it).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLUGIN_DIR = Path("ngram_polars")
TESTS_DIR = PLUGIN_DIR / "tests"
START, END = "<!-- polars-compat:start -->", "<!-- polars-compat:end -->"


def parse_version(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def declared_minimum() -> str:
    text = (PLUGIN_DIR / "pyproject.toml").read_text()
    m = re.search(r'"polars\s*>=\s*([0-9.]+)', text)
    if not m:
        sys.exit("No 'polars>=X' dependency found in ngram_polars/pyproject.toml")
    return m.group(1)


def crate_versions() -> tuple[str, str]:
    workspace = Path("Cargo.toml").read_text()
    plugin = (PLUGIN_DIR / "Cargo.toml").read_text()
    pkg = re.search(r'\[workspace\.package\][^\[]*?version\s*=\s*"([^"]+)"', workspace, re.S)
    pol = re.search(r'^polars\s*=\s*\{[^}]*version\s*=\s*"([^"]+)"', plugin, re.M)
    return (pkg.group(1) if pkg else "?", pol.group(1) if pol else "?")


def pypi_versions(minimum: str, include_pre: bool) -> list[str]:
    with urllib.request.urlopen("https://pypi.org/pypi/polars/json", timeout=30) as r:
        releases = json.load(r)["releases"]
    floor = parse_version(minimum)
    stable: dict[tuple[int, int], tuple[int, ...]] = {}
    pre: list[str] = []
    for v, files in releases.items():
        if not files or all(f.get("yanked") for f in files):
            continue
        if re.search(r"[a-z]", v):
            pre.append(v)
            continue
        p = parse_version(v)
        if p >= floor and p > stable.get(p[:2], ()):
            stable[p[:2]] = p
    chosen = {".".join(map(str, p)) for p in stable.values()} | {minimum}
    if include_pre and pre and stable:
        newest_pre = max(pre, key=lambda v: (parse_version(v), v))
        if parse_version(newest_pre) > max(stable.values()):
            chosen.add(newest_pre)
    return sorted(chosen, key=lambda v: (parse_version(v), v), reverse=True)


# The abi3 wheel is tagged cp310 but runs on any later Python. Recent polars releases
# no longer support 3.10, so test on a version that all the tested polars support.
ABI3_TEST_PYTHON = "3.12"


def find_wheel(wheel_dir: Path) -> tuple[Path, str]:
    wheels = sorted(wheel_dir.glob("ngram_polars-*.whl"))
    if len(wheels) != 1:
        sys.exit(f"Expected exactly one plugin wheel in {wheel_dir}, found {len(wheels)}")
    if "-abi3-" in wheels[0].name:
        return wheels[0].resolve(), ABI3_TEST_PYTHON
    m = re.search(r"-cp(\d)(\d+)-", wheels[0].name)
    if not m:
        sys.exit(f"Cannot read the Python version from {wheels[0].name}")
    return wheels[0].resolve(), f"{m.group(1)}.{m.group(2)}"


def run_one(polars_version: str, wheel: Path, python: str) -> tuple[bool, str]:
    cmd = [
        "uv", "run", "--isolated", "--no-project", "--quiet",
        "--python", python,
        "--with", str(wheel),
        "--with", f"polars=={polars_version}",
        "--with", "pytest", "--with", "hypothesis",
        "python", "-m", "pytest", str(TESTS_DIR), "-q", "-p", "no:cacheprovider",
    ]
    # PYTHONSAFEPATH keeps the repository root off sys.path, so the installed
    # wheel is what gets imported (not the source tree / a `maturin develop` build).
    env = {**os.environ, "PYTHONSAFEPATH": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = [ln for ln in (proc.stdout + proc.stderr).splitlines() if ln.strip()]
    summary = next((ln.strip("= ") for ln in reversed(lines) if re.search(r"\d+ (passed|failed|error)", ln)), "")
    if proc.returncode == 0:
        return True, summary
    error = next((ln[2:].strip() for ln in lines if ln.startswith("E ")), "")
    error = error or next((ln.strip() for ln in lines if "error" in ln.lower()), lines[-1] if lines else "")
    detail = "; ".join(x for x in (summary, error) if x)
    return False, detail[:200].replace("|", "\\|")


def render(results: list[tuple[str, bool, str]]) -> str:
    """README text: only the versions that work (failures are shown on the terminal)."""
    plugin_version, _ = crate_versions()
    working = [v for v, ok, _ in results if ok]
    if not working:
        text = f"ngram_polars {plugin_version} was not found working with any tested Python polars version."
    elif len(working) == len(results):
        text = (
            f"ngram_polars {plugin_version} works with Python polars "
            f"{working[-1]} to {working[0]} (tested: {', '.join(working)})."
        )
    else:
        text = f"ngram_polars {plugin_version} works with Python polars {', '.join(working)}."
    return f"{START}\n{text}\n{END}"


def update_readme(readme: Path, block: str) -> None:
    text = readme.read_text()
    if START not in text or END not in text:
        sys.exit(f"Markers {START} / {END} not found in {readme}")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + block + tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wheel-dir", type=Path, required=True, help="directory holding the built plugin wheel")
    ap.add_argument("--versions", nargs="+", help="explicit polars versions to test (default: from PyPI)")
    ap.add_argument("--pre", action="store_true", help="also test the newest polars pre-release")
    ap.add_argument("--jobs", type=int, default=4, help="number of versions tested at the same time")
    ap.add_argument("--readme", type=Path, help="README to update between the polars-compat markers")
    args = ap.parse_args()

    if not TESTS_DIR.is_dir():
        sys.exit("Run this from the repository root.")

    wheel, python = find_wheel(args.wheel_dir)
    minimum = declared_minimum()
    versions = args.versions or pypi_versions(minimum, args.pre)
    print(f"Testing {wheel.name} on Python {python} against polars: {' '.join(versions)}")

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runs = pool.map(lambda v: run_one(v, wheel, python), versions)
        for v, (ok, detail) in zip(versions, runs):
            print(f"  polars {v:<12} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
            results.append((v, ok, detail))

    system = {"Darwin": "macOS"}.get(platform.system(), platform.system())
    print(f"\nTested on Python {python}, {system} {platform.machine()}, {dt.date.today().isoformat()}; "
          f"polars crate {crate_versions()[1]}; declared minimum polars>={minimum}")
    block = render(results)
    print("\n" + block)
    if args.readme:
        update_readme(args.readme, block)
        print(f"\nUpdated {args.readme}")
    if not all(ok for _, ok, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
