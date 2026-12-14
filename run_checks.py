from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main() -> int:
    # Sample: Run unit tests for xeditai-ctx and check optional ruff/mypy tools. Return 0 on pass.
    test_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(ROOT / "xeditai-ctx" / "tests"),
        "-v",
    ]
    res = subprocess.run(test_cmd, check=False)
    if res.returncode != 0:
        return res.returncode

    for tool, args in (
        ("ruff", ["check", str(ROOT / "xeditai-ctx")]),
        (
            "mypy",
            [
                "--config-file",
                str(ROOT / "xeditai-ctx" / "pyproject.toml"),
                str(ROOT / "xeditai-ctx" / "src"),
            ],
        ),
    ):
        probe = subprocess.run([sys.executable, "-m", tool, "--version"], capture_output=True, check=False)
        if probe.returncode == 0:
            lint = subprocess.run([sys.executable, "-m", tool, *args], check=False)
            if lint.returncode != 0:
                return lint.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
