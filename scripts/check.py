"""Everything that must pass before a merge: uv run scripts/check.py"""

import subprocess
import sys

for command in ("ruff check", "ruff format --check", "pytest -q"):
    print(f"$ {command}", flush=True)
    if code := subprocess.run([sys.executable, "-m", *command.split()]).returncode:
        sys.exit(code)
