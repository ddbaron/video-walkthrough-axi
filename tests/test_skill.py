import subprocess
import sys
from pathlib import Path


def test_packaged_skill_cli_usage_is_current():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "scripts.sync_skill"], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
