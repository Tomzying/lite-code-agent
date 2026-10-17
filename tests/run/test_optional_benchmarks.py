import subprocess
import sys
from importlib.util import find_spec

import pytest


@pytest.mark.parametrize(("command",), [("swebench",), ("swebench-single",)])  # noqa: PT006
def test_benchmark_help_does_not_import_datasets(command):
    process = subprocess.run(
        [sys.executable, "-c",
         "import sys; from litecode_agent.run.utilities.litecode_extra import main; "
         f"sys.argv = ['litecode-extra', {command!r}, '--help']; "
         "\ntry: main()\nexcept SystemExit as e: assert e.code == 0\n"
         "assert 'datasets' not in sys.modules"],
        capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "--subset" in process.stdout


@pytest.mark.skipif(find_spec("datasets") is not None, reason="Requires installation without the benchmarks extra")
@pytest.mark.parametrize(("command",), [("swebench",), ("swebench-single",)])  # noqa: PT006
def test_missing_dataset_dependency_has_installation_hint(command, tmp_path):
    process = subprocess.run(
        [sys.executable, "-m", "litecode_agent.run.utilities.litecode_extra", command, "--subset", "unused"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 2
    assert "lite-code-agent[benchmarks]" in process.stdout + process.stderr
    assert "Traceback" not in process.stdout + process.stderr
