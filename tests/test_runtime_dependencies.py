"""Translating must work for someone who installed only the runtime dependencies."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

TRAINING_ONLY = ["torch", "transformers", "sacrebleu", "pyarrow"]


def test_translating_imports_nothing_from_the_training_stack():
    # A module set to None raises ImportError on import, as if it were not installed.
    blocked = "".join(f"sys.modules['{name}'] = None\n" for name in TRAINING_ONLY)
    code = "import sys\n" + blocked + "import envi.__main__, envi.translate_cli, envi.translate\n"
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_base_install_is_only_what_translating_needs():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    base = {re.match(r"[\w-]+", line).group() for line in project["dependencies"]}
    assert base == {"ctranslate2", "sentencepiece"}
    assert {"torch", "transformers"} <= {
        re.match(r"[\w-]+", line).group() for line in project["optional-dependencies"]["train"]
    }
