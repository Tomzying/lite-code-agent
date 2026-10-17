from importlib.util import find_spec
from typing import Any

import typer


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    if find_spec("datasets") is None:
        raise typer.BadParameter('SWE-bench requires datasets. Install it with: pip install "lite-code-agent[benchmarks]"')
    from datasets import load_dataset as load

    return load(*args, **kwargs)
