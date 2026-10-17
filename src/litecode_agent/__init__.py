"""
This file provides:

- Path settings for global config file & relative directories
- Version numbering
- Backwards-compatible re-exports of the protocols in `litecode_agent.protocols`
"""

__version__ = "0.1.0"

import os
from pathlib import Path

import dotenv
from platformdirs import user_config_dir

from litecode_agent.protocols import Agent, Environment, Model
from litecode_agent.utils.log import logger

package_dir = Path(__file__).resolve().parent


global_config_dir = Path(os.getenv("LITECODE_GLOBAL_CONFIG_DIR") or user_config_dir("lite-code-agent"))
global_config_dir.mkdir(parents=True, exist_ok=True)
global_config_file = Path(global_config_dir) / ".env"

dotenv.load_dotenv(dotenv_path=global_config_file)


__all__ = [
    "Agent",
    "Model",
    "Environment",
    "package_dir",
    "__version__",
    "global_config_file",
    "global_config_dir",
    "logger",
]
