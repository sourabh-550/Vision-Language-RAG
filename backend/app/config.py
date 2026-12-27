"""
config.py
---------
Loads environment variables from backend/.env so the rest of the application
can read them.

Nothing is checked at import time. A missing value only raises an error when
the feature that needs it actually runs (see ``require``).
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from backend/ (one directory up from backend/app/)
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


class MissingConfigError(RuntimeError):
    """Raised when a required setting is not present in backend/.env."""


def require(name: str) -> str:
    """Return the value of setting *name*, or raise a clear error if it is unset.

    Args:
        name (str): Name of the environment variable, e.g. ``"JINA_API_KEY"``.

    Returns:
        str: The setting's value (surrounding whitespace removed).

    Raises:
        MissingConfigError: If the setting is missing or empty. The message
            names the setting and the file to put it in, never any values.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingConfigError(
            f"{name} is not set.\n"
            f"Please add it to: {_ENV_PATH}\n"
            "  See backend/.env.example for the expected format."
        )
    return value


def get_int(name: str, default: int) -> int:
    """Return setting *name* as a whole number, or *default* if it is unset.

    Args:
        name (str): Name of the environment variable, e.g. ``"JINA_TPM_LIMIT"``.
        default (int): Value used when the setting is missing or empty.

    Returns:
        int: The setting's value, or *default*.

    Raises:
        MissingConfigError: If the setting is present but not a whole number.
            The message names the setting, never its value.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise MissingConfigError(
            f"{name} must be a whole number.\n"
            f"Please fix it in: {_ENV_PATH}"
        ) from None


def get_path(name: str, default: Path) -> Path:
    """Return setting *name* as a path, or *default* if it is unset.

    ``~`` and environment variables such as ``%LOCALAPPDATA%`` are filled in, so
    a file can live outside the project folder (e.g. outside OneDrive).
    """
    value = os.environ.get(name, "").strip()
    return Path(os.path.expandvars(os.path.expanduser(value))) if value else default


def get_flag(name: str, default: bool) -> bool:
    """Return setting *name* as on/off (1, true, yes, on = on), or *default* if it is unset."""
    value = os.environ.get(name, "").strip().lower()
    return value in ("1", "true", "yes", "on") if value else default


def print_utf8() -> None:
    """Let command-line tools print any character.

    On Windows, output sent to a file or a pipe uses an old code page that has no
    ">=" sign, rupee sign or curly quotes, and print() would stop the program.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
