import logging
import re
import sys


_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(gsk_)[A-Za-z0-9]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(sb_publishable_|sb_secret_|eyJ)[A-Za-z0-9\-._]+"), "[REDACTED_TOKEN]"),
]


class RedactingFormatter(logging.Formatter):
    """Structured formatter that scrubs accidental tokens/API keys from logs."""

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        for pattern, replacement in _SECRET_PATTERNS:
            msg = pattern.sub(replacement, msg)
        return msg


def configure_logging(level_name: str = "INFO"):
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger("quizzai")
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            RedactingFormatter(
                fmt="%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        root.addHandler(handler)
    root.propagate = False
    return root
