import sys


def utf8_console():
    """Print UTF-8 (emoji, degree signs) even when output goes to a pipe, a log file or Git Bash."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
