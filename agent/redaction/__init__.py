"""Redaction topic modules that outgrew ``agent/redact.py``.

``agent/redact.py`` stays the public entry point (``redact_sensitive_text`` and friends); its
older flat ``agent/redact_*.py`` siblings stay until touched. New redaction topics live here:

- ``exact_stream``: masks registered exact secret values (vault, secret sources, the sudo
  password) in output as it streams, before any output cap can cut a value in two.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
