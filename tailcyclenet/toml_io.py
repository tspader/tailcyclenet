"""`write_toml`: the one writer behind every config, session, calibration and provenance file.

`toml` 0.10 emits a string holding a backslash before an `x` as invalid TOML, so a Windows path like
`D:\\xenopus` made a run folder `tomllib` refused to read back. A JSON string is also a TOML basic
string, so strings are written as JSON. The file is UTF-8 because TOML is; the locale's encoding
is not, on Windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import toml


class _Encoder(toml.TomlEncoder):
    """`toml`'s own encoder with the string escaping replaced."""

    def __init__(self, *args, **kwargs):
        """Write `str` values as JSON; a type `toml` has no rule for still goes through `toml`."""
        super().__init__(*args, **kwargs)
        shipped = self.dump_funcs[str]
        self.dump_funcs[str] = lambda v: (json.dumps(v, ensure_ascii=False) if isinstance(v, str)
                                          else shipped(v))


def write_toml(path: Path, doc: dict) -> None:
    """Write `doc` to `path`, replacing it."""
    Path(path).write_text(toml.dumps(doc, encoder=_Encoder(type(doc))), encoding='utf-8')
