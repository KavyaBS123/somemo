"""Load versioned prompt templates from the prompts directory."""
from __future__ import annotations

import re
from pathlib import Path

_INCLUDE = re.compile(r"\{\{>\s*([\w.-]+)\s*\}\}")
_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_HEADER = re.compile(r"^<!--.*?-->\s*", re.S)


class Prompts:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def raw(self, name: str) -> str:
        p = self.dir / f"{name}.md"
        if not p.exists():
            raise FileNotFoundError(f"prompt {name!r} not found in {self.dir}")
        return _HEADER.sub("", p.read_text(encoding="utf-8"), count=1)

    def render(self, name: str, **variables: object) -> str:
        text = self.raw(name)
        for _ in range(5):  # nested includes
            new = _INCLUDE.sub(lambda m: self.raw(m.group(1)).strip(), text)
            if new == text:
                break
            text = new

        def var(m: re.Match) -> str:
            key = m.group(1)
            if key not in variables:
                raise KeyError(f"prompt {name!r} needs variable {key!r}")
            return str(variables[key])
        return _VAR.sub(var, text).strip() + "\n"
