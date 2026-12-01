from __future__ import annotations

from pathlib import Path

import pytest

from opensomem.config import Config
from opensomem.runtime import Runtime
from opensomem.workspace import Workspace

S1 = [{"speaker": "user", "text": "Let's plan the reading group for Mar 18 at Riverside Library."}]
S2 = [{"speaker": "user", "text": "Move the reading group to the Community Center, the library is under repair."}]


def make_ws(tmp_path: Path, sessions=((S1, "2026-03-05"), (S2, "2026-03-12")), **cfg_overrides) -> Workspace:
    cfg = Config()
    cfg.writer.llm.provider = cfg.reader.llm.provider = "scripted"
    for k, v in cfg_overrides.items():
        obj = cfg
        *parts, last = k.split(".")
        for p in parts:
            obj = getattr(obj, p)
        setattr(obj, last, v)
    ws = Workspace.init(tmp_path / "mem", cfg, write_config=False)
    rt = Runtime(ws)
    for msgs, date in sessions:
        rt.ingest_source(msgs, date)
    return ws


@pytest.fixture
def ws(tmp_path):
    return make_ws(tmp_path)


VALID_EVENTS = """# Events

## Reading group

The reading group meets on March 18[^e1] at the Community Center.[^e2] ^4a8b10cd

See also [the venue](places.md#^7c91e2ab).[^e3] ^1b2c3d4e

[^e1]: Time: 2026-03-18; Sources: D1:1, D2:1
[^e2]: Time: 2026-03-12; Sources: D2:1
[^e3]: Sources: D2:1
"""

VALID_PLACES = """# Places

Community Center hosts events while Riverside Library is under repair.[^e1] ^7c91e2ab

[^e1]: Time: 2026-03; Sources: D2:1
"""
