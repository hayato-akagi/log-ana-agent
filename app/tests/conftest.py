from __future__ import annotations

import sys
from pathlib import Path


def _add_to_path(*relative: str) -> None:
    """テストから `src/` と `samples/` を直接 import できるようにする。

    ここで1度やれば全テストに効く。テスト本体で `sys.path.insert` を書き直す
    必要はない（書くと同じ行が何箇所にも増える）。
    """
    root = Path(__file__).resolve().parents[1]
    for name in relative:
        target = str(root / name)
        if target not in sys.path:
            sys.path.insert(0, target)


_add_to_path("src", "samples")
