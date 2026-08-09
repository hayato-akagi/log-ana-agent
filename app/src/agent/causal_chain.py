"""フェーズ1「連鎖構築」で組み立てる、ログ行どうしの因果グラフ。

全手法（no_method を除く）が共有する唯一の成果物。ノードは**実際にログから
抽出されたエラー行**に限り、辺は「この行が、あの行を引き起こした」という主張1本。
文言はモデルの言い換えではなくインデックスから引いた原文を持つ。

このモジュールが手法固有の構造（なぜなぜ連鎖／AND-OR論理木／大骨-小骨／ECF
チャート）を置き換えている。手法ごとに出力の形が違うと、DESIGN.md §5 の比較で
「どの手法が原因に届いたか」を同じ物差しで測れない。形は揃え、手法の違いは
**探し方の制約**（どこまで深く／どれだけ広く／何を否定してから進むか）に寄せる。

推測はここに入らない。ログに現れない事実（ファームウェア未適用など）や装置固有
情報・過去事例は、この連鎖を入力とするフェーズ2の推定側で扱う。
"""

from __future__ import annotations

from typing import Callable

from text_format import citation, clip


# 引用がインデックスに実在するか確かめ、当たれば正規化済みのログ行を返す。
# 返り値の raw_message はモデルの書き写しではなくインデックスの原文。
LineResolver = Callable[[str, int], dict | None]

VERDICTS = ("supported", "refuted")

_MESSAGE_CHARS = 200
# 1行の解釈は一言で足りる。長文は連鎖の構造を読ませるという目的を裏切る。
_MEANING_CHARS = 80


def _text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _key(node: dict) -> tuple[str, int]:
    return (node["source_file"], node["line_no"])


class CausalChain:
    """記録された辺の集合と、そこから引ける問い合わせ。

    辺は (cause, effect) の順序対。ノードは辺から導出され、独立には持たない
    ——「どのログ行を見たか」ではなく「どのログ行がどのログ行を引き起こしたと
    言えるか」だけが成果物だからである。
    """

    def __init__(self, resolve_line: LineResolver | None = None) -> None:
        self.links: list[dict] = []
        self._resolve_line = resolve_line

    # --- 記録 ---------------------------------------------------------------

    def _resolve(self, source_file: str, line_no: int) -> tuple[dict | None, str]:
        """引用を実在のログ行に解決する。resolver が無い場合（テストや、
        インデックスを持たない経路）は引用をそのまま信じる。"""
        if self._resolve_line is None:
            return {"source_file": source_file, "line_no": line_no}, ""
        row = self._resolve_line(source_file, line_no)
        if row is None:
            # ファイルは open_file で読み込まれた時点で初めてインデックスに載る。
            # 「行が無い」と「ファイルをまだ開いていない」は、モデルから見ると
            # 打つ手が違うので、両方を挙げて次の一手を示す。
            return None, (
                f"{source_file}:{line_no} は読み込み済みのログ行として見つかりません。"
                f"そのファイルをまだ open_file で開いていないか、その行番号が存在しません。"
                "実際にツールで観測した行の (source_file, line_no) をそのまま指定してください"
            )
        node = {"source_file": row["source_file"], "line_no": row["line_no"]}
        for field in ("timestamp", "level"):
            if row.get(field):
                node[field] = row[field]
        if row.get("raw_message"):
            node["message"] = clip(str(row["raw_message"]).strip(), _MESSAGE_CHARS)
        return node, ""

    def record(self, tool_input: dict) -> dict:
        cause_file = _text(tool_input.get("cause_file"))
        effect_file = _text(tool_input.get("effect_file"))
        cause_line = _as_int(tool_input.get("cause_line"))
        effect_line = _as_int(tool_input.get("effect_line"))
        reason = _text(tool_input.get("reason"))

        if not cause_file or cause_line is None or not effect_file or effect_line is None:
            return self._error(
                "record_link には cause_file・cause_line・effect_file・effect_line が必要です"
            )
        if not reason:
            return self._error(
                "reason（この行があの行を引き起こしたと言える根拠）を書いてください"
            )
        if (cause_file, cause_line) == (effect_file, effect_line):
            return self._error("同じ行を原因と結果の両方にはできません")

        verdict = (_text(tool_input.get("verdict")) or "supported").lower()
        if verdict not in VERDICTS:
            return self._error(f"verdict は {' | '.join(VERDICTS)} のいずれかにしてください")

        cause, error = self._resolve(cause_file, cause_line)
        if error:
            return self._error(error)
        effect, error = self._resolve(effect_file, effect_line)
        if error:
            return self._error(error)

        if verdict == "supported" and self._creates_cycle(_key(cause), _key(effect)):
            return self._error(
                f"{effect_file}:{effect_line} は既に {cause_file}:{cause_line} の原因側に繋がっています"
                "（因果が循環します）"
            )

        link = {"cause": cause, "effect": effect, "reason": reason, "verdict": verdict}
        category = _text(tool_input.get("category"))
        if category:
            link["category"] = category
        if tool_input.get("inferred"):
            # 調査の中で1本ずつ確かめたのではなく、観測行をまとめて見て推定した辺。
            # 読み手が両者を取り違えないよう、図と一覧で区別する。
            link["inferred"] = True

        existing = self._find(_key(cause), _key(effect))
        if existing is not None:
            self.links[self.links.index(existing)] = link
        else:
            self.links.append(link)

        return {
            "recorded": True,
            "links": len(self.links),
            "message": (
                f"{cause_file}:{cause_line} → {effect_file}:{effect_line} を {verdict} として記録しました。"
                + (
                    f"次は {cause_file}:{cause_line} の原因になった行を探してください。"
                    if verdict == "supported"
                    else "否定した枝は深掘りしません。別の候補を当たってください。"
                )
            ),
        }

    def _error(self, message: str) -> dict:
        return {"error": message, "recorded": False, "links_so_far": len(self.links)}

    def _find(self, cause_key: tuple, effect_key: tuple) -> dict | None:
        for link in self.links:
            if (_key(link["cause"]), _key(link["effect"])) == (cause_key, effect_key):
                return link
        return None

    # --- 問い合わせ ---------------------------------------------------------

    def supported(self) -> list[dict]:
        return [link for link in self.links if link["verdict"] == "supported"]

    def refuted(self) -> list[dict]:
        return [link for link in self.links if link["verdict"] == "refuted"]

    def _causes_of(self, effect_key: tuple) -> list[dict]:
        return [link for link in self.supported() if _key(link["effect"]) == effect_key]

    def _creates_cycle(self, cause_key: tuple, effect_key: tuple) -> bool:
        """cause → effect を足すと輪が閉じるか。

        辺は原因側から結果側へ向く。effect が既に cause の（間接的な）原因側に
        いるなら、その上でさらに cause → effect を足すと辿り続けられてしまう。
        """
        seen: set[tuple] = set()

        def reaches(node_key: tuple, target: tuple) -> bool:
            if node_key == target:
                return True
            if node_key in seen:
                return False
            seen.add(node_key)
            return any(reaches(_key(link["cause"]), target) for link in self._causes_of(node_key))

        return reaches(cause_key, effect_key)

    def nodes(self) -> list[dict]:
        """辺に現れるログ行。時刻順（不明は末尾）で、同じ行は1つに畳む。"""
        found: dict[tuple, dict] = {}
        for link in self.links:
            for node in (link["effect"], link["cause"]):
                found.setdefault(_key(node), node)
        return sorted(found.values(), key=lambda node: (node.get("timestamp") or "~", node["line_no"]))

    def depth(self) -> int:
        """最長の因果経路の段数（ノード数）。"""
        memo: dict[tuple, int] = {}

        def depth_of(node_key: tuple) -> int:
            if node_key in memo:
                return memo[node_key]
            memo[node_key] = 1  # 手で壊された循環に対する保険
            memo[node_key] = 1 + max(
                (depth_of(_key(link["cause"])) for link in self._causes_of(node_key)), default=0
            )
            return memo[node_key]

        return max((depth_of(_key(node)) for node in self.nodes()), default=0)

    def deepest_path(self) -> list[dict]:
        """結果側から原因側へ辿れる最長の経路。連鎖の現時点での到達点。"""
        best: list[dict] = []

        def walk(node: dict, path: list[dict]) -> None:
            nonlocal best
            causes = self._causes_of(_key(node))
            if not causes:
                if len(path) > len(best):
                    best = path
                return
            for link in causes:
                walk(link["cause"], [*path, link["cause"]])

        for node in self.nodes():
            # 結果側にしか現れないノード＝症状側の端点。そこから遡る。
            if not any(_key(link["cause"]) == _key(node) for link in self.supported()):
                walk(node, [node])
        return best

    def components(self) -> set[str]:
        return {node["source_file"] for node in self.nodes()}

    def categories(self) -> list[str]:
        seen: list[str] = []
        for link in self.links:
            category = link.get("category")
            if category and category not in seen:
                seen.append(category)
        return seen

    def origin(self) -> dict | None:
        """最も原因側の端点。フェーズ2が根本原因を推定する起点になる。"""
        path = self.deepest_path()
        return path[-1] if path else None

    def node_keys(self) -> set[tuple]:
        return {_key(node) for node in self.nodes()}

    def annotate(self, meanings: dict[str, str]) -> int:
        """ログ行1行ずつの自然言語の解釈を、連鎖のノードに載せる。

        キーは `file:line`。ノードは辺の中に複製されて存在するため、同じ行の
        すべての出現に同じ解釈を書き込む。原文（`message`）は上書きしない——
        解釈はモデルの言葉、`message` はインデックスの原文であり、混ぜると
        どこまでが観測でどこからが解釈か分からなくなる。
        """
        annotated = 0
        for link in self.links:
            for node in (link["cause"], link["effect"]):
                meaning = _text(meanings.get(citation(node)))
                if meaning and node.get("meaning") != meaning:
                    node["meaning"] = clip(meaning, _MEANING_CHARS)
                    annotated += 1
        return annotated

    def snapshot(self) -> list[dict]:
        return [dict(link) for link in self.links]


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None
