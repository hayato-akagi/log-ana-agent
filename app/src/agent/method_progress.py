"""フェーズ1で手法が課す制約。成果物そのものは `causal_chain.CausalChain`。

以前はここに手法ごとの出力構造（なぜなぜ連鎖／AND-OR論理木／大骨-小骨のカテゴリ木
／ECFチャート）が4つ並んでいた。形が手法ごとに違うと、DESIGN.md §5 の比較で
「どの手法が原因に届いたか」を同じ物差しで測れない。いまは成果物（データ）を1つ
（ログ行どうしの因果グラフ、`causal_chain.CausalChain`）に揃え、手法の違いは
**探し方への制約**だけにしてある：

画面上の描画（`ui/causal_chain_diagram.py`）は、この共通データを手法ごとに
描き分けている（5whys=単一連鎖／fault_tree=OR分岐／fishbone=カテゴリの骨／
ecfc=コンポーネントレーン）。§5 の比較指標はここではなく `causal_chain` /
`method_progress` のデータから機械的に出すので、描画を描き分けても比較の
物差しは崩れない——崩れるのはデータの形を手法ごとに変えたときだけ。

| 手法 | 何を要求するか |
|---|---|
| `5whys` | 深さ。単一の連鎖を遡り続ける |
| `fault_tree` | 否定。対立候補を証拠で refuted にしてから進む |
| `fishbone` | 幅。複数の要因カテゴリに当たる |
| `ecfc` | 横断。複数コンポーネントに跨って繋ぐ |
| `no_method` | 何も要求しない（比較実験の対照群） |

対照群に足場を与えると比較が歪むため、`no_method` だけは記録ツール自体を持たない。
"""

from __future__ import annotations

from agent.causal_chain import CausalChain, LineResolver
from text_format import citation


RECORD_TOOL_NAME = "record_link"
RECORD_TOOL_DESCRIPTION = (
    "ログ行どうしの因果を1本記録する。tool_input: "
    '{"cause_file": string, "cause_line": int, "effect_file": string, "effect_line": int, '
    '"reason": そう言える根拠, "verdict": "supported" | "refuted"（既定 supported）, '
    '"category": 要因カテゴリ（任意）}。'
    "cause と effect はどちらも、ツールで実際に観測したログ行を (source_file, line_no) で指すこと。"
    "インデックスに無い行を指定すると却下される。"
)

# 手法をまたいで共有する差し戻し文と次の一手。同じ要求を手法ごとに書き写していると、
# 片方だけ言い方を変えたときに「同じ状況なのに手法によって指示が違う」状態になる。
_RECORD_THEN_FINISH = f"{RECORD_TOOL_NAME} で記録してから終了してください。調査を継続します"
_EXTEND_AND_RECORD = f"連鎖をさらに原因側へ伸ばし、{RECORD_TOOL_NAME} で記録する"
_CROSS_COMPONENT_ACTION = (
    "correlate や query_window で他コンポーネントの同時間帯を突き合わせ、"
    f"跨いだ因果を {RECORD_TOOL_NAME} で繋ぐ"
)


def _depth_shortfall(depth: int, min_depth: int) -> str:
    """連鎖の段数が足りないときの差し戻し。fault_tree と ecfc が同じ要求をする。"""
    return f"連鎖がまだ{depth}段です（最低{min_depth}段）。{_RECORD_THEN_FINISH}"


class MethodProgress:
    """手法1つぶんのフェーズ1の状態。連鎖本体は `self.chain`。"""

    method_id = "no_method"
    # 対照群は記録ツールを持たない。持たせると「手順の足場」を与えたことになり、
    # 手法ありとの比較が成立しなくなる。
    has_record_tool = False
    # 進捗ヒントは毎ターンの観察結果に相乗りするため、最悪ケースの実測値を申告する。
    # 過小申告すると観察結果の枠が黙って削られる。
    hint_char_budget = 0
    # 図に描くのは連鎖を組んだ手法だけ。
    renders_diagram = False
    # フェーズ2の finish に conditions（イベントを成立させていた状態・前提）を
    # 求めるかどうか。ログに現れない事実を扱えるのはフェーズ2だけなので、
    # ここで求めるのは条件を明示的に要求する手法（ECFC）だけに絞る。
    wants_conditions = False

    def __init__(self, resolve_line: LineResolver | None = None) -> None:
        self.chain = CausalChain(resolve_line)
        # 調査中に実際に観測できたエラー・警告行。「まだ遡れる先があるか」を
        # 判定する材料で、ループが毎ターン最新のものを渡す。
        self.observed_rows: list[dict] = []

    def note_observed_rows(self, rows: list[dict]) -> None:
        self.observed_rows = rows

    def unexplored_earlier_rows(self) -> list[dict]:
        """いまの起点より前に出ていて、まだ連鎖に入っていない異常行。

        「これ以上原因側に遡れない」という主張を裏取りするための材料。1件でも
        残っているなら、まだ因果を確認する余地がある。時刻が不明な行は前後の
        判断ができないので候補にしない（憶測で「まだ遡れる」と言わせない）。
        """
        origin = self.chain.origin()
        if origin is None:
            return []
        origin_time = str(origin.get("timestamp") or "")
        if not origin_time:
            return []
        known = self.chain.node_keys()
        earlier = [
            row
            for row in self.observed_rows
            if (row["source_file"], row["line_no"]) not in known
            and str(row.get("timestamp") or "") != ""
            and str(row["timestamp"]) < origin_time
        ]
        return sorted(earlier, key=lambda row: str(row["timestamp"]), reverse=True)

    # --- ループへの配線 -----------------------------------------------------

    @property
    def record_tool_name(self) -> str | None:
        return RECORD_TOOL_NAME if self.has_record_tool else None

    def tool_names(self) -> list[str]:
        return [RECORD_TOOL_NAME] if self.has_record_tool else []

    def catalog_line(self) -> str:
        return f'- "{RECORD_TOOL_NAME}": {RECORD_TOOL_DESCRIPTION}' if self.has_record_tool else ""

    def instructions(self) -> str:
        if not self.has_record_tool:
            return ""
        return (
            f"エラー行どうしの因果が1本見えるたびに {RECORD_TOOL_NAME} で記録すること。"
            "連鎖はこれ以上遡れなくなるまで伸ばす。"
            "各観察結果には method_progress として現在の進捗が添えられる。それを見て次の一手を決めること。"
            "必要な記録が揃っていない間、連鎖構築は終了できない。"
        )

    def record(self, tool_input: dict) -> dict:
        if not self.has_record_tool:
            return {"error": "この手法には進捗記録ツールがありません"}
        return self.chain.record(tool_input)

    # --- 手法ごとの要求 -----------------------------------------------------

    def check_ready(self) -> tuple[bool, str]:
        """(ok, reason)。ステップ予算が残っている間だけ参照される。"""
        return True, ""

    def hint(self) -> dict | None:
        return None

    def _base_hint(self) -> dict:
        return {
            "method": self.method_id,
            "links": len(self.chain.links),
            "depth": self.chain.depth(),
        }

    # --- 成果物 -------------------------------------------------------------

    def provisional_conclusion(self) -> str | None:
        """連鎖の現時点での起点。フェーズ2に渡らなかった場合の暫定的な答え。"""
        origin = self.chain.origin()
        if origin is None:
            return None
        message = origin.get("message") or citation(origin)
        return f"{message}（{citation(origin)}）"

    def origin_reading(self) -> tuple[str, str] | None:
        """連鎖の起点の「言葉にした意味」と出典。

        LLM抜きの経路が最善の推定として出せる、いちばん確からしいもの。連鎖を
        遡り切った先の行に、`explain_nodes` が付けた自然言語の解釈が載っていれば
        それを使う（無ければ原文）。
        """
        origin = self.chain.origin()
        if origin is None:
            return None
        cite = citation(origin)
        reading = str(origin.get("meaning") or "").strip() or str(origin.get("message") or "").strip()
        return (reading or cite), cite

    def snapshot(self) -> dict:
        return {
            "method_id": self.method_id,
            "record_tool": self.record_tool_name,
            "records": len(self.chain.links),
            "detail": self.chain.snapshot(),
        }


class WhyChainMethod(MethodProgress):
    """5 Whys：深さ。**因果が確認できなくなるまで**1本の連鎖を遡る。

    終了条件は段数ではない。段数で切ると、その数に届いた瞬間にモデルが
    `end_chain` を出して探索をやめる（実機で depth=5 で停止）。ここで見るのは
    「まだ遡れる先が残っているか」という証拠：起点より前に出ていて、まだ連鎖に
    入っていない異常行が1件でもあるなら、因果を確認する余地が残っている。
    残っていなければ、そこが**その調査で到達できた限界**として受理する。

    却下は無制限にはしない。同じ候補を示しても繋がらないことはあり得るので、
    `max_rejections` 回まで（それ以上は却下だけでステップ予算を食い潰す）。
    """

    method_id = "5whys"
    has_record_tool = True
    renders_diagram = True
    min_depth = 2  # 辺1本。連鎖と呼べる最小限の形
    hint_char_budget = 520
    # 未接続の先行行を示して差し戻す回数の上限。
    max_rejections = 3
    # 差し戻しで名指しする候補の件数。多いと観察結果の枠を圧迫する。
    max_candidates_shown = 3

    def __init__(self, resolve_line: LineResolver | None = None) -> None:
        super().__init__(resolve_line)
        self.rejections = 0

    def _candidate_lines(self) -> list[str]:
        return [
            f"{citation(row)}"
            f"（{row.get('timestamp') or '時刻不明'} "
            f"{str(row.get('level', '')).upper()}）"
            for row in self.unexplored_earlier_rows()[: self.max_candidates_shown]
        ]

    def check_ready(self) -> tuple[bool, str]:
        depth = self.chain.depth()
        if depth < self.min_depth:
            return False, (
                "因果がまだ1本も記録されていません。"
                "観測された症状の行と、それを引き起こした行を "
                f"{RECORD_TOOL_NAME} で繋いでください。調査を継続します"
            )

        candidates = self._candidate_lines()
        if candidates and self.rejections < self.max_rejections:
            self.rejections += 1
            origin = self.chain.origin()
            return False, (
                f"いまの起点 {citation(origin)} より前に、"
                f"まだ連鎖に入っていない異常行が残っています: {' / '.join(candidates)}。"
                "これらが起点の原因になっていないかを確認してください。"
                f"因果が言えるなら {RECORD_TOOL_NAME} で繋ぎ、言えないなら別の候補を当たってください。"
                "調査を継続します"
            )
        return True, ""

    def hint(self) -> dict:
        origin = self.chain.origin()
        hint = self._base_hint()
        if origin is None:
            hint["next_action"] = (
                "観測された症状の行と、それを引き起こした行を突き止めて "
                f"{RECORD_TOOL_NAME} で繋ぐ"
            )
            return hint

        hint["deepest_so_far"] = citation(origin)
        candidates = self._candidate_lines()
        if candidates:
            # 「まだ遡れる」と言うだけでは弱いモデルは動けない。どの行を見れば
            # よいかまで名指しする。
            hint["unexplored_earlier_lines"] = candidates
            hint["next_action"] = (
                f"{candidates[0]} が {citation(origin)} の"
                f"原因になっていないか確かめ、言えるなら {RECORD_TOOL_NAME} で繋ぐ"
            )
        else:
            hint["next_action"] = (
                f"{citation(origin)} より前の異常行は出揃っている。"
                "さらに原因側の行が無いか探し、無ければ end_chain で連鎖構築を終える"
            )
        return hint


class FaultTreeMethod(MethodProgress):
    """FTA：否定。対立候補を証拠で切り捨てた記録を残しながら進む。"""

    method_id = "fault_tree"
    has_record_tool = True
    renders_diagram = True
    min_depth = 3
    min_refuted = 1
    hint_char_budget = 460

    def check_ready(self) -> tuple[bool, str]:
        depth = self.chain.depth()
        if depth < self.min_depth:
            return False, _depth_shortfall(depth, self.min_depth)
        if len(self.chain.refuted()) < self.min_refuted:
            return False, (
                "証拠により否定（refuted）した候補が1つもありません。"
                "対立する候補を排除した根拠を残すことはフォールトツリー分析の要件です。"
                f'verdict="refuted" で {RECORD_TOOL_NAME} に記録してから終了してください。調査を継続します'
            )
        return True, ""

    def hint(self) -> dict:
        hint = self._base_hint()
        hint["refuted"] = len(self.chain.refuted())
        origin = self.chain.origin()
        if self.chain.depth() < self.min_depth:
            hint["next_action"] = _EXTEND_AND_RECORD
        elif not self.chain.refuted():
            hint["next_action"] = (
                "同じ結果を説明しうる別の候補行を1つ選び、証拠で否定して "
                f'verdict="refuted" で {RECORD_TOOL_NAME} に記録する'
            )
        else:
            hint["next_action"] = "残る候補が無いことを確かめて連鎖構築を終える"
        if origin is not None:
            hint["deepest_so_far"] = f"{origin['source_file']}:{origin['line_no']}"
        return hint


class FishboneMethod(MethodProgress):
    """フィッシュボーン：幅。複数の要因カテゴリに当たってから絞る。"""

    method_id = "fishbone"
    has_record_tool = True
    renders_diagram = True
    min_categories = 3
    hint_char_budget = 480

    def check_ready(self) -> tuple[bool, str]:
        categories = self.chain.categories()
        if len(categories) < self.min_categories:
            return False, (
                f"検討した要因カテゴリが{len(categories)}件しかありません（最低{self.min_categories}件）。"
                f"別のカテゴリの要因を疑い、{RECORD_TOOL_NAME} の category を指定して記録してください"
                "（証拠により否定できた場合も refuted として残す）。調査を継続します"
            )
        if not self.chain.supported():
            return False, f"原因として支持できた繋がりが1本もありません。{_RECORD_THEN_FINISH}"
        return True, ""

    def hint(self) -> dict:
        hint = self._base_hint()
        hint["categories"] = self.chain.categories()
        hint["min_categories"] = self.min_categories
        hint["next_action"] = (
            f"まだ当たっていない要因カテゴリを1つ選び、そのカテゴリのエラー行を探して "
            f"{RECORD_TOOL_NAME} に category 付きで記録する"
            if len(hint["categories"]) < self.min_categories
            else "最も証拠に裏付けられた繋がりを確かめて連鎖構築を終える"
        )
        return hint


class EcfcMethod(MethodProgress):
    """ECFC：横断。単一コンポーネントで完結させず、跨いだ因果を繋ぐ。

    成果物は Events and Causal Factors Chart：イベントの時系列連鎖（フェーズ1の
    連鎖がそのまま対応する）に加えて、各イベントを成立させていた**条件**
    （設定値・未適用の修正・周知の不足など、ログに現れない事実）が要る。
    条件はフェーズ2の finish でのみ扱える（`wants_conditions`）。
    """

    method_id = "ecfc"
    has_record_tool = True
    renders_diagram = True
    wants_conditions = True
    min_components = 2
    min_depth = 3
    hint_char_budget = 460

    def check_ready(self) -> tuple[bool, str]:
        components = self.chain.components()
        if len(components) < self.min_components:
            return False, (
                f"連鎖が{len(components)}個のファイルに閉じています（最低{self.min_components}個）。"
                f"{_CROSS_COMPONENT_ACTION}こと。調査を継続します"
            )
        depth = self.chain.depth()
        if depth < self.min_depth:
            return False, _depth_shortfall(depth, self.min_depth)
        return True, ""

    def hint(self) -> dict:
        hint = self._base_hint()
        hint["components"] = sorted(self.chain.components())
        hint["next_action"] = (
            _CROSS_COMPONENT_ACTION
            if len(hint["components"]) < self.min_components
            else _EXTEND_AND_RECORD
        )
        return hint


_METHOD_CLASSES: dict[str, type[MethodProgress]] = {
    WhyChainMethod.method_id: WhyChainMethod,
    FaultTreeMethod.method_id: FaultTreeMethod,
    FishboneMethod.method_id: FishboneMethod,
    EcfcMethod.method_id: EcfcMethod,
}


def build_method_progress(
    rca_method_id: str, resolve_line: LineResolver | None = None
) -> MethodProgress:
    return _METHOD_CLASSES.get(rca_method_id, MethodProgress)(resolve_line)
