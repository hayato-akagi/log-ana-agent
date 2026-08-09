from __future__ import annotations

from builders import causal_link
from ui.causal_chain_diagram import (
    MAX_MESSAGE_CHARS,
    build_causal_chain_mermaid,
    build_chain_outline,
    build_evidence_only_mermaid,
    estimate_evidence_only_height,
    estimate_height,
    outline_heading,
)


def _node(name: str, line_no: int, message: str = "何かのエラー", timestamp: str | None = None) -> dict:
    return {
        "source_file": f"{name}.log",
        "line_no": line_no,
        "timestamp": timestamp if timestamp is not None else f"10:00:0{line_no}",
        "level": "error",
        "message": message,
    }


def _link(cause: dict, effect: dict, **overrides) -> dict:
    return causal_link(cause, effect, **{"reason": "時刻が先行", "verdict": "supported", **overrides})


_SYMPTOM = _node("controller", 7, "Joint load exceeded limit")
_MIDDLE = _node("controller", 4, "Control loop overrun")
_ORIGIN = _node("servo", 1, "Amplifier temperature high")


def test_the_chain_reads_from_the_symptom_down_to_the_origin():
    diagram = build_causal_chain_mermaid(
        [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE)], "減速機の摩耗"
    )

    assert diagram.startswith("flowchart TD")
    # 症状側と原因側の端点が色で分かる。
    assert "fill:#fee" in diagram  # 結果にしかならなかった行＝症状
    assert "fill:#ffd" in diagram  # 原因にしかならなかった行＝行き止まり
    assert '-->|"なぜ: 時刻が先行"|' in diagram
    assert '推定した根本原因<br/>減速機の摩耗' in diagram
    assert "style ROOT fill:#9f6" in diagram


def test_each_node_carries_its_citation_and_the_verbatim_line():
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "")

    assert "controller.log:7" in diagram
    assert "Joint load exceeded limit" in diagram
    assert "[ERROR]" in diagram


def test_an_empty_chain_produces_nothing_to_render():
    assert build_causal_chain_mermaid([], "原因") == ""


def test_a_refuted_candidate_is_drawn_off_the_chain():
    """否定した候補は連鎖の一部ではない。実線で描くと残った経路と区別が付かない。"""
    diagram = build_causal_chain_mermaid(
        [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _SYMPTOM, verdict="refuted", reason="時刻が後")],
        "",
    )

    assert '-.->|"棄却: 時刻が後"|' in diagram
    assert "stroke-dasharray: 4 4" in diagram


def test_a_node_appears_once_however_many_links_touch_it():
    diagram = build_causal_chain_mermaid(
        [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE), _link(_ORIGIN, _SYMPTOM)], ""
    )

    declarations = [line for line in diagram.splitlines() if line.strip().startswith("N") and '["' in line]
    assert len(declarations) == 3


def test_free_text_cannot_break_out_of_a_node_label():
    """ラベルにはログの原文とモデルが書いた reason が載る。"""
    diagram = build_causal_chain_mermaid(
        [
            _link(
                _node("a", 1, 'サーボが "ALM-#12" を返した\n（2回目）'),
                _node("b", 2, "%%{init: evil}%% 破損"),
                reason='period=56.5ms が limit の 226% "超過"',
            )
        ],
        "",
    )

    assert "%" not in diagram
    assert '\\"' not in diagram
    assert "#quot;ALM-#35;12#quot;" in diagram
    assert "226#37;" in diagram
    assert "\n（2回目）" not in diagram  # 改行は畳まれている


def test_long_messages_are_clipped_so_the_diagram_stays_readable():
    diagram = build_causal_chain_mermaid([_link(_node("a", 1, "あ" * 500), _SYMPTOM)], "")

    assert "…" in diagram
    assert "あ" * (MAX_MESSAGE_CHARS + 1) not in diagram


def test_a_node_without_a_message_still_renders_with_its_citation():
    bare = {"source_file": "a.log", "line_no": 9}
    diagram = build_causal_chain_mermaid([_link(bare, _SYMPTOM)], "")

    assert "a.log:9" in diagram
    assert "（本文なし）" in diagram


def test_the_rendered_height_grows_with_the_chain():
    short = estimate_height([_link(_ORIGIN, _SYMPTOM)], "原因")
    long = estimate_height([_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE)], "原因")

    assert long > short
    assert estimate_height([], "") >= 300  # 潰れた高さで描かせない


def test_a_level_and_timestamp_already_in_the_message_are_not_repeated():
    """パーサーは raw_message に元の行をそのまま残すことがあり、そこには時刻と
    レベルが既に入っている。重ねると本文が枠から溢れる。"""
    node = {
        "source_file": "controller/main.log",
        "line_no": 4,
        "timestamp": "2024-01-15 10:00:00.000",
        "level": "error",
        "message": "[ERROR] [2024-01-15 10:00:00.000] [CTRL] WRN-CTL-OVR Control loop overrun",
    }
    diagram = build_causal_chain_mermaid([_link(node, _SYMPTOM)], "")

    assert "[ERROR] [ERROR]" not in diagram
    assert diagram.count("2024-01-15 10:00:00.000") == 1
    # どの行かを見分ける手がかりなので、コンポーネント名は残す。
    assert "[CTRL] WRN-CTL-OVR" in diagram


def test_a_message_that_is_only_a_repeated_prefix_still_renders():
    node = {
        "source_file": "a.log",
        "line_no": 1,
        "timestamp": "10:00:00",
        "level": "error",
        "message": "[ERROR] [10:00:00]",
    }

    assert "（本文なし）" in build_causal_chain_mermaid([_link(node, _SYMPTOM)], "")


def test_an_inferred_link_is_drawn_like_any_other():
    """1本ずつ確かめたのか推定したのかは連鎖全体の性質。辺ごとに注記すると
    図が注釈だらけになって連鎖が読めなくなるので、見出し側で断る。"""
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM, inferred=True)], "原因")

    assert '-->|"なぜ: 時刻が先行"|' in diagram
    assert "推定" not in diagram.split("ROOT")[0]


def _explained(source_file: str, line_no: int, meaning: str, **extra) -> dict:
    return {
        "source_file": source_file,
        "line_no": line_no,
        "timestamp": extra.get("timestamp", "10:00:00.000"),
        "level": extra.get("level", "error"),
        "message": extra.get("message", "ALM-XXX something happened"),
        "meaning": meaning,
    }


def test_the_reading_of_a_line_leads_its_node_and_the_raw_line_stays_below():
    """原文だけが並んだ図は、1ノードずつ解読しないと連鎖の意味が読めない。
    解釈を先に読ませ、裏付けの原文と出典はその下に残す（解釈はモデルの言葉なので、
    確かめる先が図の中に無いと検証できない）。"""
    links = [
        {
            "cause": _explained("a.log", 4, "制御周期が上限の2.3倍に伸びていた"),
            "effect": _explained("a.log", 7, "関節J1が定格を超える負荷を受けた"),
            "reason": "0.6秒先行",
            "verdict": "supported",
        }
    ]
    diagram = build_causal_chain_mermaid(links)

    assert "<b>制御周期が上限の2.3倍に伸びていた</b>" in diagram
    assert "ALM-XXX something happened" in diagram  # 原文は落とさない
    assert "a.log:4" in diagram


def test_the_chain_is_also_readable_as_a_why_by_why_outline():
    """図は関係を一目で見せるが、何段目の問いに何が答えたのかは追いにくい。"""

    symptom = _explained("a.log", 7, "関節J1が停止した", timestamp="10:00:00.600")
    first = _explained("a.log", 4, "制御周期が伸びていた", timestamp="10:00:00.000")
    second = _explained("b.log", 2, "バスの周期フレームが落ちていた", timestamp="09:59:58.100")
    rejected = _explained("c.log", 9, "電源リップルが閾値を超えた", timestamp="10:00:00.500")
    links = [
        {"cause": first, "effect": symptom, "reason": "0.6秒先行", "verdict": "supported"},
        {"cause": second, "effect": first, "reason": "周期落ちが待たせる", "verdict": "supported"},
        {"cause": rejected, "effect": symptom, "reason": "時刻が後で向きが合わない", "verdict": "refuted"},
    ]

    outline = build_chain_outline(links)

    assert [row["label"] for row in outline] == ["症状", "なぜ①", "なぜ②", "棄却した候補"]
    assert [row["depth"] for row in outline] == [0, 1, 2, 1]
    assert outline[1]["reason"] == "0.6秒先行"
    # 棄却した候補はそこで止まる（連鎖は深くしない）
    assert outline[3]["verdict"] == "refuted"


def test_an_empty_chain_has_no_outline():

    assert build_chain_outline([]) == []


# --- 手法ごとの読み下し -------------------------------------------------------
#
# 図を手法ごとに描き分けているのに読み下しだけ全手法で「症状 → なぜ①…」に
# 揃えていたため、フィッシュボーン分析の画面に「なぜなぜの流れ」が出ていた。
# 手法が課した制約と読み方が一致していることを、手法ごとに固定する。


def _method_chain() -> list[dict]:
    """1本の支持された連鎖（2段）と、棄却した候補1本。カテゴリ付き。

    どの手法もこの同じデータを読む——成果物の形は全手法共通で、変わるのは
    読み方だけであることを、テスト側も同じ入力を使うことで示す。
    """
    symptom = _explained("a.log", 7, "関節J1が停止した", timestamp="10:00:00.600")
    middle = _explained("a.log", 4, "制御周期が伸びていた", timestamp="10:00:00.000")
    origin = _explained("b.log", 2, "バスの周期フレームが落ちていた", timestamp="09:59:58.100")
    rejected = _explained("c.log", 9, "電源リップルが閾値を超えた", timestamp="10:00:00.500")
    return [
        _link(middle, symptom, reason="0.6秒先行", category="制御"),
        _link(origin, middle, reason="周期落ちが待たせる", category="ネットワーク"),
        _link(rejected, symptom, reason="時刻が後で向きが合わない", verdict="refuted", category="電源"),
    ]


def test_each_method_reads_the_same_chain_with_its_own_vocabulary():
    """段の呼び名が手法ごとに違う。同じ連鎖でも、課した制約に沿った読み方になる。"""
    links = _method_chain()

    labels = {m: [row["label"] for row in build_chain_outline(links, m)] for m in
              ("5whys", "fault_tree", "fishbone", "ecfc")}

    assert labels["5whys"] == ["症状", "なぜ①", "なぜ②", "棄却した候補"]
    assert labels["fault_tree"] == ["トップ事象", "中間事象", "基本事象", "棄却した候補"]
    # 4通りすべて異なる読み方になっている（どれか2つが同じなら手法の差が消えている）
    assert len({tuple(v) for v in labels.values()}) == 4


def test_fishbone_reads_by_category_not_as_a_why_by_why_chain():
    """課された制約は「幅」。一本道を遡る読み方では、複数カテゴリに当たった事実が
    読めない。カテゴリを見出しにして、その下に当たった要因を並べる。"""
    outline = build_chain_outline(_method_chain(), "fishbone")

    assert outline_heading("fishbone") == "カテゴリ別に当たった要因"
    # 「なぜ」の枠はどこにも出ない（ユーザー報告のバグそのもの）
    assert not any("なぜ" in row["label"] for row in outline)
    assert not any("なぜ" in row["connector"] for row in outline)

    assert outline[0]["label"] == "結果事象"
    categories = [row["text"] for row in outline if row["label"] == "要因カテゴリ"]
    assert categories == ["制御", "ネットワーク", "電源"]
    # カテゴリの見出しはログ行ではないので出典を持たない
    assert all(row["node"] is None for row in outline if row["label"] == "要因カテゴリ")
    # 調べて外れたカテゴリも残す（残った要因の説得力になる）
    assert [row["label"] for row in outline if row["depth"] == 2] == ["要因", "要因", "棄却した要因"]


def test_fault_tree_reads_in_fta_terms_and_names_what_was_ruled_out():
    """課された制約は「否定」。読ませたいのは、どの候補を消してどれが残ったか。"""
    outline = build_chain_outline(_method_chain(), "fault_tree")

    assert outline_heading("fault_tree") == "否定して残った筋道"
    # それ以上原因側の記録が無い行が基本事象、途中が中間事象
    assert outline[1]["label"] == "中間事象"
    assert outline[2]["label"] == "基本事象"
    refuted = next(row for row in outline if row["verdict"] == "refuted")
    assert refuted["label"] == "棄却した候補"
    assert refuted["connector"] == "棄却"
    # 支持した繋がりの接続語は「なぜ」ではなく「原因」（FTAは問いの段数を数えない）
    assert outline[1]["connector"] == "原因"


def test_ecfc_reads_forward_in_time_and_attaches_the_conditions():
    """課された制約は「横断」で、成果物は時系列のチャート。向きが他手法と逆
    （原因側 → 結果側）で、各イベントを成立させていた条件を添える。"""
    links = _method_chain()
    conditions = [
        {
            "text": "リトライ回数が0に設定されていた",
            "source": "config.yaml",
            "event_file": "b.log",
            "event_line": 2,
        }
    ]

    outline = build_chain_outline(links, "ecfc", conditions)

    assert outline_heading("ecfc") == "イベントの時系列と条件"
    # 時系列＝原因側が先。5whys の読み下しとは順序が逆になる。
    assert [row["node"]["source_file"] for row in outline if row["node"]] == ["b.log", "a.log", "a.log"]
    assert [row["label"] for row in outline] == [
        "イベント①",
        "条件",
        "イベント②",
        "損失事象",
    ]
    condition_row = outline[1]
    assert condition_row["node"] is None
    assert condition_row["text"] == "リトライ回数が0に設定されていた（config.yaml）"


def test_conditions_are_ignored_by_the_methods_that_never_ask_for_them():
    """conditions を finish で求めるのは ECFC だけ。他手法に混ざると、
    連鎖に無い事実が読み下しに現れてしまう。"""
    conditions = [{"text": "設定が既定のままだった", "event_file": "b.log", "event_line": 2}]

    for method_id in ("5whys", "fault_tree", "fishbone"):
        outline = build_chain_outline(_method_chain(), method_id, conditions)
        assert not any(row["label"] == "条件" for row in outline)


# --- 手法ごとの描き分け -------------------------------------------------------


def test_an_unknown_or_absent_method_id_falls_back_to_the_single_chain_diagram():
    """5whys・no_method・想定外のIDは、既定の単一連鎖の図（method_id無しと同じ）になる。"""
    links = [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE)]
    default = build_causal_chain_mermaid(links, "原因")
    for method_id in (None, "5whys", "no_method", "something_unrecognized"):
        assert build_causal_chain_mermaid(links, "原因", method_id) == default


def test_fault_tree_gates_only_effects_with_more_than_one_candidate():
    """課された制約は「否定」：対立候補を否定して1本を残す＝OR。除外が起きた箇所
    （1つの結果に候補が2本以上ある箇所）にだけゲートを挟み、候補が1本しか無い
    直列部分はゲート無しの矢印で描く。辺にはラベルを付けない（採否はノードの
    塗りで示す。辺とラベルの両方に情報を乗せると読みにくくなるため）。"""
    psu = _node("psu", 9, "Voltage ripple")
    diagram = build_causal_chain_mermaid(
        [
            _link(_MIDDLE, _SYMPTOM),  # 直列（候補1本）
            _link(_ORIGIN, _MIDDLE, reason="0.6秒先行"),
            _link(psu, _MIDDLE, verdict="refuted", reason="時刻が後"),
        ],
        "",
        "fault_tree",
    )

    assert diagram.startswith("flowchart TD")
    assert 'G0{{"OR"}}' in diagram
    # 候補が2本ある controller.log:4 だけゲートを通る。
    assert "N1 --> G0" in diagram
    # 辺にラベルは付けない。採否はノードの色だけで示す。
    assert "-->|" not in diagram
    assert "-.->|" not in diagram
    assert "-.->" not in diagram  # 辺の線種でも示さない（ノードの塗りだけ）
    # 候補1本の直列部分はゲート無し。
    assert "N0 --> N1" in diagram
    # ゲート自体には色を付けない（既定のMermaidの見た目のまま）。
    assert "style G0" not in diagram


def test_fault_tree_node_shape_depends_on_whether_it_has_a_recorded_cause():
    """基本事象（それより先の原因が記録されていない行）は角丸、トップ事象・
    中間事象（さらに原因が記録されている行）は四角——古典的なFTA図の記法。"""
    diagram = build_causal_chain_mermaid(
        [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE)], "", "fault_tree"
    )

    # SYMPTOM・MIDDLE はさらに原因を持つ中間/トップ事象＝四角。
    assert 'N0["' in diagram
    assert 'N1["' in diagram
    # ORIGIN はそれより先の記録が無い基本事象＝角丸。
    assert 'N2(["' in diagram


def test_fault_tree_refuted_branch_is_grayed_out_including_its_own_causes():
    """否定した候補は、そこからさらに原因側の記録があっても枝ごと灰色にする
    （否定はその筋書きを採用しないという判断であり、先の記録も採用していない）。"""
    refuted_leaf = _node("other", 1, "Alternative")
    refuted_cause_of_leaf = _node("other", 2, "Cause of alternative")
    diagram = build_causal_chain_mermaid(
        [
            _link(_ORIGIN, _SYMPTOM),
            _link(refuted_leaf, _SYMPTOM, verdict="refuted", reason="時刻が合わない"),
            _link(refuted_cause_of_leaf, refuted_leaf, reason="否定済み枝の先"),
        ],
        "",
        "fault_tree",
    )

    refuted_leaf_id = "N2"  # SYMPTOM=N0, ORIGIN=N1, refuted_leaf=N2, refuted_cause_of_leaf=N3
    assert f"style {refuted_leaf_id} fill:#eee" in diagram
    assert "style N3 fill:#eee" in diagram  # 否定済み枝の先も灰色


def test_fault_tree_and_gate_when_multiple_supported_causes_survive_without_refutation():
    """否定を経ずに supported が複数残っている＝どちらも効いた＝AND。"""
    ev1 = _node("system", 55, "resource exhausted")
    ev2 = _node("config", 1, "retry=0")
    diagram = build_causal_chain_mermaid(
        [_link(ev1, _SYMPTOM), _link(ev2, _SYMPTOM)], "", "fault_tree"
    )

    assert 'G0{{"AND"}}' in diagram
    assert "N0 --> G0" in diagram


def test_fault_tree_nests_and_under_or_when_a_candidate_is_refuted_and_two_survive():
    """1つの結果に対立候補が複数あり、否定で1本を落とし、なお supported が
    2本以上残る場合：単一ゲートでは表現できないので、OR で否定枝を分けたうえで、
    生き残った複数の supported を束ねる AND を OR の下にもう1段挟む。"""
    survivor1 = _node("system", 55, "resource exhausted")
    survivor2 = _node("config", 1, "retry=0")
    eliminated = _node("app", 1, "internal bug ruled out")
    diagram = build_causal_chain_mermaid(
        [
            _link(survivor1, _SYMPTOM),
            _link(survivor2, _SYMPTOM),
            _link(eliminated, _SYMPTOM, verdict="refuted", reason="内部バグ候補"),
        ],
        "",
        "fault_tree",
    )

    assert 'G0{{"OR"}}' in diagram
    assert 'G1{{"AND"}}' in diagram
    assert "N0 --> G0" in diagram  # 症状 → OR
    assert "G0 --> G1" in diagram  # OR → AND（生き残った側）


def test_fault_tree_the_deepest_surviving_leaf_is_styled_green_with_no_separate_root_box():
    """他手法はROOTノードを別に足すが、フォールトツリーは最も深く生き残った
    基本事象（否定されず遡り切った先）自体を緑に塗る。ECFCの損失事象と同じ発想。"""
    diagram = build_causal_chain_mermaid(
        [_link(_MIDDLE, _SYMPTOM), _link(_ORIGIN, _MIDDLE)], "電源ユニットの劣化", "fault_tree"
    )

    assert "ROOT" not in diagram
    assert "style N2 fill:#9f6" in diagram  # ORIGIN が最も深い生存ノード


def test_fault_tree_with_no_branching_point_has_no_gate():
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "原因", "fault_tree")

    assert "{{" not in diagram


def test_fishbone_groups_causes_into_category_hubs_pointing_at_the_effect():
    """課された制約は「幅」：複数の要因カテゴリに当たる。カテゴリごとにハブ
    ノードを立て、そのカテゴリの要因をハブへ、ハブを結果事象へ束ねる
    ——Ishikawa の骨が背骨へ向かう向きに合わせ、辺にラベルは付けない
    （fault_treeと同じく、採否や由来はノードの形・塗りで示す）。"""
    head = _node("controller", 9, "Axis stopped")
    control = _node("controller", 4, "Control loop overrun")
    hw = _node("servo", 2, "Amplifier over temperature")
    diagram = build_causal_chain_mermaid(
        [
            _link(control, head, category="制御", reason="周期超過"),
            _link(hw, head, category="ハードウェア", reason="過熱"),
        ],
        "速度リミッタの設定値の誤り",
        "fishbone",
    )

    assert diagram.startswith("flowchart LR")
    # 大骨（カテゴリ）は上側・下側に交互に振り分ける。1つ目は上側、2つ目は下側。
    assert 'subgraph UPPER["上側"]' in diagram
    assert 'subgraph LOWER["下側"]' in diagram
    assert 'CAT0["制御"]' in diagram
    assert 'CAT1["ハードウェア"]' in diagram
    # 結果事象（頭）は二重角丸・緑。分析は収束しないので、fault_tree/ecfcのように
    # 特定の要因ではなく、全員が説明しようとしている結果事象そのものを塗る。
    assert 'EFFECT[["結果事象<br/>Axis stopped<br/>controller.log:9"]]' in diagram
    assert "style EFFECT fill:#9f6" in diagram
    # 矢印は要因→大骨→背骨→頭。辺にラベルは付けない。
    assert "N0 --> CAT0" in diagram
    assert "N1 --> CAT1" in diagram
    assert "CAT0 --> BACKBONE" in diagram
    assert "CAT1 --> BACKBONE" in diagram
    assert "BACKBONE(( ))" in diagram
    assert "BACKBONE ==> EFFECT" in diagram
    assert "-->|" not in diagram
    # fishboneは収束構造を持たないので、root_cause用の別ボックスは足さない
    # （テキストとしての結論は図の上のテキストで別途出す）。
    assert "ROOT" not in diagram


def test_fishbone_links_without_a_category_go_to_a_catch_all_hub():
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "", "fishbone")

    assert 'CAT0["その他"]' in diagram
    # 大骨が1つだけなら上側のみに置く（下側は空なので出さない）。
    assert 'subgraph UPPER["上側"]' in diagram
    assert 'subgraph LOWER["下側"]' not in diagram


def test_fishbone_refuted_candidates_are_grayed_but_still_connected_to_their_hub():
    diagram = build_causal_chain_mermaid(
        [
            _link(_MIDDLE, _SYMPTOM, category="制御"),
            _link(_ORIGIN, _SYMPTOM, category="環境", verdict="refuted", reason="時刻が後"),
        ],
        "",
        "fishbone",
    )

    # 否定は辺ではなくノードの塗りで示す（辺は N1 --> CAT1 のまま）。
    assert "N1 --> CAT1" in diagram
    assert "stroke-dasharray: 4 4" in diagram


def test_fishbone_alternates_categories_between_upper_and_lower_spines():
    """実物の特性要因図は背骨の両側に大骨を持つ。片側に全部並べると
    「幅」という制約——複数カテゴリに当たったこと——が図から読み取れない。"""
    diagram = build_causal_chain_mermaid(
        [
            _link(_node("a", 1), _SYMPTOM, category="ハードウェア"),
            _link(_node("b", 2), _SYMPTOM, category="ソフトウェア"),
            _link(_node("c", 3), _SYMPTOM, category="ネットワーク"),
            _link(_node("d", 4), _SYMPTOM, category="環境"),
        ],
        "",
        "fishbone",
    )

    upper_block = diagram.split('subgraph UPPER["上側"]')[1].split("    end")[0]
    lower_block = diagram.split('subgraph LOWER["下側"]')[1].split("    end")[0]
    assert "CAT0" in upper_block and "CAT2" in upper_block
    assert "CAT1" in lower_block and "CAT3" in lower_block


def test_ecfc_renders_the_chain_top_down_in_chronological_order():
    """成果物は Events and Causal Factors Chart：イベントは六角形で、矢印は
    時系列そのまま cause→effect（上が原因・下が結果）。他手法は症状を上に
    置いて原因側へ遡る向きだが、ECFCだけは逆——「何が何を引き起こしたか」を
    時系列で読ませるため。主線に「なぜ」ラベルは付けない。"""
    diagram = build_causal_chain_mermaid(
        [_link(_ORIGIN, _MIDDLE, reason="起点"), _link(_MIDDLE, _SYMPTOM, reason="波及")],
        "",
        "ecfc",
    )

    assert diagram.startswith("flowchart TD")
    assert "N0 --> N1" in diagram
    assert "N1 --> N2" in diagram
    assert 'N0{{"' in diagram  # イベントは六角形
    # 損失事象（結果にしかならない行）だけが緑。他は既定の異常イベント色（赤）。
    assert "style N2 fill:#9f6" in diagram
    assert "style N0 fill:#ffe6e6,stroke:#cc0000" in diagram
    assert "style N1 fill:#ffe6e6,stroke:#cc0000" in diagram
    # 主線には「なぜ」ラベルを付けない（時系列そのものが読み方）。
    assert "-->|" not in diagram


def test_ecfc_has_no_separate_root_cause_box():
    """他手法は ROOT ノードで結論を図に足すが、ECFC は最後のイベント（損失事象）
    自体がその役目を兼ねるので、別に ROOT ボックスを足さない。"""
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "速度リミッタの設定値の誤り", "ecfc")

    assert "ROOT" not in diagram


def test_ecfc_converging_supported_causes_are_joined_by_an_and_gate():
    """課された制約は「横断」：独立した要因が合流して初めて障害に至る形を
    表現できることが、この手法を選ぶ理由そのもの。ある結果に支持された原因が
    2本以上あるときは、両方が揃って初めて効いたことを示すANDゲート（ひし形）
    を間に挟む。"""
    deploy = _node("deploy", 1, "Untested config applied")
    pool = _node("db", 2, "Connection pool exhausted")
    outage = _node("api", 9, "All API requests stalled")
    diagram = build_causal_chain_mermaid(
        [_link(deploy, outage, reason="設定投入"), _link(pool, outage, reason="枯渇")],
        "",
        "ecfc",
    )

    assert 'G0{"AND"}' in diagram
    assert "style G0 fill:#fff2cc,stroke:#d6b656" in diagram
    assert "N0 --> G0" in diagram
    assert "N1 --> G0" in diagram
    assert "G0 --> N2" in diagram
    # ゲートに合流する辺自体にはラベルを付けない（合流している事実はゲートの
    # 形そのもので示す）。
    assert "-->|" not in diagram


def test_ecfc_a_single_supported_cause_needs_no_gate():
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "", "ecfc")

    assert "AND" not in diagram
    assert "N0 --> N1" in diagram


def test_ecfc_conditions_are_drawn_as_factor_boxes_into_their_event():
    """条件（ログに現れない前提）は、要因を示す矩形ノードとしてイベントへ
    直接矢印で繋ぐ。"""
    conditions = [
        {"text": "リトライ回数=0", "source": "config.yaml", "event_file": "controller.log", "event_line": 4},
    ]
    diagram = build_causal_chain_mermaid(
        [_link(_ORIGIN, _MIDDLE), _link(_MIDDLE, _SYMPTOM)], "", "ecfc", conditions
    )

    assert 'COND0["リトライ回数=0<br/>config.yaml"]' in diagram
    assert "style COND0 fill:#e6f2ff,stroke:#0055cc" in diagram
    # controller.log:4 は N1（中間のイベント）に対応する。
    assert "COND0 --> N1" in diagram


def test_ecfc_conditions_referencing_an_unknown_event_are_dropped_not_broken():
    """conditions の event_file/event_line が連鎖のどの行とも一致しないなら、
    存在しないノードIDへの矢印を作ってしまうより描かないほうがよい。"""
    conditions = [{"text": "不明な条件", "source": "", "event_file": "nowhere.log", "event_line": 999}]
    diagram = build_causal_chain_mermaid([_link(_ORIGIN, _SYMPTOM)], "", "ecfc", conditions)

    assert "COND0" not in diagram
    assert "不明な条件" not in diagram


def test_ecfc_refuted_candidates_are_labeled_and_grayed_out():
    """否定した候補も、なぜ外れたのかを見せるために辺のラベルとノードの塗りで残す。"""
    diagram = build_causal_chain_mermaid(
        [_link(_ORIGIN, _SYMPTOM, verdict="refuted", reason="時刻が後")], "", "ecfc"
    )

    assert '-.->|"棄却: 時刻が後"|' in diagram
    assert "style N0 fill:#eee,stroke:#999,stroke-dasharray: 4 4" in diagram
    assert "AND" not in diagram


def test_ecfc_keeps_both_convergent_branches_alongside_a_rejected_one():
    """複数の独立した要因が合流するのが本来のECFCの読みどころ。1本を選んで
    残りを脇に逃がすのではなく、支持された分岐は両方ともANDゲートで合流させ、
    否定した候補だけを棄却ラベル付きで別に残す。"""
    other_branch = _node("other", 9, "Alternative cause")
    diagram = build_causal_chain_mermaid(
        [
            _link(_ORIGIN, _MIDDLE),
            _link(_MIDDLE, _SYMPTOM),
            _link(other_branch, _SYMPTOM, verdict="refuted", reason="別の枝"),
        ],
        "",
        "ecfc",
    )

    assert "N0 --> N1" in diagram
    assert "N1 --> N2" in diagram
    assert '-.->|"棄却: 別の枝"|' in diagram


def test_the_height_estimate_accounts_for_the_widest_lane_not_the_total_node_count():
    """フィッシュボーン・ECFCはレーンが横に並ぶので、高さはレーンの合計ではなく
    最も要素数の多いレーンの深さで決まる。"""

    single_wide_category = [
        _link(_node("a", 1), _SYMPTOM, category="制御"),
        _link(_node("a", 2), _SYMPTOM, category="制御"),
        _link(_node("a", 3), _SYMPTOM, category="制御"),
    ]
    balanced_categories = [
        _link(_node("a", 1), _SYMPTOM, category="制御"),
        _link(_node("b", 2), _SYMPTOM, category="ハードウェア"),
        _link(_node("c", 3), _SYMPTOM, category="環境"),
    ]

    assert estimate_height(single_wide_category, "", "fishbone") > estimate_height(
        balanced_categories, "", "fishbone"
    )


def test_fault_tree_height_grows_with_the_number_of_gates():

    no_gate = [_link(_ORIGIN, _SYMPTOM)]
    one_gate = [_link(_ORIGIN, _SYMPTOM), _link(_MIDDLE, _SYMPTOM, verdict="refuted", reason="別候補")]

    assert estimate_height(one_gate, "", "fault_tree") > estimate_height(no_gate, "", "fault_tree")


# --- 連鎖が無いときの最後の砦（evidence だけの図） ----------------------------


def test_evidence_only_diagram_lists_evidence_without_claiming_causality():
    """record_link にも打ち切り後の推定にも至らなかった調査は causal_chain を
    持たない。evidence だけからでも、因果を主張しない図を出す。"""

    evidence = [
        {"source_file": "a.log", "line_no": 4, "note": "Control loop overrun"},
        {"source_file": "a.log", "line_no": 7, "note": "Joint load exceeded limit"},
    ]
    diagram = build_evidence_only_mermaid(evidence)

    assert diagram.startswith("flowchart TD")
    assert "a.log:4" in diagram
    assert "a.log:7" in diagram
    assert "Control loop overrun" in diagram
    # 因果を主張する矢印（-->・-.->|"なぜ..."|）は使わない。
    assert "-->" not in diagram
    assert "なぜ" not in diagram
    assert "E0 -.- E1" in diagram


def test_evidence_only_diagram_is_empty_for_no_evidence():

    assert build_evidence_only_mermaid([]) == ""


def test_evidence_only_diagram_handles_a_single_item_with_no_connector():

    diagram = build_evidence_only_mermaid([{"source_file": "a.log", "line_no": 1, "note": "x"}])

    assert "E0[" in diagram
    assert "-.-" not in diagram


def test_evidence_only_diagram_escapes_free_text_like_other_diagrams():

    diagram = build_evidence_only_mermaid(
        [{"source_file": "a.log", "line_no": 1, "note": 'ALM "#12" 226% overrun'}]
    )

    # note に含まれていた `"` `#` `%` は実体参照へ逃がされる（他の図と同じ規則）。
    assert "ALM #quot;#35;12#quot; 226#37; overrun" in diagram


def test_evidence_only_height_grows_with_evidence_count():

    assert estimate_evidence_only_height([{"source_file": "a.log", "line_no": 1}] * 5) > (
        estimate_evidence_only_height([{"source_file": "a.log", "line_no": 1}])
    )
    assert estimate_evidence_only_height([]) == 300
