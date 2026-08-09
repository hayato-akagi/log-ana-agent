"""因果連鎖を Mermaid のフローチャートに組み立てる。

成果物（`causal_chain` のデータそのもの：ノードは実在するログ行、辺は
cause→effect の主張）は全手法共通のまま変えていない。DESIGN.md §5 の比較
（成否・ステップ数・誤仮説数・コンポーネント跨ぎ回数）はこのデータから機械的に
出す指標であり、描画の見た目には依存しない。

**描画だけ**は手法ごとに描き分ける。5 Whys の「深さ」、フォールトツリーの
「否定による除外」、フィッシュボーンの「カテゴリの幅」、ECFCの「コンポーネント
横断」は、探し方の制約であると同時に、そのまま図の読み方の違いでもある。同じ
上から下への一本道の図に揃えてしまうと、せっかく手法ごとに課した制約（複数
候補を否定する／複数カテゴリに当たる／複数ファイルを跨ぐ）が、結果の連鎖の
"形"には何も表れないまま終わる。

ECFC だけは図の材料も他と違う。フェーズ1の連鎖（イベントの時系列）に加えて、
フェーズ2の finish が返す `conditions`（各イベントを成立させていた状態・前提。
ログに現れない事実なので連鎖には入れられない）を円ノードで添える。

`causal_chain` が無い（record_link にも打ち切り後の推定にも至らなかった）
セッションのための最後の砦が `build_evidence_only_mermaid`。evidence だけから
図を組むが、因果は主張しない——矢先の無い点線で並べるだけにしてあり、他の
どの図の「なぜ」矢印とも紛れない見た目にしてある。

描画そのものは呼び出し側から切り離してある。`import streamlit` を持たないので
Streamlit 無しでテストでき、描画方法を差し替える場合も呼び出し側だけの変更で
済む。

ラベルに載るのはログの原文と、モデルが書いた reason。`"` `#` `%%` 改行などが
そのまま混ざるので、**ラベルになる文字列は必ず `_label()` を通す**こと。
ノードIDは `N0` `N1` のようにこのモジュールが採番したものだけを使い、
自由記述がIDになる経路は作らない。
"""

from __future__ import annotations

import re
from typing import Callable

from text_format import NO_MESSAGE, citation


# ラベルが長文になると図として読めなくなるため、意味が残る範囲で切り詰める。
# 全文は図の下の一覧と evidence に残るので、ここで失われる情報はない。
MAX_MESSAGE_CHARS = 70
MAX_REASON_CHARS = 40
MAX_ROOT_CAUSE_CHARS = 120
MAX_LABEL_CHARS = 40
# 解釈が付いたノードは2行になるので、原文側を短くして枠の高さを保つ。
MAX_MEANING_CHARS = 50
MAX_RAW_WITH_MEANING_CHARS = 46
# 出典（ファイル名:行番号）。パスが長い run でも切れないだけの幅を取る。
MAX_CITATION_CHARS = 60
MAX_TIMESTAMP_CHARS = 30

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")

_STYLE_SYMPTOM = "fill:#fee,stroke:#c33"
_STYLE_ORIGIN = "fill:#ffd,stroke:#c93,stroke-width:2px"
_STYLE_ROOT = "fill:#9f6,stroke:#333,stroke-width:2px"
_STYLE_REFUTED = "fill:#eee,stroke:#999,stroke-dasharray: 4 4"
# ECFC専用。実際のRCAで使われるECFCチャートの配色慣習（異常イベント＝赤、
# 条件・要因＝青、合流ゲート＝黄）に合わせる。
_STYLE_EVENT = "fill:#ffe6e6,stroke:#cc0000,stroke-width:2px"
_STYLE_CONDITION = "fill:#e6f2ff,stroke:#0055cc,stroke-width:2px"
_STYLE_GATE = "fill:#fff2cc,stroke:#d6b656,stroke-width:2px"


def _label(text: object, max_chars: int) -> str:
    """任意の文字列を Mermaid のラベルとして安全な形にする。

    切り詰めはエスケープの前に行う。逆順にすると `#quot;` の途中で切れて
    `#quo` のような壊れた実体参照が残る。
    """
    folded = _WHITESPACE.sub(" ", _CONTROL_CHARS.sub(" ", str(text))).strip()
    if len(folded) > max_chars:
        folded = folded[: max_chars - 1] + "…"
    # `#` を最初に置換する。順序を逆にすると、後続の置換が生んだ実体参照
    # （`#quot;` `#37;`）の `#` まで二重にエスケープしてしまう。
    # `%` を落とすのは `%%` が Mermaid のコメント開始で、ラベルの途中にあっても
    # 行の残りを消してしまうため。ログ本文には「226% of limit」のように普通に
    # 現れる文字なので、消さずに実体参照へ逃がす。
    return folded.replace("#", "#35;").replace("%", "#37;").replace('"', "#quot;")


def _key(node: dict) -> tuple:
    return (node.get("source_file"), node.get("line_no"))


_LEADING_BRACKET = re.compile(r"^\[\s*([^\]]*?)\s*\]\s*")


def _without_repeated_prefix(message: str, timestamp: str, level: str) -> str:
    """行頭の `[ERROR]` `[2024-01-15 10:00:00]` を落とす。

    パーサーは raw_message に元の行をそのまま残すことがあり、そこには時刻と
    レベルが既に含まれている。ノードは時刻とレベルを別行に出すので、そのままだと
    `[ERROR] [ERROR] [2024-01-15 …]` と二重になり、肝心の本文が枠から溢れる。
    落とすのは時刻とレベルに一致する括弧だけで、`[CTRL]` のようなコンポーネント名は
    どの行かを見分ける手がかりなので残す。
    """
    trimmed = message
    while True:
        match = _LEADING_BRACKET.match(trimmed)
        if match is None:
            return trimmed
        content = match.group(1)
        if content.upper() != level.upper() and content != timestamp:
            return trimmed
        trimmed = trimmed[match.end() :]


class _NodeParts:
    """ラベルを組む前のノードの中身。

    3種のラベル（既定・fishboneの結果事象・詰めた形）が同じ5行の下ごしらえを
    していた。時刻とレベルの重複除去（`_without_repeated_prefix`）を1つのラベルで
    直し忘れると、その図だけ `[ERROR] [ERROR] …` が残る。
    """

    __slots__ = ("citation", "timestamp", "level", "message", "meaning")

    def __init__(self, node: dict) -> None:
        self.citation = _label(citation(node), MAX_CITATION_CHARS)
        self.timestamp = str(node.get("timestamp") or "")
        self.level = str(node.get("level") or "").upper()
        self.message = (
            _without_repeated_prefix(node.get("message") or "", self.timestamp, self.level)
            or NO_MESSAGE
        )
        self.meaning = str(node.get("meaning") or "").strip()


def _node_label(node: dict) -> str:
    """ノードのラベル。解釈があればそれを見出しにし、原文はその下に置く。

    ログの原文（`ALM-JNT-OVR Joint load exceeded limit at axis=J1: torque=…`）
    だけが並んだ図は、1ノードずつ解読しないと連鎖の意味が読めない。何が起きた
    のかを先に読ませ、その裏付けとして原文と出典を残す。原文を落とさないのは、
    解釈はモデルの言葉であり、確かめる先が図の中に無いと検証できないため。
    """
    parts = _NodeParts(node)
    citation, level, timestamp = parts.citation, parts.level, parts.timestamp
    message, meaning = parts.message, parts.meaning

    head = f"[{_label(level, 12)}] " if level else ""
    raw_line = f"{head}{_label(message, MAX_MESSAGE_CHARS if not meaning else MAX_RAW_WITH_MEANING_CHARS)}"
    lines = [f"<b>{_label(meaning, MAX_MEANING_CHARS)}</b>", raw_line] if meaning else [raw_line]
    lines.append(citation)
    if timestamp:
        lines.insert(0, _label(timestamp, MAX_TIMESTAMP_CHARS))
    return "<br/>".join(lines)


# --- 全ビルダーで共有する下ごしらえ ------------------------------------------


def _group_by_effect(links: list[dict]) -> dict[tuple, list[dict]]:
    """結果側のログ行ごとに、その原因として記録された辺を集める。

    「ある結果に候補が何本ぶら下がっているか」は、ゲート種別の判定（fault_tree）・
    高さの見積もり・なぜなぜの読み下しが共通に必要とする形。
    """
    grouped: dict[tuple, list[dict]] = {}
    for link in links:
        grouped.setdefault(_key(link["effect"]), []).append(link)
    return grouped


def _group_by_category(links: list[dict]) -> dict[str, list[dict]]:
    """要因カテゴリごとの辺。カテゴリ未指定は「その他」に寄せる
    （fishbone の骨の本数と、その図の高さの見積もりが同じ分け方でなければならない）。"""
    grouped: dict[str, list[dict]] = {}
    for link in links:
        grouped.setdefault(link.get("category") or "その他", []).append(link)
    return grouped


def _split_verdicts(links: list[dict]) -> tuple[list[dict], list[dict]]:
    """(否定した辺, 支持した辺)。verdict 未指定は supported とみなす——
    この既定を片方の判定だけで落とすと、同じ連鎖がゲート種別と高さで食い違う。"""
    return (
        [link for link in links if link.get("verdict") == "refuted"],
        [link for link in links if link.get("verdict", "supported") == "supported"],
    )


def _node_keys(links: list[dict]) -> set[tuple]:
    """辺に現れるログ行の集合（同じ行は1つ）。"""
    return {
        _key(node)
        for link in links
        for node in (link.get("effect", {}), link.get("cause", {}))
    }


def _causal_edge(cause_id: str, effect_id: str, link: dict, styles: list[str]) -> str:
    """結果側から原因側へ1本。否定した候補は実線・「なぜ」ラベルで描かない。

    連鎖に含まれていないことが一目で分かる必要があるため、点線＋「棄却」ラベル＋
    灰色の塗りにする。既定の図とECFCの脇枝が同じ描き方をするので、ここに1つだけ置く。
    """
    reason = _label(link.get("reason", ""), MAX_REASON_CHARS)
    if link.get("verdict") == "refuted":
        styles.append(f"    style {cause_id} {_STYLE_REFUTED}")
        return f'    {effect_id} -.->|"棄却: {reason}"| {cause_id}'
    # 辺ごとに確からしさを注記しない。1本ずつ確かめたのか観測行から推定したのかは
    # 連鎖全体の性質なので、呼び出し側が見出しで一度だけ断る。
    return f'    {effect_id} -->|"なぜ: {reason}"| {cause_id}'


def _assign_ids(links: list[dict]) -> dict[tuple, str]:
    ids: dict[tuple, str] = {}
    for link in links:
        for node in (link.get("effect", {}), link.get("cause", {})):
            ids.setdefault(_key(node), f"N{len(ids)}")
    return ids


def _assign_ids_chronologically(links: list[dict]) -> dict[tuple, str]:
    """ECFC専用のID割り当て。`_assign_ids` は辺ごとの出現順（effect→cause）
    で振るため、時系列とID番号が一致しない。ECFCは時系列そのものが読み方の
    主眼なので、図のソースを読んだときにも N0 が最も早い出来事になるよう、
    ここだけ時刻順に振り直す。
    """
    seen: dict[tuple, dict] = {}
    for link in links:
        for node in (link["cause"], link["effect"]):
            seen.setdefault(_key(node), node)
    ordered = sorted(seen.values(), key=lambda node: (node.get("timestamp") or "~", node["line_no"]))
    return {_key(node): f"N{index}" for index, node in enumerate(ordered)}


def _square(node_id: str, label: str) -> str:
    return f'{node_id}["{label}"]'


def _declarer(
    ids: dict[tuple, str],
    edges: list[str],
    shape: Callable[[str, str], str] = _square,
) -> Callable[[dict], str]:
    """ノードを初出時にだけ宣言して行を足す、宣言済みならIDを返すだけの関数。

    subgraph の内側で呼べば、その宣言行がそのまま subgraph の中身になる
    （Mermaid はノードがどのブロックの中で最初に書かれたかで所属を決める）。

    `shape` はノードの見た目を決める。fault_tree は基本事象を角丸にするため
    差し替える——「初出だけ宣言する」仕組みは同じなので、そこだけを差す。
    """
    declared: set[str] = set()

    def declare(node: dict) -> str:
        node_id = ids[_key(node)]
        if node_id not in declared:
            declared.add(node_id)
            edges.append(f"    {shape(node_id, _node_label(node))}")
        return node_id

    return declare


def _supported_causes_effects(links: list[dict]) -> tuple[set[tuple], set[tuple]]:
    supported = [link for link in links if link.get("verdict", "supported") == "supported"]
    return (
        {_key(link["cause"]) for link in supported},
        {_key(link["effect"]) for link in supported},
    )


def _style_endpoints(ids: dict[tuple, str], causes: set[tuple], effects: set[tuple], styles: list[str]) -> None:
    """症状側の端点（結果にしかならなかった行）と、原因側の端点（原因にしか
    ならなかった行）。連鎖のどこが入口でどこが行き止まりかを色で示す。"""
    for node_key, node_id in ids.items():
        if node_key in effects and node_key not in causes:
            styles.append(f"    style {node_id} {_STYLE_SYMPTOM}")
        elif node_key in causes and node_key not in effects:
            styles.append(f"    style {node_id} {_STYLE_ORIGIN}")


def _attach_root(
    edges: list[str],
    styles: list[str],
    ids: dict[tuple, str],
    causes: set[tuple],
    effects: set[tuple],
    links: list[dict],
    root_cause: str,
) -> None:
    if not root_cause:
        return
    # 原因側の端点（原因にしかならなかった行）から結論へ繋ぐ。端点が定まらない
    # （全体が輪に近い形）ときは最後に記録された辺の原因側を使う。
    origin_ids = [
        node_id for node_key, node_id in ids.items() if node_key in causes and node_key not in effects
    ] or [ids[_key(links[-1]["cause"])]]
    edges.append(f'    ROOT[["推定した根本原因<br/>{_label(root_cause, MAX_ROOT_CAUSE_CHARS)}"]]')
    for node_id in origin_ids:
        edges.append(f"    {node_id} --> ROOT")
    styles.append(f"    style ROOT {_STYLE_ROOT}")


# --- 5whys / no_method（既定）：単一の連鎖を上から下へ ------------------------


def _build_chain_diagram(links: list[dict], root_cause: str) -> str:
    """向きは症状側から原因側へ（上から下へ）。辺のラベルは「なぜ」で、
    その根拠が reason。連鎖1本を遡る 5 Whys にそのまま対応する形。"""
    ids = _assign_ids(links)
    causes, effects = _supported_causes_effects(links)

    edges = ["flowchart TD"]
    styles: list[str] = []
    declare = _declarer(ids, edges)

    for link in links:
        effect_id = declare(link["effect"])
        cause_id = declare(link["cause"])
        edges.append(_causal_edge(cause_id, effect_id, link, styles))

    _style_endpoints(ids, causes, effects, styles)
    _attach_root(edges, styles, ids, causes, effects, links, root_cause)
    return "\n".join(edges + styles)


# --- fault_tree：古典的なFTAの見た目（トップ事象・AND/ORゲート・基本事象） ----


def _is_leaf(node_key: tuple, by_effect: dict[tuple, list[dict]]) -> bool:
    """それより先の原因が記録されていない行＝基本事象。"""
    return not by_effect.get(node_key)


def _mark_refuted_branch(node_key: tuple, by_effect: dict[tuple, list[dict]], refuted: set[tuple]) -> None:
    """否定した候補は、そこからさらに原因側に記録があっても枝ごと否定済みとして
    塗る（否定は「この筋書きは採用しない」という判断であり、その先の記録も
    採用していないことに変わりはないため）。"""
    if node_key in refuted:
        return
    refuted.add(node_key)
    for link in by_effect.get(node_key, []):
        _mark_refuted_branch(_key(link["cause"]), by_effect, refuted)


def _build_fault_tree_diagram(links: list[dict], root_cause: str) -> str:
    """フォールトツリーが課す制約は「否定」：ある結果に対して複数の候補を挙げ、
    証拠で refuted にしてから残った候補を採用する。古典的なFTA図の見た目に
    合わせて描く：トップ事象・中間事象は四角、基本事象（それより先の記録が
    無い行）は角丸、複数候補が合流する箇所にはゲート（六角形）を挟む。

    ゲート種別はデータから推定する——record_link はAND/ORを明示的には持たない。
    ある結果に refuted と supported が混在するなら、それは「対立候補を否定して
    残った」= OR。否定を経ずに supported が2本以上残っているなら、それは
    「どちらも効いた」= AND。両方起きている（複数の対立候補があり、否定で
    1本以上を落とし、なお supported が2本以上残る）場合は、**OR で否定枝を
    分けたうえで、生き残った複数の supported を束ねる AND を OR の下にもう1段
    挟む**——単一のゲートで両方は表現できないため。
    否定した枝は、辺の線ではなくノードの塗り（灰色・破線枠）で示す：辺は
    構造だけを表し、採否は色で表す方が、辺と否定ラベルが両方付くより読みやすい。
    """
    ids = _assign_ids(links)
    causes, effects = _supported_causes_effects(links)

    edges = ["flowchart TD"]
    styles: list[str] = []

    by_effect = _group_by_effect(links)
    id_to_key = {node_id: key for key, node_id in ids.items()}

    def shape(node_id: str, label: str) -> str:
        # 基本事象（それより先の原因が記録されていない行）は角丸、それ以外は四角。
        return f'{node_id}(["{label}"])' if _is_leaf(id_to_key[node_id], by_effect) else _square(node_id, label)

    declare = _declarer(ids, edges, shape)

    refuted_keys: set[tuple] = set()
    for link in links:
        if link.get("verdict") == "refuted":
            _mark_refuted_branch(_key(link["cause"]), by_effect, refuted_keys)

    gate_count = 0

    def new_gate(label: str) -> str:
        nonlocal gate_count
        gate_id = f"G{gate_count}"
        gate_count += 1
        edges.append(f'    {gate_id}{{{{"{label}"}}}}')
        return gate_id

    def connect_causes(source_id: str, cause_links: list[dict]) -> None:
        """source_id（効果 or ゲート）から複数の cause へ、必要なら AND ゲートを
        挟んで繋ぐ。1本しか無ければゲート無しでそのまま繋ぐ。"""
        if len(cause_links) == 1:
            cause_id = declare(cause_links[0]["cause"])
            edges.append(f"    {source_id} --> {cause_id}")
            return
        and_gate = new_gate("AND")
        edges.append(f"    {source_id} --> {and_gate}")
        for link in cause_links:
            cause_id = declare(link["cause"])
            edges.append(f"    {and_gate} --> {cause_id}")

    for effect_links in by_effect.values():
        effect_id = declare(effect_links[0]["effect"])
        refuted_links, supported_links = _split_verdicts(effect_links)

        if len(effect_links) == 1:
            connect_causes(effect_id, effect_links)
        elif refuted_links and supported_links:
            # 対立候補を否定して1本（以上）を残した＝OR。否定枝はORから直接、
            # 生き残った側はAND判定へ（生き残りが1本ならANDは挟まれない）。
            or_gate = new_gate("OR")
            edges.append(f"    {effect_id} --> {or_gate}")
            for link in refuted_links:
                cause_id = declare(link["cause"])
                edges.append(f"    {or_gate} --> {cause_id}")
            connect_causes(or_gate, supported_links)
        elif refuted_links:
            # supported が1本も残らない異常系。否定候補だけをORでまとめて示す。
            or_gate = new_gate("OR")
            edges.append(f"    {effect_id} --> {or_gate}")
            for link in refuted_links:
                cause_id = declare(link["cause"])
                edges.append(f"    {or_gate} --> {cause_id}")
        else:
            # 否定を経ずに supported が複数残っている＝どちらも効いた＝AND。
            connect_causes(effect_id, supported_links)

    for key in refuted_keys:
        styles.append(f"    style {ids[key]} {_STYLE_REFUTED}")

    # トップ事象（結果にしかならなかった行）だけを塗る。原因側の端点は、この図では
    # 「最終的に残った根本原因」を別途緑にするので色を重ねない。
    for node_key, node_id in ids.items():
        if node_key in effects and node_key not in causes:
            styles.append(f"    style {node_id} {_STYLE_SYMPTOM}")

    path = _deepest_supported_path(links)
    if path:
        styles.append(f"    style {ids[_key(path[0]['cause'])]} {_STYLE_ROOT}")

    return "\n".join(edges + styles)


# --- fishbone：頭（症状）へ向けてカテゴリごとの骨を束ねる ---------------------


def _pick_head(links: list[dict]) -> tuple[tuple, dict]:
    """特性要因図の「頭」＝分析対象の症状。結果にしかならない行が1つに定まる
    ならそれを使い、定まらない（あるいは無い）場合は最も多くの要因から
    名指しされている行を頭とみなす。"""
    causes = {_key(link["cause"]) for link in links}
    counts: dict[tuple, int] = {}
    node_of: dict[tuple, dict] = {}
    for link in links:
        key = _key(link["effect"])
        counts[key] = counts.get(key, 0) + 1
        node_of[key] = link["effect"]

    symptom_keys = [key for key in counts if key not in causes]
    pool = symptom_keys or list(counts)
    head_key = max(pool, key=lambda key: counts[key])
    return head_key, node_of[head_key]


def _fishbone_head_label(node: dict) -> str:
    """結果事象（分析対象の症状）のラベル。「結果事象」の見出しを固定で付け、
    骨から集めた要因群がすべてこの1点を説明しようとしていることを示す。"""
    parts = _NodeParts(node)
    head = _label(parts.meaning or parts.message, MAX_MESSAGE_CHARS)
    return f"結果事象<br/>{head}<br/>{parts.citation}"


def _build_fishbone_diagram(links: list[dict], root_cause: str) -> str:
    """フィッシュボーンが課す制約は「幅」：複数の要因カテゴリに当たること。
    古典的な特性要因図の見た目——大骨（カテゴリ）が背骨の上下に分かれて並び、
    背骨が頭（結果事象）へ向かう——に合わせて描く：

    小骨（要因の行）→ 大骨（カテゴリのハブ）→ 背骨（1点に束ねるノード）→ 頭。
    大骨は上側・下側の2つの subgraph に交互に振り分ける（実物の魚骨図が背骨の
    両側に骨を持つのに合わせる。片方に全部並べると「幅」という制約が図から
    読み取れない）。

    fault_tree・ecfcと同じく、結論（root_cause）用の別ボックスは足さない。
    ただしfishboneには「これが根本原因」と1つに絞り込む構造が無い（幅広く
    要因に当たることが制約であり、収束させないのが手法の性質）ため、
    fault_tree・ecfcのように特定のノードを緑にするのではなく、**頭（結果事象、
    全員が合意している唯一の点）**を緑にする。
    """
    edges = ["flowchart LR"]
    styles: list[str] = [f"    style EFFECT {_STYLE_ROOT}"]

    by_category = _group_by_category(links)
    upper = [(f"CAT{i}", category, group) for i, (category, group) in enumerate(by_category.items()) if i % 2 == 0]
    lower = [(f"CAT{i}", category, group) for i, (category, group) in enumerate(by_category.items()) if i % 2 == 1]

    def emit_hubs(side_id: str, side_label: str, hubs: list[tuple[str, str, list[dict]]]) -> None:
        if not hubs:
            return
        edges.append(f'    subgraph {side_id}["{side_label}"]')
        for hub_id, category, _ in hubs:
            edges.append(f'        {hub_id}["{_label(category, MAX_LABEL_CHARS)}"]')
        edges.append("    end")

    emit_hubs("UPPER", "上側", upper)
    emit_hubs("LOWER", "下側", lower)

    ids: dict[tuple, str] = {}
    for hub_id, _category, category_links in [*upper, *lower]:
        for link in category_links:
            cause = link["cause"]
            key = _key(cause)
            if key not in ids:
                node_id = f"N{len(ids)}"
                ids[key] = node_id
                edges.append(f'    {node_id}["{_compact_node_label(cause)}"]')
                if link.get("verdict") == "refuted":
                    styles.append(f"    style {node_id} {_STYLE_REFUTED}")
            edges.append(f"    {ids[key]} --> {hub_id}")
        edges.append(f"    {hub_id} --> BACKBONE")

    edges.append("    BACKBONE(( ))")
    _, head_node = _pick_head(links)
    edges.append(f'    EFFECT[["{_fishbone_head_label(head_node)}"]]')
    edges.append("    BACKBONE ==> EFFECT")

    return "\n".join(edges + styles)


# --- ecfc：イベントの時系列＋条件（Events and Causal Factors Chart） ----------


def _compact_node_label(node: dict) -> str:
    """レベルを省いた詰めたラベル（見出しと出典・時刻の2〜3行）。ecfcのタイム
    ラインとfishboneの要因ノードで共有する——どちらも横に並ぶ図で、他の手法の
    ノード（レベル・原文・出典・時刻の4行）ほどの余白が無い。"""
    parts = _NodeParts(node)
    lines = [_label(parts.meaning or parts.message, MAX_MESSAGE_CHARS), parts.citation]
    if parts.timestamp:
        lines.append(_label(parts.timestamp, MAX_TIMESTAMP_CHARS))
    return "<br/>".join(lines)


def _deepest_supported_path(links: list[dict]) -> list[dict]:
    """症状側の端点から原因側へ、supported の辺だけを遡った最長経路を、
    原因→結果の順（辺のリスト）で返す（`causal_chain.CausalChain.deepest_path()`
    と同じ考え方）。ECFCのタイムラインと、フォールトツリーの「最終的に残った
    根本原因」の特定の両方で使う——どちらも「否定されずに生き残った最も
    深い経路はどれか」という同じ問いだから。
    """
    _, supported = _split_verdicts(links)
    causes_of = _group_by_effect(supported)
    is_cause = {_key(link["cause"]) for link in supported}
    symptom_keys = [key for key in causes_of if key not in is_cause]

    best: list[dict] = []

    def walk(node_key: tuple, path: list[dict]) -> None:
        nonlocal best
        candidates = causes_of.get(node_key, [])
        if not candidates:
            if len(path) > len(best):
                best = path
            return
        for link in candidates:
            walk(_key(link["cause"]), [*path, link])

    for key in symptom_keys:
        walk(key, [])

    if not best and supported:
        # 全部が輪や孤立辺で「一本道」が組めない異常系。1本目をそのまま使う。
        best = [supported[0]]
    return list(reversed(best))  # 原因側（時系列で先）→結果側の順に直す


def _ecfc_event_sequence(links: list[dict]) -> tuple[list[dict], list[dict]]:
    """ECFCの読み下し（テキスト）が使う、時系列の一本道。

    図は実際に記録された因果をすべて描く（後述の `_build_ecfc_diagram` 参照）が、
    テキストの読み下しは1本の筋道として読ませたいので、そちらはこの単一経路を
    使い続ける——図とテキストが必ずしも同じ形である必要はない。図が複数の合流
    経路を見せる一方、テキストは「最も深く支持された一本」を物語として読ませる。

    戻り値の2つめは空になり得る（refuted しか無い等で一本道が組めない場合）。
    そのときは観測できたノードを時刻順に並べただけの退避列で、辺に対応する
    reason は無い。
    """
    timeline = _deepest_supported_path(links)
    if timeline:
        return [timeline[0]["cause"], *[link["effect"] for link in timeline]], timeline

    seen: dict[tuple, dict] = {}
    for link in links:
        for node in (link["cause"], link["effect"]):
            seen.setdefault(_key(node), node)
    ordered = sorted(seen.values(), key=lambda node: (node.get("timestamp") or "~", node["line_no"]))
    return ordered, []


def _hexagon(node_id: str, label: str) -> str:
    return f'{node_id}{{{{"{label}"}}}}'


def _ecfc_rejected_edge(cause_id: str, effect_id: str, link: dict) -> str:
    """時系列順（cause→effect）のまま、否定した候補を dashed＋「棄却」ラベルで
    繋ぐ。他手法の `_causal_edge` と考え方は同じだが、ECFCは矢印の向きを
    時系列（原因が先）で保つ必要があるため、向きだけを合わせて書き直す。
    ノードの塗りはここでは決めない——呼び出し側が全ノードをまとめて1回で塗る
    （styleを2回書くと後勝ちで意図と違う色が残ることがあるため）。
    """
    reason = _label(link.get("reason", ""), MAX_REASON_CHARS)
    return f'    {cause_id} -.->|"棄却: {reason}"| {effect_id}'


def _build_ecfc_diagram(links: list[dict], root_cause: str, conditions: list[dict] | None = None) -> str:
    """ECFCが課す制約は「横断」：単一コンポーネントで完結させず複数コンポーネント
    に跨って繋ぐこと。成果物は Events and Causal Factors Chart：実際に記録された
    因果をすべて描く（1本の経路だけを選んで残りを脇に逃がすことはしない——
    複数の独立した要因が合流して初めて起きた障害を表現できるのが、この手法を
    選ぶ理由そのものであるため）。

    向きは時系列そのまま、上（原因・先に起きたこと）から下（結果・後に起きた
    こと）。他手法は症状を上に置いて原因側へ遡る向きで描くが、ECFCは「何が
    何を引き起こしたか」を時系列で読ませるチャートなので、矢印は cause→effect
    のまま流す。

    ある結果に**支持された**原因が2本以上合流するときは AND ゲート（ひし形）を
    挟む——「これらが同時に効いて初めてこの結果に至った」ことを示す。1本しか
    無い結果はゲート無しでそのまま繋ぐ（fault_treeのOR判定と違い、ECFCは
    対立候補を切り捨てる手法ではないので、判定するのはAND合流の有無だけでよい）。
    否定した候補は、なぜ外れたのかを見せるため辺にラベルを付けて残す。

    条件（`conditions`）は `links`（フェーズ1の連鎖）ではなく、フェーズ2の
    finish が返す値から来る——ログに現れない事実（設定値・未適用の修正など）を
    扱えるのはそのフェーズだけであり、連鎖には入れられないため
    （`agent/rca_finish.py` 参照）。そのイベントを成立させていた前提として、
    矩形ノードから直接繋ぐ。イベントの行を指していない条件（未知の
    event_file/event_line）は描かず落とす。
    """
    ids = _assign_ids_chronologically(links)
    causes, effects = _supported_causes_effects(links)

    edges = ["flowchart TD"]
    styles: list[str] = []
    declare = _declarer(ids, edges, _hexagon)

    refuted_cause_keys: set[tuple] = set()
    gate_count = 0
    for group in _group_by_effect(links).values():
        effect_id = declare(group[0]["effect"])
        refuted_links, supported_links = _split_verdicts(group)

        if len(supported_links) > 1:
            gate_id = f"G{gate_count}"
            gate_count += 1
            edges.append(f'    {gate_id}{{"AND"}}')
            styles.append(f"    style {gate_id} {_STYLE_GATE}")
            edges.append(f"    {gate_id} --> {effect_id}")
            for link in supported_links:
                cause_id = declare(link["cause"])
                edges.append(f"    {cause_id} --> {gate_id}")
        else:
            for link in supported_links:
                cause_id = declare(link["cause"])
                edges.append(f"    {cause_id} --> {effect_id}")

        for link in refuted_links:
            cause_id = declare(link["cause"])
            refuted_cause_keys.add(_key(link["cause"]))
            edges.append(_ecfc_rejected_edge(cause_id, effect_id, link))

    # ノードの塗りは全イベント共通の1回のパスで決める（複数回に分けて塗ると、
    # 後から塗った色が勝ってしまい意図と違う見た目になる）。優先順位は
    # 否定済み（棄却の事実を見せる） > 損失事象（読み手に見せたい到達点） >
    # 通常のイベント。
    for node_key, node_id in ids.items():
        if node_key in refuted_cause_keys:
            styles.append(f"    style {node_id} {_STYLE_REFUTED}")
        elif node_key in effects and node_key not in causes:
            styles.append(f"    style {node_id} {_STYLE_ROOT}")
        else:
            styles.append(f"    style {node_id} {_STYLE_EVENT}")

    for index, condition in enumerate(conditions or []):
        target_id = ids.get((condition.get("event_file"), condition.get("event_line")))
        if target_id is None:
            # イベント連鎖に載っていない行を指す条件は、宙に浮いたノードになる
            # くらいなら描かないほうがよい（存在しないIDへの矢印は壊れた図になる）。
            continue
        condition_id = f"COND{index}"
        text = _label(condition.get("text", ""), MAX_LABEL_CHARS)
        source = condition.get("source")
        label = f"{text}<br/>{_label(source, 30)}" if source else text
        edges.append(f'    {condition_id}["{label}"]')
        styles.append(f"    style {condition_id} {_STYLE_CONDITION}")
        edges.append(f"    {condition_id} --> {target_id}")

    return "\n".join(edges + styles)


_DIAGRAM_BUILDERS: dict[str, Callable[[list[dict], str], str]] = {
    "fault_tree": _build_fault_tree_diagram,
    "fishbone": _build_fishbone_diagram,
}


def build_causal_chain_mermaid(
    links: list[dict],
    root_cause: str = "",
    method_id: str | None = None,
    conditions: list[dict] | None = None,
) -> str:
    """因果連鎖の Mermaid ソース。連鎖が空なら空文字列（呼び出し側は描画しない）。

    データ（`links`）は全手法共通。組み立て方だけを `method_id` で選ぶ。
    未知の手法（`5whys` / `no_method` / 想定外のID）は既定の単一連鎖の図になる。
    `conditions` は ECFC の finish が返す補足で、他の手法では無視する。
    """
    if not links:
        return ""
    if method_id == "ecfc":
        return _build_ecfc_diagram(links, root_cause, conditions)
    builder = _DIAGRAM_BUILDERS.get(method_id or "", _build_chain_diagram)
    return builder(links, root_cause)


# --- 読み下し（図と同じ連鎖を、手法の読み方で並べ直したテキスト） --------------
#
# 図は関係を一目で見せるのに向くが、その手法が**何を問い、何に答えたのか**は図
# からは追いにくい。同じ連鎖をもう一度、順序のあるテキストとして出す。
#
# 読み方は手法ごとに違う。以前はここだけ全手法で「症状 → なぜ① → なぜ②…」に
# 揃えていたため、フィッシュボーン分析の結果画面に「なぜなぜの流れ」が出て、
# カテゴリの幅を見るはずの手法が一本道の深掘りとして読まれていた（実機で発覚）。
# 図を手法ごとに描き分けているのと同じ理由で、読み下しも手法ごとに組む。

_NUMERALS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"

OUTLINE_HEADINGS = {
    "5whys": "なぜなぜの流れ",
    "fault_tree": "否定して残った筋道",
    "fishbone": "カテゴリ別に当たった要因",
    "ecfc": "イベントの時系列と条件",
}
_DEFAULT_OUTLINE_HEADING = "因果の流れ"


def outline_heading(method_id: str | None) -> str:
    """読み下しの見出し。図の見出しと同じく、その手法の言葉で呼ぶ。"""
    return OUTLINE_HEADINGS.get(method_id or "", _DEFAULT_OUTLINE_HEADING)


def _numeral(ordinal: int) -> str:
    """1始まりの番号を丸数字に。表を超えたら最後の記号で止める
    （番号が消えるより、同じ記号でも段が続いていることが読めるほうがよい）。"""
    return _NUMERALS[min(ordinal, len(_NUMERALS)) - 1]


def _node_text(node: dict) -> str:
    """その段の内容として読ませる一文。解釈があればそれ、無ければログの原文。"""
    parts = _NodeParts(node)
    return parts.meaning or parts.message


def _outline_row(
    depth: int,
    label: str,
    node: dict | None,
    *,
    text: str = "",
    reason: str = "",
    connector: str = "",
    verdict: str = "supported",
) -> dict:
    """読み下しの1行。描画に依らないデータなので Streamlit 無しでテストできる。

    `node` が None の段（要因カテゴリの見出し・ECFCの条件）はログ行を持たない。
    その段の内容は `text` に入る。
    """
    return {
        "depth": depth,
        "label": label,
        "text": text or (_node_text(node) if node is not None else ""),
        "node": node,
        "reason": reason,
        "connector": connector,
        "verdict": verdict,
    }


def _symptom_starts(links: list[dict], supported: list[dict]) -> list[dict]:
    """結果側にしか現れない行＝症状側の端点。読み下しの起点。

    1つも無い（全体が輪に近い形）ときは最初の辺の結果側から読む。
    """
    is_cause = {_key(link["cause"]) for link in supported}
    starts: list[dict] = []
    seen: set[tuple] = set()
    for link in supported:
        key = _key(link["effect"])
        if key in is_cause or key in seen:
            continue
        seen.add(key)
        starts.append(link["effect"])
    return starts or [links[0]["effect"]]


def _walk_effect_to_cause(
    links: list[dict],
    label_of: Callable[[int, str, bool], str],
    connector_of: Callable[[str], str],
) -> list[dict]:
    """結果側から原因側へ辿る読み下し。5whys と fault_tree が共有する。

    どちらも「ある行に対して、それを引き起こした行は何か」を繰り返す構造で、
    違うのは段の呼び名だけ（なぜ①…／トップ事象・中間事象・基本事象）。
    """
    _, supported = _split_verdicts(links)
    causes_of = _group_by_effect(links)

    rows: list[dict] = []
    visited: set[tuple] = set()

    def walk(node: dict, depth: int, reason: str, verdict: str) -> None:
        node_key = _key(node)
        rows.append(
            _outline_row(
                depth,
                label_of(depth, verdict, not causes_of.get(node_key)),
                node,
                reason=reason,
                connector=connector_of(verdict),
                verdict=verdict,
            )
        )
        if verdict == "refuted" or node_key in visited:
            # 否定した候補はそこで止める（連鎖は深くしない）。既訪ノードも、
            # 同じ枝を二重に書かない。
            return
        visited.add(node_key)
        for link in causes_of.get(node_key, []):
            walk(link["cause"], depth + 1, link.get("reason", ""), link.get("verdict", "supported"))

    for start in _symptom_starts(links, supported):
        walk(start, 0, "", "supported")
    return rows


def _outline_why_chain(links: list[dict], _conditions: list[dict] | None = None) -> list[dict]:
    """5whys（および既定）：症状 → なぜ① → なぜ②…。

    この手法が課したのは深さなので、読ませたいのは「何段目の問いに何が答えたか」。
    """

    def label_of(depth: int, verdict: str, _is_leaf: bool) -> str:
        if verdict == "refuted":
            # 証拠で切り捨てた候補は「なぜ」の段には数えない。
            return "棄却した候補"
        return "症状" if depth == 0 else f"なぜ{_numeral(depth)}"

    return _walk_effect_to_cause(links, label_of, lambda v: "棄却" if v == "refuted" else "なぜ")


def _outline_fault_tree(links: list[dict], _conditions: list[dict] | None = None) -> list[dict]:
    """fault_tree：トップ事象 → 中間事象 → 基本事象、棄却した候補を添えて。

    この手法が課したのは否定なので、読ませたいのは「どの候補を証拠で消して、
    どれが残ったか」。段の呼び名は古典的なFTAの用語に揃える——それ以上原因側の
    記録が無い行が基本事象、途中の行が中間事象。
    """

    def label_of(depth: int, verdict: str, is_leaf: bool) -> str:
        if verdict == "refuted":
            return "棄却した候補"
        if depth == 0:
            return "トップ事象"
        return "基本事象" if is_leaf else "中間事象"

    return _walk_effect_to_cause(links, label_of, lambda v: "棄却" if v == "refuted" else "原因")


def _outline_fishbone(links: list[dict], _conditions: list[dict] | None = None) -> list[dict]:
    """fishbone：結果事象 → 要因カテゴリ → そのカテゴリで当たった要因。

    この手法が課したのは幅なので、一本道を遡る読み方では読めない。読ませたいのは
    「どのカテゴリを検討して、それぞれ何が出た（あるいは外れた）か」。棄却した
    要因もカテゴリの下に残す——調べて外れたという事実自体が、残った要因の説得力。
    """
    _, head = _pick_head(links)
    rows = [_outline_row(0, "結果事象", head)]
    for category, category_links in _group_by_category(links).items():
        rows.append(_outline_row(1, "要因カテゴリ", None, text=category))
        for link in category_links:
            verdict = link.get("verdict", "supported")
            rows.append(
                _outline_row(
                    2,
                    "棄却した要因" if verdict == "refuted" else "要因",
                    link["cause"],
                    reason=link.get("reason", ""),
                    connector="棄却" if verdict == "refuted" else "要因",
                    verdict=verdict,
                )
            )
    return rows


def _outline_ecfc(links: list[dict], conditions: list[dict] | None = None) -> list[dict]:
    """ecfc：イベント① → イベント② →…→ 損失事象、各イベントの条件を添えて。

    向きが他手法と逆（原因側から結果側へ、時系列に読む）。「なぜ」で遡る読み方は
    当てはまらない。以前はそれを理由に読み下しを丸ごと省いていたが、そうすると
    ECFCだけ「どのイベントにどの条件が効いたか」を図の中から読み解くしかなく、
    条件がイベント連鎖に載っていない場合は画面のどこからも辿れなかった。
    """
    sequence, timeline = _ecfc_event_sequence(links)
    reasons = ["", *[link.get("reason", "") for link in timeline]] if timeline else [""] * len(sequence)

    by_event: dict[tuple, list[dict]] = {}
    for condition in conditions or []:
        key = (condition.get("event_file"), condition.get("event_line"))
        by_event.setdefault(key, []).append(condition)

    rows: list[dict] = []
    for index, node in enumerate(sequence):
        is_loss_event = index == len(sequence) - 1 and len(sequence) > 1
        rows.append(
            _outline_row(
                0,
                "損失事象" if is_loss_event else f"イベント{_numeral(index + 1)}",
                node,
                reason=reasons[index] if index < len(reasons) else "",
                connector="この後",
            )
        )
        for condition in by_event.get(_key(node), []):
            source = condition.get("source")
            rows.append(
                _outline_row(
                    1,
                    "条件",
                    None,
                    text=f"{condition.get('text', '')}{f'（{source}）' if source else ''}",
                )
            )
    return rows


_OUTLINE_BUILDERS: dict[str, Callable[[list[dict], list[dict] | None], list[dict]]] = {
    "fault_tree": _outline_fault_tree,
    "fishbone": _outline_fishbone,
    "ecfc": _outline_ecfc,
}


def build_chain_outline(
    links: list[dict], method_id: str | None = None, conditions: list[dict] | None = None
) -> list[dict]:
    """同じ連鎖を、その手法の読み方でテキストとして並べ直す。

    `conditions` を読むのは ECFC だけ（他の手法は finish で条件を求めない）。
    未知の手法・`no_method` は既定のなぜなぜ読み下しになる。
    """
    if not links:
        return []
    builder = _OUTLINE_BUILDERS.get(method_id or "", _outline_why_chain)
    return builder(links, conditions)


def _fishbone_row_count(by_category: dict[str, list[dict]]) -> int:
    """フィッシュボーン：大骨は上側・下側に交互に振り分ける（0,2,4… が上側、
    1,3,5… が下側）ので、片側に積み上がる大骨の本数と、最も要因数の多い
    大骨の深さを足して見積もる。1本の大骨に要因が集中しているときは
    大骨の本数が多くても片側に集中しているときより高さが要る。"""
    if not by_category:
        return 1
    max_factors = max(len(items) for items in by_category.values())
    hub_count = len(by_category)
    upper_count = -(-hub_count // 2)  # ceil(n / 2)
    lower_count = hub_count // 2
    return max_factors + max(upper_count, lower_count, 1)


def estimate_height(
    links: list[dict],
    root_cause: str = "",
    method_id: str | None = None,
    conditions: list[dict] | None = None,
) -> int:
    """描画に必要な高さ(px)。`st_mermaid` は自動で伸びないため明示が要る。"""
    if not links:
        return 300

    per_row = 130 if any(link.get(side, {}).get("meaning") for link in links for side in ("cause", "effect")) else 110

    if method_id == "fault_tree":
        gate_rows = 0
        for group in _group_by_effect(links).values():
            if len(group) <= 1:
                continue
            refuted, supported = _split_verdicts(group)
            if refuted and supported:
                # OR段。生き残りが2本以上なら、その下にAND段がもう1つ挟まる。
                gate_rows += 2 if len(supported) > 1 else 1
            else:
                gate_rows += 1
        rows = len(_node_keys(links)) + gate_rows + (1 if root_cause else 0)
        return max(rows * per_row, 300)
    if method_id == "fishbone":
        # 別のROOTボックスはもう足さないので、root_cause の有無で変わらない
        # （結果事象1行ぶんの余白だけ見ておく）。
        rows = _fishbone_row_count(_group_by_category(links))
        return max(rows * per_row, 300)
    if method_id == "ecfc":
        # 図は fault_tree と同じくTDのDAG（全ノード + AND合流ゲート + 条件ノード
        # を縦に積む最悪ケース）。ゲートが立つのは支持された原因が2本以上
        # 合流する箇所だけ（否定候補を切り捨てるOR判定は無いので fault_tree より単純）。
        gate_rows = sum(
            1
            for group in _group_by_effect(links).values()
            if len(_split_verdicts(group)[1]) > 1
        )
        rows = len(_node_keys(links)) + gate_rows + len(conditions or [])
        return max(rows * per_row, 300)

    # 最悪ケース（完全な一本道）を上限として使う。分岐があれば余白になるだけ。
    rows = len(_node_keys(links)) + (1 if root_cause else 0)
    return max(rows * per_row, 300)


# --- 連鎖が無いときの最後の砦：evidence だけから並べる ------------------------
#
# 連鎖の記録（record_link）にも、打ち切り後の推定（record_links）にも至らな
# かった調査は、`causal_chain` を持たないまま結論だけを返すことがある
# （`diagnosis_source: "evidence_only_llm"` / `"fallback_heuristic"`）。
# その場合も evidence（根拠として挙げた行）自体は必ずある。図を丸ごと出さない
# と「何も調べていない」ように見えてしまうので、evidence を並べるだけの図を
# 代わりに出す。**因果は主張しない**——それが言えるならそもそも causal_chain
# に載っているはずであり、ここにあるのは「根拠として挙げた」という事実だけ。
# 矢印を使わず、他のどの図の「なぜ」矢印とも紛れない見た目にしてある。


def build_evidence_only_mermaid(evidence: list[dict]) -> str:
    """evidence の並び順のまま、因果を主張しない図にする。"""
    if not evidence:
        return ""

    edges = ["flowchart TD"]
    node_ids: list[str] = []
    for index, item in enumerate(evidence):
        node_id = f"E{index}"
        node_ids.append(node_id)
        cite = _label(citation(item), MAX_CITATION_CHARS)
        note = _label(str(item.get("note") or NO_MESSAGE), MAX_MESSAGE_CHARS)
        edges.append(f'    {node_id}["{note}<br/>{cite}"]')

    # 太い矢印や「なぜ」ラベルは因果の主張に見える。ここは根拠を並べただけ
    # なので、細い点線でつなぐだけにとどめる（矢先も付けない）。
    for cause_id, effect_id in zip(node_ids, node_ids[1:]):
        edges.append(f"    {cause_id} -.- {effect_id}")

    return "\n".join(edges)


def estimate_evidence_only_height(evidence: list[dict]) -> int:
    if not evidence:
        return 300
    return max(len(evidence) * 110, 300)
