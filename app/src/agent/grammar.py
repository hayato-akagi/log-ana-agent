from __future__ import annotations


# Ceiling on how long a single JSON string may be, in characters.
#
# An unbounded `char*` is what turns a repetition loop into a dead session. A
# small local model that gets stuck mid-string emits filler until it runs out of
# completion budget:
#
#     {"thought": "…", "tool": "list_all_files", "tool_input": {"}} ))} ))} ))} …
#
# and the reply comes back cut off mid-string — syntactically broken JSON that
# no downstream parsing can recover. A bounded repetition makes the decoder
# close the string (and therefore the object) while the reply is still valid
# JSON, so the loop sees a well-formed action it can reject and move on from
# rather than a protocol error. The cost of the bound is a clipped string in the
# rare case a legitimate one is this long, which is strictly the better failure.
MAX_STRING_CHARS = 400
# `thought` is one sentence of reasoning, not a payload: capping it tighter ends
# a runaway sooner, and nothing downstream reads more than the first line of it.
MAX_THOUGHT_CHARS = 200
# Whitespace is a repetition too. An unbounded `[ \t\n]*` let a real run emit
# `  \n  \n  \n …` until it hit the completion limit, and the reply came back
# cut off before the JSON had even started. Bounded, the decoder has to move on
# to a real token. Generous enough for any pretty-printing a model does.
MAX_WHITESPACE_CHARS = 32


def _bounded_string_rule(rule_name: str, max_chars: int) -> str:
    return f'{rule_name} ::= "\\"" char{{0,{max_chars}}} "\\""'


_JSON_VALUE_RULES = "\n\n".join(
    [
        _bounded_string_rule("string", MAX_STRING_CHARS),
        f"""
json-value ::= object | array | string | number | "true" | "false" | "null"
object     ::= "{{" ws (pair (ws "," ws pair)*)? ws "}}"
pair       ::= string ws ":" ws json-value
array      ::= "[" ws (json-value (ws "," ws json-value)*)? ws "]"
char       ::= [^"\\\\\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt] | "u" hex hex hex hex)
number     ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? (("e" | "E") ("+" | "-")? [0-9]+)?
hex        ::= [0-9a-fA-F]
ws         ::= [ \\t\\n]{{0,{MAX_WHITESPACE_CHARS}}}
""".strip(),
    ]
)


def build_enum_rule(rule_name: str, values: list[str]) -> str:
    alternatives = " | ".join(f'"\\"{value}\\""' for value in values)
    return f"{rule_name} ::= {alternatives}"


# `finish` の tool_input だけは形まで文法で縛る。
#
# `tool_input` を json-value のままにしていたとき、実機のモデルは結論を配列や
# 文字列で返し、3回差し戻しても直せずに調査が結論なしで終わった（そのときの
# thought には答えが書いてあった——書けなかったのは JSON の形だけ）。ツール
# 呼び出しを文法で強制しているのと同じ理由で、唯一の成果物である finish の形も
# 生成できない状態にしておく。
#
# キーの順序は FINISH_SCHEMA（rca_finish.py）と同じ root_cause → evidence →
# summary → solution に固定する。GBNF で順不同を書くと組み合わせが爆発するうえ、
# プロンプトで示しているスキーマと並びが違うとモデルが迷う。
#
# ECFC 用の拡張形（conditions 付き）とは、この4フィールドと evidence の規則を
# そのまま共有する。2つの文法を並べて書いていたとき、同じ規則が2箇所に写されて
# いた——evidence の形を直すのに2箇所直す必要がある状態は、片方だけ直せば
# 手法によって finish の形が違うという最も分かりにくい壊れ方になる。
_FINISH_FIELDS = (
    '"\\"root_cause\\"" ws ":" ws string ws "," '
    'ws "\\"evidence\\"" ws ":" ws evidence-array ws "," '
    'ws "\\"summary\\"" ws ":" ws string ws "," '
    'ws "\\"solution\\"" ws ":" ws string'
)

# conditions は末尾に置く。出力が完了トークン上限で切れたとき、失われるのが
# 結論（root_cause / solution）ではなく補足である側にしておく。
_CONDITIONS_FIELD = ' ws "," ws "\\"conditions\\"" ws ":" ws condition-array'

_EVIDENCE_RULES = """
evidence-array ::= "[" ws evidence-item (ws "," ws evidence-item)* ws "]"
evidence-item  ::= "{" ws "\\"source_file\\"" ws ":" ws string ws "," ws "\\"line_no\\"" ws ":" ws number (ws "," ws "\\"note\\"" ws ":" ws string)? ws "}"
""".strip()

# `condition-array` は空配列を許す——条件が思い当たらない場合があるため、
# evidence-array と違って1件以上を強制しない。
_CONDITION_RULES = """
condition-array ::= "[" ws (condition-item (ws "," ws condition-item)*)? ws "]"
condition-item  ::= "{" ws "\\"text\\"" ws ":" ws string ws "," ws "\\"source\\"" ws ":" ws string ws "," ws "\\"event_file\\"" ws ":" ws string ws "," ws "\\"event_line\\"" ws ":" ws number ws "}"
""".strip()


def _finish_input_rules(with_conditions: bool) -> str:
    fields = _FINISH_FIELDS + (_CONDITIONS_FIELD if with_conditions else "")
    rules = [f'finish-input   ::= "{{" ws {fields} ws "}}"', _EVIDENCE_RULES]
    if with_conditions:
        rules.append(_CONDITION_RULES)
    return "\n".join(rules)


def build_action_grammar(
    tool_names: list[str], terminal_tool: str = "finish", finish_conditions: bool = False
) -> str:
    """GBNF root: {"thought": string, "tool": <enum>, "tool_input": …}。

    terminal_tool はそのフェーズを終わらせる唯一のツール。連鎖構築フェーズでは
    "end_chain"、根本原因推定フェーズでは "finish"。文法に載っていないツールは
    そもそも生成できないので、フェーズの境界は構造的に守られる。

    `finish` が載る文法では、その tool_input を `finish-input`（root_cause /
    evidence / summary / solution、`finish_conditions=True` なら conditions も）
    に固定する。観察ツールの tool_input は形がツールごとに違うので json-value
    のまま。
    """
    observation_tools = [name for name in tool_names if name != "finish"]
    has_finish = terminal_tool == "finish" or "finish" in tool_names
    if terminal_tool != "finish":
        observation_tools.append(terminal_tool)

    branches = []
    rules = []
    if observation_tools:
        branches.append("tool-action")
        rules.append(build_enum_rule("tool-enum", observation_tools))
        rules.append(
            'tool-action ::= "\\"tool\\"" ws ":" ws tool-enum ws "," '
            'ws "\\"tool_input\\"" ws ":" ws json-value'
        )
    if has_finish:
        branches.append("finish-action")
        rules.append(
            'finish-action ::= "\\"tool\\"" ws ":" ws "\\"finish\\"" ws "," '
            'ws "\\"tool_input\\"" ws ":" ws finish-input'
        )
        rules.append(_finish_input_rules(finish_conditions))

    root_rule = (
        'root ::= ws "{" ws "\\"thought\\"" ws ":" ws thought-string ws "," ws '
        f'({" | ".join(branches)}) ws "}}" ws'
    )
    thought_rule = _bounded_string_rule("thought-string", MAX_THOUGHT_CHARS)
    return "\n\n".join([root_rule, *rules, thought_rule, _JSON_VALUE_RULES])


def build_classification_grammar() -> str:
    """GBNF root: {"format": "structured"|"fixed_format"|"freeform", "rationale": string}."""
    format_enum_rule = build_enum_rule("format-enum", ["structured", "fixed_format", "freeform"])
    root_rule = (
        'root ::= ws "{" ws "\\"format\\"" ws ":" ws format-enum ws "," '
        'ws "\\"rationale\\"" ws ":" ws string ws "}" ws'
    )
    return "\n\n".join([root_rule, format_enum_rule, _JSON_VALUE_RULES])
