from __future__ import annotations

from dataclasses import dataclass
import json

from agent.fallback_diagnosis import (
    build_evidence_only_messages,
    build_fallback_diagnosis,
    collect_kb_excerpts,
    collect_trouble_rows,
    format_trouble_lines,
)
from agent.grammar import build_action_grammar
from agent.llm_client import LlmClient, LlmProtocolError
from agent.method_progress import MethodProgress, build_method_progress
from agent.rca_finish import (
    KB_CITATION_NOTE,
    ROOT_CAUSE_RULE,
    SOLUTION_RULE,
    attach_chain,
    is_valid_finish,
    quotes_a_log_line,
    request_messages,
    system_prompt,
)
from agent.tools_base import END_CHAIN_TOOL, KB_TOOL, ToolRegistry
from storage.trace_store import TraceStore
from text_format import citation


@dataclass
class ReactLoopConfig:
    max_steps: int = 12
    duplicate_strike_limit: int = 2
    # How many unparseable completions in a row the run tolerates before it is
    # cut off. A single one is routine on a small local model (a repetition loop
    # that overran the completion budget, a stray token before the JSON), and it
    # says nothing about whether the investigation itself is going anywhere —
    # so it costs a turn, not the session. Consecutive: any successful
    # completion resets the count.
    llm_error_strike_limit: int = 2
    # 根本原因推定フェーズの持ち step 数。連鎖はもう固定されており、ここで
    # やるのは推定と、必要なら知識ベースの参照だけなので、探索フェーズほどの
    # 予算は要らない。
    root_cause_max_steps: int = 4
    # How many of the most recent (assistant, observation) turn-pairs to actually
    # send to the LLM, beyond the system prompt + initial observation. Small local
    # models often have small context windows (e.g. 4096 tokens); sending the full,
    # unbounded conversation history eventually overflows it. Full history is kept
    # internally regardless, and every request actually sent is still recorded
    # verbatim in trace_store — only what's sent to the LLM is windowed.
    # Kept deliberately small: this and max_observation_chars compound (worst
    # case is max_history_turns * max_observation_chars), and a 4096-token model
    # still overflowed at 6 turns * 3000 chars in real testing.
    max_history_turns: int = 3
    # Caps a single observation's size (characters) in what's fed back to the LLM.
    # A single large tool result (e.g. list_all_files over a zip with many files)
    # can overflow a small context window by itself, regardless of history
    # windowing. trace_store still gets the full, untruncated observation.
    max_observation_chars: int = 600
    # The initial observation is pinned by _windowed_messages and so rides in
    # *every* request for the whole session — it is the one payload that never
    # ages out. Left uncapped it dominated the context (4,127 chars measured on
    # a real run, against a 4096-token window) and pushed the final forced
    # finish over the limit. It gets a larger allowance than a mid-loop
    # observation, since it carries the entry file's error lines, but not an
    # unbounded one.
    initial_observation_chars_multiplier: int = 3
    # 1ターンの行動に許す出力トークン。書かせるのは thought とツール1回分の
    # tool_input だけなので、これで足りる。
    action_completion_tokens: int = 512
    # 複数の要素をまとめて書かせる呼び出しに許す出力トークン。record_links の
    # links 配列と、finish の root_cause + summary + evidence 配列 + solution が
    # これにあたる。実測（llama.cpp / gemma-2-2b / n_ctx=4096）で、512では因果
    # 2本目の effect_file を書いている途中でJSONが切れ、連鎖が0本になって図が
    # 出なかった。1本あたりファイルパス2つ（`log_0020/controller/main.log` の
    # ような長さ）と日本語の reason を書くため、行動1回分の予算では足りない。
    # solution 追加分として +256、ECFC の conditions（条件2〜3件、各 text/source/
    # event_file/event_line）追加分として、さらに +256 を上乗せしてある。
    summary_completion_tokens: int = 1536


# Character-based, not token-based, since there's no tokenizer available
# (stdlib-only client). Empirically ~1.7 chars/token was observed with mixed
# Japanese/English/JSON content; deliberately using a smaller, more
# conservative ratio here so the derived budget errs on the safe side.
CHARS_PER_TOKEN_ESTIMATE = 1.5
OBSERVATION_BUDGET_SAFETY_MARGIN = 0.85
MIN_OBSERVATION_CHARS = 300


def compute_observation_budget(
    context_size: int,
    system_prompt_chars: int,
    completion_tokens: int = ReactLoopConfig.summary_completion_tokens,
    max_history_turns: int = 3,
    method_progress_chars: int = 0,
) -> int:
    """Derive a safe max_observation_chars from the model's actual (or
    manually configured) context size and the real system prompt length,
    instead of a fixed value hand-tuned for one specific model. Scales up
    automatically for larger-context models, and down for smaller ones.

    The reservation is the *largest* completion the session can ask for
    (`summary_completion_tokens`), not the per-turn one: the finish that has to
    fit is exactly the one that writes a root_cause, a summary and an evidence
    list, and it is issued against the same conversation the observations were
    accumulating into.

    method_progress_chars reserves room for the RCA method's progress hint,
    which rides along with every observation (0 for no_method)."""
    available_tokens = max(context_size - completion_tokens, 256)
    available_chars = int(available_tokens * CHARS_PER_TOKEN_ESTIMATE * OBSERVATION_BUDGET_SAFETY_MARGIN)
    remaining_for_history = available_chars - system_prompt_chars - 500
    per_observation = remaining_for_history // max(max_history_turns * 2, 1)
    return max(per_observation - method_progress_chars, MIN_OBSERVATION_CHARS)


@dataclass
class ReactLoopResult:
    session_id: str
    # completed | inconclusive_step_limit | inconclusive_duplicate
    # | inconclusive_llm_error | error
    status: str
    final_result: dict | None
    steps_executed: int
    # Snapshot of the RCA method's own progress state (the recorded causal
    # links). Empty for no_method, which has no record tool.
    method_progress: dict | None = None


# finish の契約を満たさない結論を却下するときの文言。単相（no_method）と
# 根本原因推定フェーズの両方が同じ理由で却下するので、出どころは1つ。
INCOMPLETE_FINISH_REASON = "finish には空でない root_cause・evidence・summary・solution が必要です"

TOOL_INPUT_SHAPE_INSTRUCTION = (
    "tool_input はJSONオブジェクト（`{...}`）で指定してください。"
    "配列や文字列は受け付けません。ツールが要求するキーを持つオブジェクトにしてください。"
)

LLM_ERROR_RETRY_INSTRUCTION = (
    "直前の応答が有効なJSONとして読めませんでした"
    "（同じ文字の繰り返しなどで出力が途中で切れた可能性があります）。"
    "thought は1文に短くまとめ、thought・tool・tool_input だけを持つJSONオブジェクトを1個だけ、"
    "前後に余計な文字を付けずに出力してください。"
)

ROOT_CAUSE_SYSTEM_PROMPT = system_prompt(
    "証拠集めのフェーズは終わっています。以下は、調査が実際にログから抽出し、"
    "1本ずつ根拠を確かめて繋いだエラー行の因果連鎖です。"
)

ROOT_CAUSE_INSTRUCTION = (
    "この連鎖の最も原因側にある行が、なぜ起きたのかを推定してください。"
    "連鎖はログに現れた事象だけで構成されており、根本原因はログに直接現れていない可能性があります。"
    f"装置固有情報や過去事例が必要なら {KB_TOOL} で調べられます。"
    'そのうえで tool="finish" で結論を出してください。\n'
    f"{ROOT_CAUSE_RULE}\n"
    "summary には、連鎖のどこからどう推定したのかを書くこと。"
    "連鎖と抜粋から言えない内容を推測で書いてはいけません。\n"
    f"{SOLUTION_RULE}\n"
    "evidence には、連鎖に含まれる行のうち判断に効いたものを挙げること。"
    f"{KB_CITATION_NOTE}"
)

# ECFC だけ finish に追加で求める。ログに現れない事実（設定値・未適用の修正・
# 周知の不足など）を扱えるのはこのフェーズだけであり、条件の唯一の出どころ。
CONDITIONS_INSTRUCTION = (
    "\nconditions には、連鎖のイベントを**成立させていた状態・前提**を挙げること"
    "（例：「リトライ回数が0に設定されていた」「既知バグの修正が未適用だった」"
    "「点検チェックリストに該当項目が無かった」）。"
    "イベント（何が起きたか）ではなく条件（どういう状態だったから起きえたか）を書くこと。\n"
    "text に条件そのもの、source にそれが分かる出どころ（設定ファイル名・装置固有情報・過去事例など）、"
    "event_file / event_line にその条件が効いたイベントの行を、連鎖に載っている "
    "(source_file, line_no) から選んで書くこと。\n"
    "条件は装置固有情報・過去事例・連鎖から言えるものだけにする。思い当たらなければ空リストでよい。"
)

INFER_LINKS_SYSTEM_PROMPT = system_prompt(
    "以下は、打ち切られた調査が実際にログから抽出した異常行です。"
)

INFER_LINKS_INSTRUCTION = (
    "これらの行のうち、どの行がどの行を引き起こしたと考えられるかを判断し、因果の連鎖を組んでください。"
    "時刻の前後、コンポーネントの関係、メッセージの内容から**状況として因果があると考えられるなら繋いで"
    "構いません**（確証までは不要ですが、そう考えた理由を reason に書くこと）。"
    "因果があるとは言えない行は繋がなくて構いません。"
    'tool="record_links" で links に1本ずつ挙げること。'
    "cause_file / cause_line / effect_file / effect_line には、下記の行のものをそのまま使うこと。"
    # 1本あたりファイルパスを2つ書くため、出力は本数に比例して伸びる。書き切る前に
    # 出力上限で切れるとJSONとして読めず、連鎖が丸ごと0本になる（実測）。
    # 全部入りで切れるより、確度の高い数本が残るほうがよい。
    "最も確からしいものから最大5本まで。reason は40字以内で簡潔に書くこと。"
)


def _chain_phase_instruction(status: str) -> str:
    if status == "inconclusive_duplicate":
        return (
            "同じツール呼び出しが繰り返され、これ以上新しい情報は得られていません。"
            "収集済みの連鎖が出揃ったものとして結論を出してください。"
        )
    return "調査を打ち切ります。未調査の範囲が残っている可能性があります。"


# --- フェーズの実行 --------------------------------------------------------


@dataclass
class PhaseResult:
    """1フェーズの終わり方。

    reason: "terminal"（そのフェーズを終わらせるツールが受理された）
            | "step_limit" | "duplicate" | "llm_error"
    """

    reason: str
    terminal_input: dict | None
    steps_executed: int
    last_error: str = ""


def _run_phase(
    *,
    session_id: str,
    messages: list[dict],
    grammar: str,
    terminal_tool: str,
    max_steps: int,
    first_step_no: int,
    config: ReactLoopConfig,
    tool_registry: ToolRegistry,
    progress: MethodProgress,
    llm_client: LlmClient,
    trace_store: TraceStore,
    observations: list[dict],
    tool_calls: list[str],
    seen_signatures: dict[tuple, int],
    accept_terminal,
    attach_hint: bool,
    completion_tokens: int,
) -> PhaseResult:
    """Thought/Action/Observation ループ本体。フェーズ1とフェーズ2で共有する。

    フェーズの違いは、文法に載るツール（`terminal_tool` を含む）と、
    `accept_terminal` が終了要求をどう審査するかだけ。制御フローを2本持つと、
    重複検出・応答不正からの復帰・観察結果の切り詰めといった耐性の仕組みを
    片方だけ直す事故が起きる。

    `completion_tokens` だけはフェーズごとに変える。探索フェーズが書くのは
    ツール1回分の tool_input だが、結論フェーズが書くのは root_cause と
    summary と evidence 配列で、必要な出力量が桁で違う。
    """
    duplicate_strikes = 0
    llm_error_strikes = 0
    steps_executed = 0
    last_error = ""
    step_no = first_step_no - 1

    # 1手の後始末は「トレースに記録する」と「観測をモデルに投げ返す」の2つだけ。
    # 却下3種（tool_input の形不正／終了要求の却下／重複）と通常実行の4分岐が
    # まったく同じ手順を踏むので、分岐ごとに写さずここに1つずつ置く。
    def record(
        *,
        thought: str,
        tool: str,
        tool_input: dict,
        observation: dict,
        full_prompt_sent: str,
        llm_response: str,
        is_duplicate: bool = False,
    ) -> None:
        nonlocal steps_executed
        trace_store.record_step(
            session_id=session_id,
            step_no=step_no,
            thought=thought,
            tool=tool,
            tool_input=tool_input,
            observation=observation,
            full_prompt_sent=full_prompt_sent,
            llm_response=llm_response,
            is_duplicate=is_duplicate,
        )
        steps_executed += 1

    def feed_back(reply: dict, observation: dict) -> None:
        messages.append({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)})
        messages.append(
            _observation_message(observation, progress, config.max_observation_chars, attach_hint)
        )

    for offset in range(max_steps):
        step_no = first_step_no + offset
        try:
            parsed, request_payload, llm_response = llm_client.complete_json(
                _windowed_messages(messages, config.max_history_turns),
                grammar,
                max_tokens=completion_tokens,
            )
        except LlmProtocolError as exc:
            # An unreadable completion used to end the run then and there,
            # throwing away every observation already collected and showing the
            # user a raw parse error. It is treated like a duplicate call
            # instead: recorded, fed back so the model can correct itself, and
            # only fatal once it keeps happening.
            llm_error_strikes += 1
            last_error = str(exc)
            observation = {"error": last_error, "instruction": LLM_ERROR_RETRY_INSTRUCTION}
            record(
                thought="",
                tool="llm_error",
                tool_input={},
                observation=observation,
                full_prompt_sent="",
                llm_response="",
            )
            if llm_error_strikes > config.llm_error_strike_limit:
                return PhaseResult("llm_error", None, steps_executed, last_error)
            messages[:] = _append_user_turn(messages, {"llm_error": observation})
            continue

        if llm_error_strikes:
            _clear_llm_error(messages)
            llm_error_strikes = 0

        thought = parsed.get("thought", "")
        tool = parsed.get("tool", "")
        tool_input = parsed.get("tool_input", {})
        full_prompt_sent = json.dumps(request_payload, ensure_ascii=False)

        if not isinstance(tool_input, dict):
            # 文法は tool_input を任意のJSON値として許すので、配列や文字列も
            # 生成され得る。ツール実行も終了審査もオブジェクトを前提にしており、
            # そのまま通すと調査全体が例外で落ちる（実機で発生）。1手を使って
            # 却下し、形を指示して投げ返す。
            last_error = TOOL_INPUT_SHAPE_INSTRUCTION
            observation = {"error": last_error}
            record(
                thought=thought,
                tool=tool,
                tool_input={"malformed_tool_input": tool_input},
                observation=observation,
                full_prompt_sent=full_prompt_sent,
                llm_response=llm_response,
            )
            feed_back(parsed, observation)
            continue

        if tool == terminal_tool:
            # 最後の1手は無条件に受け付ける。却下だけで予算を使い切らせない。
            is_last_step = offset >= max_steps - 1
            accepted, reason, accepted_input = accept_terminal(tool_input, is_last_step)
            record(
                thought=thought,
                tool=tool,
                tool_input=accepted_input if accepted else tool_input,
                observation={"finished": True} if accepted else {"error": reason},
                full_prompt_sent=full_prompt_sent,
                llm_response=llm_response,
            )
            if accepted:
                return PhaseResult("terminal", accepted_input, steps_executed)
            last_error = reason
            feed_back(parsed, {"error": reason})
            continue

        signature = _tool_signature(tool, tool_input, tool_registry)
        if signature in seen_signatures:
            duplicate_strikes += 1
            observation = {
                "duplicate": True,
                "message": "重複したツール呼び出しです。新しい情報はありません",
                "tool": tool,
                "tool_input": tool_input,
            }
            record(
                thought=thought,
                tool=tool,
                tool_input=tool_input,
                observation=observation,
                full_prompt_sent=full_prompt_sent,
                llm_response=llm_response,
                is_duplicate=True,
            )
            if duplicate_strikes > config.duplicate_strike_limit:
                return PhaseResult("duplicate", None, steps_executed, last_error)
            feed_back(parsed, observation)
            continue

        seen_signatures[signature] = 1
        if tool in progress.tool_names():
            observation = progress.record(tool_input)
        else:
            observation = tool_registry.dispatch(tool, tool_input)
        observations.append(observation)
        tool_calls.append(tool)
        # 手法が「まだ遡れる先が残っているか」を判定できるよう、観測できた
        # 異常行を最新の状態で渡す。終了条件を段数ではなく証拠で決めるための材料。
        progress.note_observed_rows(collect_trouble_rows(observations))
        record(
            thought=thought,
            tool=tool,
            tool_input=tool_input,
            observation=observation,
            full_prompt_sent=full_prompt_sent,
            llm_response=llm_response,
        )
        feed_back(parsed, observation)

    return PhaseResult("step_limit", None, steps_executed, last_error)


def run_investigation(
    *,
    session_id: str,
    rca_method_id: str,
    system_prompt: str,
    zip_name: str,
    entry_file: str,
    entry_observation: dict,
    tool_registry: ToolRegistry,
    llm_client: LlmClient,
    trace_store: TraceStore,
    config: ReactLoopConfig | None = None,
    resolve_line=None,
    root_cause_system_prompt: str = "",
) -> ReactLoopResult:
    """2段構えの調査。

    フェーズ1「連鎖構築」は、ログから抽出したエラー行どうしを遡れなくなるまで
    繋ぐことだけをする。根本原因は書かせない（文法に finish が載っていない）。
    フェーズ2「根本原因推定」は、確定した連鎖と知識ベースだけを入力に結論を出す。

    分ける理由は、証拠集めと推論を同じターンで求めると、モデルが最初に見えた
    エラー行を根本原因として断定して探索をやめてしまうため。連鎖を伸ばしきる
    ことと、そこから何が言えるかは別の作業として扱う。

    `no_method` は対照群なので分割しない。段階そのものが手順の足場であり、
    与えると「手法なし」との比較が成立しなくなる。
    """
    config = config or ReactLoopConfig()
    progress = build_method_progress(rca_method_id, resolve_line)

    trace_store.create_session(session_id, rca_method_id, zip_name, entry_file)

    initial_payload: dict = {
        "initial_observation": _trim_initial_observation(
            entry_observation,
            config.max_observation_chars * config.initial_observation_chars_multiplier,
        ),
        "entry_file": entry_file,
    }
    initial_hint = progress.hint()
    if initial_hint is not None:
        initial_payload["method_progress"] = initial_hint

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(initial_payload, ensure_ascii=False)},
    ]

    seen_signatures: dict[tuple, int] = {}
    seen_signatures[("open_file", json.dumps({"relative_path": entry_file}, sort_keys=True))] = 1

    observations: list[dict] = [entry_observation]
    tool_calls: list[str] = []

    two_phase = progress.has_record_tool
    terminal_tool = END_CHAIN_TOOL if two_phase else "finish"

    def accept_phase_one(tool_input: dict, is_last_step: bool):
        if two_phase:
            ok, reason = (True, "") if is_last_step else progress.check_ready()
            return ok, reason, tool_input
        # no_method は単相。ここで出てくる finish がそのまま結論になる。
        if is_valid_finish(tool_input):
            return True, "", tool_input
        return False, f"{INCOMPLETE_FINISH_REASON}。調査を継続します", tool_input

    phase_one = _run_phase(
        session_id=session_id,
        messages=messages,
        grammar=build_action_grammar(
            [*tool_registry.names(), *progress.tool_names()], terminal_tool
        ),
        terminal_tool=terminal_tool,
        max_steps=config.max_steps,
        first_step_no=1,
        config=config,
        tool_registry=tool_registry,
        progress=progress,
        llm_client=llm_client,
        trace_store=trace_store,
        observations=observations,
        tool_calls=tool_calls,
        seen_signatures=seen_signatures,
        accept_terminal=accept_phase_one,
        attach_hint=True,
        # no_method は単相で、このフェーズの finish がそのまま結論になる。
        # 結論を書き切れる予算が要る。
        completion_tokens=(
            config.action_completion_tokens if two_phase else config.summary_completion_tokens
        ),
    )
    steps_executed = phase_one.steps_executed

    if not two_phase:
        if phase_one.reason == "terminal":
            return _finish_run(
                session_id, "completed", phase_one.terminal_input, steps_executed, progress, trace_store
            )
        return _cut_off(
            session_id=session_id,
            messages=messages,
            config=config,
            tool_registry=tool_registry,
            llm_client=llm_client,
            trace_store=trace_store,
            progress=progress,
            step_no=steps_executed + 1,
            observations=observations,
            tool_calls=tool_calls,
            status=_status_for(phase_one.reason),
            steps_executed=steps_executed,
            error_result={"error": phase_one.last_error} if phase_one.last_error else None,
        )

    # 連鎖が1本も記録されないまま終わった場合、観測行から因果を推定して組み直す。
    # 時刻順に並べただけで終わらせると、どの事象がどれを引き起こしたのかという
    # 調査の本体が読み手に丸投げになる。
    if not progress.chain.links:
        steps_executed += _infer_chain_from_observations(
            session_id=session_id,
            observations=observations,
            progress=progress,
            llm_client=llm_client,
            trace_store=trace_store,
            step_no=steps_executed + 1,
            config=config,
        )

    # 連鎖が固まったところで、ノード1行ずつの意味を日本語にする。連鎖の形だけでは
    # 「どのログ行がどのログ行を引き起こしたか」しか読めず、なぜなぜ分析として
    # 何がどう連なっているのかは読み手が原文から読み解くことになる。
    steps_executed += _explain_chain_nodes(
        session_id=session_id,
        progress=progress,
        llm_client=llm_client,
        trace_store=trace_store,
        step_no=steps_executed + 1,
        config=config,
    )

    # --- フェーズ2：根本原因推定 -------------------------------------------
    phase_two, phase_two_steps = _run_root_cause_phase(
        session_id=session_id,
        config=config,
        tool_registry=tool_registry,
        progress=progress,
        llm_client=llm_client,
        trace_store=trace_store,
        observations=observations,
        tool_calls=tool_calls,
        first_step_no=steps_executed + 1,
        chain_phase_reason=phase_one.reason,
        system_prompt=root_cause_system_prompt or ROOT_CAUSE_SYSTEM_PROMPT,
    )
    steps_executed += phase_two_steps

    if phase_two is not None:
        status = "completed" if phase_one.reason == "terminal" else _status_for(phase_one.reason)
        return _finish_run(
            session_id,
            status,
            attach_chain(phase_two, progress.chain.snapshot()),
            steps_executed,
            progress,
            trace_store,
        )

    # 連鎖はあるのに結論が出せなかった。観測済みの証拠だけの経路へ落とす。
    return _cut_off(
        session_id=session_id,
        messages=messages,
        config=config,
        tool_registry=tool_registry,
        llm_client=llm_client,
        trace_store=trace_store,
        progress=progress,
        step_no=steps_executed + 1,
        observations=observations,
        tool_calls=tool_calls,
        status=_status_for(phase_one.reason),
        steps_executed=steps_executed,
        error_result={"error": phase_one.last_error} if phase_one.last_error else None,
        skip_conversation_retry=True,
    )


def _status_for(phase_reason: str) -> str:
    return {
        "terminal": "completed",
        "duplicate": "inconclusive_duplicate",
        "llm_error": "inconclusive_llm_error",
    }.get(phase_reason, "inconclusive_step_limit")


def _record_llm_failure(
    *,
    trace_store: TraceStore,
    session_id: str,
    step_no: int,
    thought: str,
    tool: str,
    observation: dict,
    messages: list[dict],
) -> None:
    """応答が読めなかった単発要求を1手として記録する。

    記録しないと管理画面では「そのステップが存在しない」ようにしか見えず、
    なぜ結果が出なかったのかを辿れない。送ったプロンプトは残す。
    """
    trace_store.record_step(
        session_id=session_id,
        step_no=step_no,
        thought=thought,
        tool=tool,
        tool_input={},
        observation=observation,
        full_prompt_sent=json.dumps(messages, ensure_ascii=False),
        llm_response="",
    )


def _kb_excerpts_for(tool_registry: ToolRegistry, rows: list[dict]) -> list[dict]:
    """観測行のエラーコードで装置固有情報・過去事例を引いておく。

    モデルに `kb_search` を選ばせずコード側で引く経路が2つある（根本原因推定の
    下調べと、打ち切り時の証拠のみの再依頼）。どちらも「1コードあたり2件」で
    引くので、件数もここに1つだけ置く。
    """
    if KB_TOOL not in tool_registry.names():
        return []
    return collect_kb_excerpts(
        lambda query: tool_registry.dispatch(KB_TOOL, {"query": query, "limit": 2}), rows
    )


EXPLAIN_NODES_SYSTEM_PROMPT = system_prompt(
    "以下は、調査が組み立てた因果連鎖に含まれるログ行です。"
)

EXPLAIN_NODES_INSTRUCTION = (
    "それぞれの行が装置に何が起きたことを示しているのかを、日本語の一文で説明してください。"
    "ログの原文を書き写すのではなく、エラーコードや数値が意味する状態を言葉にすること"
    "（例: 「制御周期が上限の2.3倍に伸びていた」「関節J1が定格の何倍もの負荷を受けた」）。"
    'tool="explain_nodes" の tool_input を {"ファイル名:行番号": "説明"} の形にすること。'
    "キーは下記の id をそのまま使い、説明は40字以内で簡潔に書くこと。"
    "分からない行は無理に説明せず省いて構いません。"
)


def _node_meanings(tool_input: object) -> dict[str, str]:
    """`explain_nodes` の tool_input から `file:line` → 説明 の対応を取り出す。

    文法は tool_input を任意のJSON値として許すので、指示した辞書のほかに
    `[{"id": ..., "meaning": ...}]` の形でも返ってくる。どちらも読む。
    """
    meanings: dict[str, str] = {}
    if isinstance(tool_input, dict):
        for key, value in tool_input.items():
            if isinstance(key, str) and isinstance(value, str):
                meanings[key] = value
    elif isinstance(tool_input, list):
        for item in tool_input:
            if not isinstance(item, dict):
                continue
            key = item.get("id") or item.get("node") or item.get("line")
            value = item.get("meaning") or item.get("explanation") or item.get("description")
            if isinstance(key, str) and isinstance(value, str):
                meanings[key] = value
    return meanings


def _explain_chain_nodes(
    *,
    session_id: str,
    progress: MethodProgress,
    llm_client: LlmClient,
    trace_store: TraceStore,
    step_no: int,
    config: ReactLoopConfig,
) -> int:
    """固まった連鎖のノード1行ずつに、日本語の解釈を付ける。

    連鎖の形だけでは「どのログ行がどのログ行を引き起こしたか」しか読めない。
    ノードに載っているのは `ALM-JNT-OVR Joint load exceeded limit at axis=J1:
    torque=5859.15Nm > limit=8.80Nm` のような原文で、なぜなぜ分析として何が
    どう連なっているのかは、読み手が毎行それを解読して初めて分かる。

    記録時ではなくここで訊く理由は2つ。探索中のモデルに書くことを増やすと
    記録ツール自体が呼ばれなくなる（実機で確認済みの弱点）ことと、連鎖全体を
    見てからのほうが1行の意味を正しく置けること——後ろの行を知ってから前の行を
    解釈できる。

    失敗しても調査は続ける。解釈は読みやすさのためのもので、連鎖と結論はこれが
    無くても成り立つ。
    """
    nodes = progress.chain.nodes()
    if not nodes:
        return 0

    payload = {
        "chain_nodes": [
            {
                "id": citation(node),
                "timestamp": node.get("timestamp") or "",
                "level": str(node.get("level") or "").upper(),
                "message": node.get("message") or "",
            }
            for node in nodes
        ],
        "instruction": EXPLAIN_NODES_INSTRUCTION,
    }
    messages = request_messages(EXPLAIN_NODES_SYSTEM_PROMPT, payload)

    try:
        parsed, request_payload, llm_response = llm_client.complete_json(
            messages,
            build_action_grammar([], "explain_nodes"),
            max_tokens=config.summary_completion_tokens,
        )
    except LlmProtocolError as exc:
        _record_llm_failure(
            trace_store=trace_store,
            session_id=session_id,
            step_no=step_no,
            thought="連鎖に含まれる各ログ行の意味を言葉にする",
            tool="explain_nodes",
            observation={"explained": 0, "error": str(exc)},
            messages=messages,
        )
        return 1

    meanings = _node_meanings(parsed.get("tool_input"))
    annotated = progress.chain.annotate(meanings)
    trace_store.record_step(
        session_id=session_id,
        step_no=step_no,
        thought=parsed.get("thought", ""),
        tool="explain_nodes",
        tool_input=meanings,
        observation={"nodes": len(nodes), "explained": annotated},
        full_prompt_sent=json.dumps(request_payload, ensure_ascii=False),
        llm_response=llm_response,
    )
    return 1


def _proposed_links(tool_input: object) -> list[dict]:
    """`record_links` の tool_input から因果の候補を取り出す。

    文法は tool_input を任意のJSON値として許しているので、指示した
    `{"links": [...]}` ではなく配列そのものが返ってくる（実機で観測）。連鎖を
    書かせる唯一の機会なので、読める形はすべて読む。ここで取りこぼすと、
    推定できていた連鎖が丸ごと消えて図の無い結果になる。
    """
    if isinstance(tool_input, dict):
        candidates = tool_input.get("links")
        # 1本だけをオブジェクトで返す形も受ける。
        if candidates is None and "cause_file" in tool_input:
            candidates = [tool_input]
    else:
        candidates = tool_input
    if not isinstance(candidates, list):
        return []
    return [link for link in candidates if isinstance(link, dict)]


def _infer_chain_from_observations(
    *,
    session_id: str,
    observations: list[dict],
    progress: MethodProgress,
    llm_client: LlmClient,
    trace_store: TraceStore,
    step_no: int,
    config: ReactLoopConfig,
) -> int:
    """連鎖が1本も記録されないまま終わった調査を、観測行から組み直す。

    手法ありの調査で `record_link` が一度も呼ばれないことは実機で起きる。その
    まま時刻順に並べて終わらせると、出てくるのは「いつ何が出たか」だけで、
    どの事象がどの事象を引き起こしたのかは読み手が自分で考えることになる。
    調査の目的からするとそこが本体なので、観測行を渡して**因果があるかどうかを
    判断させる**。1本ずつ確かめたわけではないので、記録には `inferred` を付けて
    区別する。

    確証は求めない。時刻の前後・コンポーネントの関係・内容から状況として言える
    なら繋いでよい、という基準にしてある。ここは既に打ち切られた調査の後処理で、
    厳密さを求めて空を返すより、根拠付きの推定を出すほうが読み手の役に立つ。
    """
    rows = collect_trouble_rows(observations)
    if len(rows) < 2:
        return 0

    payload = {
        "observed_trouble_lines": format_trouble_lines(rows),
        "instruction": INFER_LINKS_INSTRUCTION,
    }
    messages = request_messages(INFER_LINKS_SYSTEM_PROMPT, payload)

    try:
        parsed, request_payload, llm_response = llm_client.complete_json(
            messages,
            build_action_grammar([], "record_links"),
            max_tokens=config.summary_completion_tokens,
        )
    except LlmProtocolError as exc:
        _record_llm_failure(
            trace_store=trace_store,
            session_id=session_id,
            step_no=step_no,
            thought="観測行から因果を推定する",
            tool="record_links",
            observation={"inferred_chain": True, "recorded": 0, "error": str(exc)},
            messages=messages,
        )
        return 1

    proposed = _proposed_links(parsed.get("tool_input"))
    results = [progress.chain.record({**link, "inferred": True}) for link in proposed]
    recorded = [result for result in results if result.get("recorded")]
    trace_store.record_step(
        session_id=session_id,
        step_no=step_no,
        thought=parsed.get("thought", ""),
        tool="record_links",
        tool_input={"links": proposed},
        observation={
            "inferred_chain": True,
            "proposed": len(proposed),
            "recorded": len(recorded),
            "rejected": [result.get("error") for result in results if not result.get("recorded")],
        },
        full_prompt_sent=json.dumps(request_payload, ensure_ascii=False),
        llm_response=llm_response,
    )
    return 1


def _run_root_cause_phase(
    *,
    session_id: str,
    config: ReactLoopConfig,
    tool_registry: ToolRegistry,
    progress: MethodProgress,
    llm_client: LlmClient,
    trace_store: TraceStore,
    observations: list[dict],
    tool_calls: list[str],
    first_step_no: int,
    chain_phase_reason: str,
    system_prompt: str,
) -> tuple[dict | None, int]:
    """確定した連鎖から根本原因を推定する。

    会話は引き継がない。フェーズ1の履歴はセッション中で最大の payload であり、
    それがコンテキストに入らなくなることが最終まとめ失敗の主因だった。連鎖と
    知識ベースの抜粋だけなら、リクエストの大きさは構造的に上限が決まる。
    """
    links = progress.chain.snapshot()
    if not links:
        return None, 0

    with_conditions = progress.wants_conditions
    payload: dict = {
        "causal_chain": links,
        "chain_origin": progress.chain.origin(),
        "instruction": ROOT_CAUSE_INSTRUCTION + (CONDITIONS_INSTRUCTION if with_conditions else ""),
    }
    if chain_phase_reason != "terminal":
        payload["note"] = _chain_phase_instruction(_status_for(chain_phase_reason))

    kb_available = KB_TOOL in tool_registry.names()
    # 引きの当たりを付けておく。モデルが kb_search を1度も呼ばなくても、
    # 装置固有情報・過去事例が目の前にある状態から始められる。
    excerpts = _kb_excerpts_for(
        tool_registry, [node for node in progress.chain.nodes() if node.get("message")]
    )
    if excerpts:
        payload["kb_excerpts"] = excerpts

    messages = request_messages(system_prompt, payload)

    # 連鎖のノード本文だけでは足りない。インデックス照合を通していない経路では
    # ノードに本文が乗らず、写しの判定が黙って素通りする。観測できた行の原文も
    # 突き合わせ対象に入れる。
    log_messages = [node["message"] for node in progress.chain.nodes() if node.get("message")]
    log_messages += [str(row.get("raw_message", "")) for row in collect_trouble_rows(observations)]

    def accept_finish(tool_input: dict, is_last_step: bool):
        if not is_valid_finish(tool_input):
            return False, INCOMPLETE_FINISH_REASON, tool_input
        # 最後の1手は無条件に受ける。却下だけで予算を使い切ると、せっかく組んだ
        # 連鎖に結論が付かないまま終わる。
        if not is_last_step and quotes_a_log_line(tool_input["root_cause"], log_messages):
            return (
                False,
                (
                    f"root_cause「{tool_input['root_cause']}」がログ行の写しになっています。"
                    "その行は連鎖と evidence に既に載っています。"
                    "知りたいのは、なぜその行が出たのか——部品の故障なのか、設定値の誤りなのか、"
                    "実装上の誤りなのか、環境や操作によるものなのか——です。自然言語で書いてください"
                ),
                tool_input,
            )
        return True, "", tool_input

    result = _run_phase(
        session_id=session_id,
        messages=messages,
        grammar=build_action_grammar(
            [KB_TOOL] if kb_available else [], finish_conditions=with_conditions
        ),
        terminal_tool="finish",
        max_steps=config.root_cause_max_steps,
        first_step_no=first_step_no,
        config=config,
        tool_registry=tool_registry,
        progress=progress,
        llm_client=llm_client,
        trace_store=trace_store,
        observations=observations,
        tool_calls=tool_calls,
        # フェーズ1の重複記録とは独立。連鎖を作るために見た行を、推定のために
        # もう一度引くのは重複ではない。
        seen_signatures={},
        accept_terminal=accept_finish,
        attach_hint=False,
        completion_tokens=config.summary_completion_tokens,
    )
    return result.terminal_input, result.steps_executed


def _finish_run(
    session_id: str,
    status: str,
    final_result: dict | None,
    steps_executed: int,
    progress: MethodProgress,
    trace_store: TraceStore,
) -> ReactLoopResult:
    trace_store.finish_session(
        session_id, status=status, final_result=final_result, method_progress=progress.snapshot()
    )
    return ReactLoopResult(
        session_id=session_id,
        status=status,
        final_result=final_result,
        steps_executed=steps_executed,
        method_progress=progress.snapshot(),
    )


def _cut_off(
    *,
    session_id: str,
    messages: list[dict],
    config: ReactLoopConfig,
    tool_registry: ToolRegistry,
    llm_client: LlmClient,
    trace_store: TraceStore,
    progress: MethodProgress,
    step_no: int,
    observations: list[dict],
    tool_calls: list[str],
    status: str,
    steps_executed: int,
    error_result: dict | None = None,
    skip_conversation_retry: bool = False,
) -> ReactLoopResult:
    """打ち切られた調査が最後に返せるものを出す。

    error_result は、報告すべき原因（LLM側の異常）があるのに証拠が1件も残って
    いない場合の最後の手段。これが無いと、診断も理由も出ないまま終わってしまう。
    """
    provisional = _forced_provisional_finish(
        session_id=session_id,
        messages=messages,
        config=config,
        tool_registry=tool_registry,
        llm_client=llm_client,
        trace_store=trace_store,
        progress=progress,
        step_no=step_no,
        observations=observations,
        tool_calls=tool_calls,
        status=status,
        steps_executed=steps_executed,
        skip_conversation_retry=skip_conversation_retry,
    )
    if provisional is not None:
        provisional = attach_chain(provisional, progress.chain.snapshot())
        steps_executed = step_no
    elif error_result is not None:
        status, provisional = "error", error_result

    return _finish_run(session_id, status, provisional, steps_executed, progress, trace_store)


def _forced_provisional_finish(
    *,
    session_id: str,
    messages: list[dict],
    config: ReactLoopConfig,
    tool_registry: ToolRegistry,
    llm_client: LlmClient,
    trace_store: TraceStore,
    progress: MethodProgress,
    step_no: int,
    observations: list[dict],
    tool_calls: list[str],
    status: str,
    steps_executed: int,
    skip_conversation_retry: bool = False,
) -> dict | None:
    """打ち切り時に、結論つきの finish を1度は要求する。ここは調査の最後の
    発話機会なので、1回で諦めない。

    まず会話履歴を段階的に減らして再試行する（この時点のリクエストはセッション中
    で最大になり、コンテキスト超過が主な失敗要因）。それも全滅したら会話を完全に
    捨て、観測済みの異常行と知識ベースの抜粋だけで投げ直す。最後は
    `fallback_diagnosis` に委ね、**必ず何かを返す**。失敗した試行もトレースに
    記録する（記録が無いと「ステップが存在しない」ようにしか見えない）。

    skip_conversation_retry は、根本原因推定フェーズが既に失敗した後の呼び出し用。
    そこで駄目だった会話をもう一度投げても同じ結果になるだけなので飛ばす。
    """
    finish_only_grammar = build_action_grammar([], finish_conditions=progress.wants_conditions)
    instruction_payload: dict = {"instruction": _chain_phase_instruction(status)}
    hint = progress.hint()
    if hint is not None:
        instruction_payload["method_progress"] = hint

    last_error = ""
    next_step = step_no
    ladder = [] if skip_conversation_retry else _finish_retry_history_turns(config.max_history_turns)
    for history_turns in ladder:
        prompt_messages = _append_user_turn(
            _windowed_messages(messages, history_turns), instruction_payload
        )
        try:
            parsed, request_payload, llm_response = llm_client.complete_json(
                prompt_messages, finish_only_grammar, max_tokens=config.summary_completion_tokens
            )
        except LlmProtocolError as exc:
            last_error = str(exc)
            continue

        tool_input = parsed.get("tool_input", {})
        valid = is_valid_finish(tool_input)
        trace_store.record_step(
            session_id=session_id,
            step_no=next_step,
            thought=parsed.get("thought", ""),
            tool="finish",
            tool_input=tool_input,
            observation={"forced_finish": True, "accepted": valid, "history_turns": history_turns},
            full_prompt_sent=json.dumps(request_payload, ensure_ascii=False),
            llm_response=llm_response,
        )
        next_step += 1
        if valid:
            return tool_input
        last_error = "finish の内容が root_cause・evidence・summary・solution を満たしませんでした"
        break

    rows = collect_trouble_rows(observations)
    if rows:
        chain_finish, last_error = _evidence_only_finish(
            session_id=session_id,
            rows=rows,
            tool_registry=tool_registry,
            llm_client=llm_client,
            trace_store=trace_store,
            progress=progress,
            step_no=next_step,
            grammar=finish_only_grammar,
            last_error=last_error,
            config=config,
        )
        next_step += 1
        if chain_finish is not None:
            return chain_finish

    fallback = build_fallback_diagnosis(
        observations=observations,
        tool_calls=tool_calls,
        progress=progress,
        steps_executed=steps_executed,
    )
    trace_store.record_step(
        session_id=session_id,
        step_no=next_step,
        thought="LLMによる最終まとめの生成に失敗したため、観測済みの証拠から機械的に組み立てる",
        tool="finish",
        tool_input=fallback or {},
        observation={
            "forced_finish": True,
            "accepted": False,
            "error": last_error or "LLMへの要求がすべて失敗しました",
            "fallback_used": fallback is not None,
        },
        full_prompt_sent="",
        llm_response="",
    )
    return fallback


def _evidence_only_finish(
    *,
    session_id: str,
    rows: list[dict],
    tool_registry: ToolRegistry,
    llm_client: LlmClient,
    trace_store: TraceStore,
    progress: MethodProgress,
    step_no: int,
    grammar: str,
    last_error: str,
    config: ReactLoopConfig,
) -> tuple[dict | None, str]:
    """観測済みの証拠だけで組み立てた finish 要求を1回。

    知識ベースの参照はモデルに選ばせずコード側で引く。この時点で残りターンが
    無く、観測行が既に検索語（エラーコード）を持っているため。
    """
    kb_excerpts = _kb_excerpts_for(tool_registry, rows)
    messages = build_evidence_only_messages(rows, kb_excerpts, progress)

    try:
        parsed, request_payload, llm_response = llm_client.complete_json(
            messages, grammar, max_tokens=config.summary_completion_tokens
        )
    except LlmProtocolError as exc:
        _record_llm_failure(
            trace_store=trace_store,
            session_id=session_id,
            step_no=step_no,
            thought="観測済みの証拠と知識ベースだけで最終まとめを生成する",
            tool="finish",
            observation={"forced_finish": True, "evidence_only": True, "accepted": False, "error": str(exc)},
            messages=messages,
        )
        return None, str(exc)

    tool_input = parsed.get("tool_input", {})
    valid = is_valid_finish(tool_input)
    if valid:
        tool_input["diagnosis_source"] = "evidence_only_llm"
    trace_store.record_step(
        session_id=session_id,
        step_no=step_no,
        thought=parsed.get("thought", ""),
        tool="finish",
        tool_input=tool_input,
        observation={
            "forced_finish": True,
            "evidence_only": True,
            "accepted": valid,
            "rows_sent": len(rows),
            "kb_excerpts_sent": len(kb_excerpts),
        },
        full_prompt_sent=json.dumps(request_payload, ensure_ascii=False),
        llm_response=llm_response,
    )
    if valid:
        return tool_input, last_error
    return None, "証拠のみの最終まとめも root_cause・evidence・summary・solution を満たしませんでした"


def _finish_retry_history_turns(max_history_turns: int) -> list[int]:
    """History-window sizes to try for the forced finish, largest first. Ending
    at 0 leaves only the system prompt, the initial observation and the final
    instruction — the smallest request that can still produce a diagnosis."""
    ladder = [max_history_turns, max_history_turns // 2, 0]
    seen: list[int] = []
    for turns in ladder:
        if turns not in seen:
            seen.append(turns)
    return seen


def _tool_signature(tool: str, tool_input: dict, tool_registry: ToolRegistry) -> tuple:
    """Canonical dedup key for a tool call. For tools whose result never
    depends on tool_input (registry.takes_input(tool) is False), the key
    ignores tool_input entirely — otherwise a model that invents different
    (but ignored) parameters each call can repeatedly re-trigger the same
    expensive call without ever matching a prior signature."""
    if not tool_registry.takes_input(tool):
        return (tool, "")
    return (tool, json.dumps(tool_input, sort_keys=True, ensure_ascii=False))


def _observation_message(
    observation: dict, progress: MethodProgress, max_chars: int, attach_hint: bool = True
) -> dict:
    """The user turn that carries one observation back to the model, with the
    RCA method's current progress state attached. The hint rides *outside* the
    observation so it survives truncation of a large tool result — its size is
    charged against the observation's budget instead."""
    payload: dict = {}
    hint = progress.hint() if attach_hint else None
    budget = max_chars
    if hint is not None:
        payload["method_progress"] = hint
        hint_chars = len(json.dumps({"method_progress": hint}, ensure_ascii=False))
        # Never floor above what the caller allowed: max_chars was already
        # derived with a hint allowance subtracted (compute_observation_budget).
        budget = max(max_chars - hint_chars, min(max_chars, MIN_OBSERVATION_CHARS))
    payload["observation"] = _for_llm(observation, budget)
    return {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}


def _trim_initial_observation(observation: dict, max_chars: int) -> dict:
    """Shrink the pinned initial observation while keeping it well-formed.

    Unlike a mid-loop observation, this one is the agent's starting point and
    rides in every request, so it has to be both bounded and readable. Cutting
    the serialized JSON at a byte offset (what _for_llm does) would hand the
    model a broken fragment of its most important input, so instead the longest
    row list is repeatedly halved — the entry file's level counts and its first
    error lines survive, the long tail goes.
    """
    if not isinstance(observation, dict):
        return _for_llm(observation, max_chars)

    trimmed = json.loads(json.dumps(observation, ensure_ascii=False))
    while len(json.dumps(trimmed, ensure_ascii=False)) > max_chars:
        target = _longest_list(trimmed)
        if target is None or not target[2]:
            # Nothing list-shaped left to shrink; the bulk is elsewhere.
            return _for_llm(observation, max_chars)
        container, key, items = target
        container[f"{key}_omitted"] = len(items)  # reserve the key's own cost
        container[key] = items[: _longest_prefix_that_fits(trimmed, container, key, items, max_chars)]
        container[f"{key}_omitted"] = len(items) - len(container[key])
    return trimmed


def _longest_prefix_that_fits(
    trimmed: dict, container: dict, key: str, items: list, max_chars: int
) -> int:
    """How many leading rows of `items` can stay while the whole observation
    still fits. Binary search rather than repeated halving: halving overshoots
    badly (10 rows → 2 on a real run) and every dropped error line is one the
    agent can no longer start from."""
    low, high, best = 0, len(items) - 1, 0
    while low <= high:
        mid = (low + high) // 2
        container[key] = items[:mid]
        if len(json.dumps(trimmed, ensure_ascii=False)) <= max_chars:
            best, low = mid, mid + 1
        else:
            high = mid - 1
    return best


def _longest_list(node: object, best: tuple | None = None) -> tuple | None:
    """(parent, key, list) for the longest list anywhere in the structure."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, list) and (best is None or len(value) > len(best[2])):
                best = (node, key, value)
            if isinstance(value, (dict, list)):
                best = _longest_list(value, best)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                best = _longest_list(item, best)
    return best


def _for_llm(observation: dict, max_chars: int) -> dict:
    """Cap a single observation's size in what's sent to the LLM. A single large
    tool result (e.g. list_all_files over a zip with many files) can overflow a
    small context window on its own, regardless of history windowing. The full,
    untruncated observation is still what gets recorded in trace_store — this
    only affects what the model itself sees."""
    serialized = json.dumps(observation, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return observation
    return {
        "truncated": True,
        "message": (
            f"観察結果が大きすぎるため切り詰めました（全{len(serialized)}文字中、先頭{max_chars}文字のみ表示）。"
            "全文はトレースに保存されています。より絞り込んだツール呼び出しを検討してください。"
        ),
        "excerpt": serialized[:max_chars],
    }


def _windowed_messages(messages: list[dict], max_history_turns: int) -> list[dict]:
    """Keep the system prompt + initial observation, plus only the most recent
    max_history_turns (assistant, observation) pairs. `messages` itself keeps
    growing unbounded for bookkeeping; only what gets sent is windowed."""
    head = messages[:2]
    tail = messages[2:]
    max_tail_len = max_history_turns * 2
    if len(tail) <= max_tail_len:
        return messages
    return head + tail[-max_tail_len:]


def _clear_llm_error(messages: list[dict]) -> None:
    """Drop a retry notice that was merged into the pinned initial turn, once
    the model has answered properly again.

    A notice merged into a mid-loop observation ages out with the history
    window, but the first two messages ride in *every* request: a failure on the
    very first step has nowhere else to be merged, and would otherwise keep
    reporting a long-resolved failure — and eating the pinned turn's character
    budget — for the rest of the run.
    """
    head = messages[1]
    content = json.loads(head["content"])
    if content.pop("llm_error", None) is not None:
        head["content"] = json.dumps(content, ensure_ascii=False)


def _append_user_turn(messages: list[dict], payload: dict) -> list[dict]:
    """Add a user turn carrying `payload`. Some chat templates (e.g. Gemma's)
    reject back-to-back same-role turns, and `messages` already ends with a
    user-role observation once at least one loop step has run, so `payload`
    is merged into that trailing turn instead of appended as a second one."""
    if messages and messages[-1]["role"] == "user":
        last_content = json.loads(messages[-1]["content"])
        last_content.update(payload)
        merged = {"role": "user", "content": json.dumps(last_content, ensure_ascii=False)}
        return messages[:-1] + [merged]
    return messages + [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
