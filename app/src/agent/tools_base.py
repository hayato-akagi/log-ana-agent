from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


# フェーズ1（連鎖構築）を終えるツールと、装置固有情報・過去事例の検索ツール。
# システムプロンプト（prompt_loader）とループ（react_loop）の両方が名前を指すため、
# 綴りが1箇所で決まっていないと「文法に載っていないツールを指示するプロンプト」が
# 作れてしまう。
END_CHAIN_TOOL = "end_chain"
KB_TOOL = "kb_search"


def given_args(tool_input: dict, *keys: str) -> dict:
    """`tool_input` に実際に入っているキーだけをキーワード引数の形で取り出す。

    ラッパー側に既定値を書くと、呼ばれる関数のシグネチャの既定値には永久に
    到達しなくなり、同じ数字を2箇所で保守することになる（片方だけ直しても
    効かない）。渡さないことで既定値の所在を実装側1箇所に保つ。
    """
    return {key: tool_input[key] for key in keys if key in tool_input}


class ToolError(RuntimeError):
    """Raised by a tool implementation for input/precondition problems."""


class Tool(Protocol):
    name: str
    description: str
    takes_input: bool

    def run(self, tool_input: dict) -> dict:
        ...


@dataclass
class FunctionTool:
    """Adapts a plain callable into a Tool, avoiding a class per tool."""

    name: str
    description: str
    fn: Callable[[dict], dict]
    # False for tools whose result never depends on tool_input (e.g. an
    # unfiltered "list everything" escape hatch). Lets react_loop's duplicate
    # detection key on tool name alone, so a model that invents different
    # (ignored) parameters each call still gets caught calling the same
    # expensive tool repeatedly instead of bypassing dedup.
    takes_input: bool = True

    def run(self, tool_input: dict) -> dict:
        return self.fn(tool_input)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def describe_all(self) -> list[dict]:
        return [{"name": tool.name, "description": tool.description} for tool in self._tools.values()]

    def takes_input(self, name: str) -> bool:
        tool = self._tools.get(name)
        return getattr(tool, "takes_input", True) if tool is not None else True

    def dispatch(self, name: str, tool_input: dict) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return tool.run(tool_input)
        except Exception as exc:  # noqa: BLE001 - tool failures must never crash the loop
            return {"error": str(exc)}


def resolve_safe_path(extract_root: Path, relative_path: str) -> Path:
    """Resolve an agent-supplied relative path, rejecting any escape from extract_root."""
    extract_root = extract_root.resolve()
    candidate = (extract_root / relative_path).resolve()
    if candidate != extract_root and extract_root not in candidate.parents:
        raise ToolError(f"path escapes extraction root: {relative_path}")
    return candidate
