"""``fjotur connect <tool>``: what a coding tool needs to be set to, to use the pool's model as its own.

    fjotur connect claude-code [--model M] [--write] [--check]
    fjotur connect opencode    [--model M] [--write] [--check]
    fjotur connect codex       [--model M] [--write] [--check]

It asks the entry on this machine how many positions the model is served
for (``/api/show``), works out from that how long an answer a tool
may ask for and how much of the window its prompt may fill, and prints the
settings. With ``--write`` it puts them into the tool's own settings file:
the file as it was is copied beside it first, the settings are merged into
what is there (nothing else in the file changes), and the file is readable
by its owner only, as it then holds the entry's key. With ``--check`` it
sends one question and one request that calls a tool, the way that tool
sends them, and says what came back.

Each tool is one ``Tool``: where its settings live, in what format, what they
are, how they are merged, what other files go beside them, and how it sends a
request. Another tool is another of them.
"""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .request_log import CALLER_HEADER
from .tool_answers import MEASURED

LEAST_OUTPUT = 4096  # the longest answer a tool is let ask for, at least: a compaction summary is asked for at this length
# At or below this, a tool's full prompt leaves too little room: before the conversation itself, about 12,000 positions
# with Qwen's tokenizers for Claude Code (2.1.337, 11 tools listed) and 11,025 for OpenCode (1.19.6, 10 tools, the
# skills it found under ~/.claude listed).
SMALL_WINDOW = 40960
# On a small window, the shortest answer a tool keeps room for: every position kept for an answer is taken from the
# conversation.
SHORT_OUTPUT = 1024
# Where Claude Code (2.1.337) acts on its own, measured against an entry that reports a chosen prompt length: it
# compacts the conversation once the prompt reaches the window less its longest answer less about 13,000, and refuses
# to go on ("Prompt is too long") once it reaches the window less its longest answer less about 3,000. Its prompt with
# its basic tools is about 1,100 positions before the conversation.
CLAUDE_CODE_COMPACTS_BEFORE = 13000
CLAUDE_CODE_STOPS_BEFORE = 3000
# Under this the room left (window less 1,024 less 3,000) does not hold its own prompt and a turn: told 4096 it
# refused the second request of the first turn; told 8192, compaction off, it held four turns on the pool.
CLAUDE_CODE_LEAST_WINDOW = 8192

# On a small window, what a tool is told instead of its own long prompt.
AGENT_PROMPT = ("You are a coding agent working in the user's project. Use the tools to read, change and run files; "
                "do the task rather than describe it. Keep answers short.")

Post = Callable[[str, dict, dict], tuple[int, bytes]]  # (path, body, headers) -> (status, body)


@dataclass(frozen=True)
class Target:
    """The entry a tool is pointed at: its address (no ``/v1``), key, model, and the positions the model is served for."""

    url: str
    key: str
    model: str
    context: int

    @property
    def output(self) -> int:
        """The longest answer a tool may ask for: an eighth of the window, never under ``LEAST_OUTPUT`` and never over
        half the window, so that a prompt keeps the other half. A tool asks its compaction summary for this much, and
        writes a whole file in one call: at 4,096 on a wide window both were cut short. The entry fits each request's
        own limit to the room its prompt leaves, so this is only a ceiling."""
        return min(max(LEAST_OUTPUT, self.context // 8), self.context // 2)

    @property
    def prompt_room(self) -> int:
        """How much of the window a prompt may fill and still leave room for the longest answer."""
        return max(1024, self.context - self.output)


class Tool(Protocol):
    name: str
    # How the tool is started to use the pool; and whether that is how it was started before (its own default changed,
    # so the owner is told how to go back), or another way (a profile of its own, its default left as it was).
    command: str
    takes_over: bool

    def output(self, target: Target) -> int:
        """The longest answer this tool is let ask for on this window."""
        ...

    def settings(self, target: Target) -> dict:
        """What the tool is set to, as it is written into its settings file (the part that is ours)."""
        ...

    def path(self, home: pathlib.Path, environ: Mapping[str, str]) -> pathlib.Path: ...

    def parse(self, text: str) -> dict:
        """The settings file's text as a dict; ``RuntimeError`` saying why where it cannot be read."""
        ...

    def render(self, settings: dict) -> str:
        """Settings as the file's text."""
        ...

    def merged(self, existing: dict, target: Target) -> dict:
        """The tool's settings file with ours put into it; everything else in it as it was."""
        ...

    def beside(self, target: Target) -> dict[str, str]:
        """Other files written beside the settings file, by name: their text."""
        ...

    def notes(self, target: Target) -> list[str]:
        """What the owner should know about this tool on this pool, in a sentence each."""
        ...

    def check(self, target: Target, post: Post) -> list[str]:
        """Send one question and one request that calls a tool, as the tool sends them; what came back, a line each."""
        ...


WEATHER_TOOL = ("get_weather", "Gets the weather in a city.", {"type": "object", "properties": {"city": {"type": "string"}},
                                                                "required": ["city"]})
QUESTION = "Reply with one word: ready."
# Claude Code asks with thinking on, so the model may think before its one word or its call: the check leaves it the
# room to, or a model that thinks a little longer one time runs out mid-thought and answers nothing.
THINKING_ROOM = 2048
CALLING = "What is the weather in Taipei? Use the get_weather tool."


def _json_parse(text: str) -> dict:
    try:
        found = json.loads(text) if text.strip() else {}
    except ValueError:
        raise RuntimeError("it is not JSON") from None
    if not isinstance(found, dict):
        raise RuntimeError("it is not a JSON object")
    return found


def _json_render(settings: dict) -> str:
    return json.dumps(settings, ensure_ascii=False, indent=2) + "\n"


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)  # a TOML basic string: JSON's escapes are TOML's, and with ensure_ascii only those
    raise TypeError(f"not written as TOML here: {value!r}")


def _toml_render(settings: dict, within: str = "") -> str:
    """Settings as TOML: a table's own keys, then each table in it under its header. Only what this module writes:
    texts, whole numbers, true and false, and tables of them."""
    lines = [f"{json.dumps(key) if not key.replace('_', '').replace('-', '').isalnum() else key} = {_toml_value(value)}"
             for key, value in settings.items() if not isinstance(value, dict)]
    text = "\n".join(lines) + ("\n" if lines else "")
    for key, value in settings.items():
        if isinstance(value, dict):
            name = f"{within}.{key}" if within else key
            inner = _toml_render(value, name)
            has_own = any(not isinstance(v, dict) for v in value.values())
            text += ("\n" if text else "") + (f"[{name}]\n" if has_own or not value else "") + inner
    return text


def _broken_response(status: int, raw: bytes, events: list[dict]) -> str | None:
    """Why a Responses reply failed, or None: refused outright, a stream that ended in ``response.failed`` or an
    ``error`` event, or one that never said it was done."""
    if status != 200:
        return f"{status} {raw[:300].decode(errors='replace')}"
    failed = next((e for e in events if e.get("type") in ("response.failed", "error")), None)
    if failed is not None:
        return f"the stream ended in an error: {json.dumps(failed.get('response', {}).get('error') or failed)[:300]}"
    if not any(e.get("type") in ("response.completed", "response.incomplete") for e in events):
        return "the stream ended before the response did"
    return None


def _sse(raw: bytes) -> list[dict]:
    return [json.loads(line[6:]) for line in raw.decode(errors="replace").split("\n") if line.startswith("data: {")]


def _broken(status: int, raw: bytes, events: list[dict]) -> str | None:
    """Why a reply failed, or None: refused outright, or a stream that ended in an error event after it began
    (Anthropic's ``{"type": "error"}``, or a chunk with ``error`` and no ``choices``), whose text so far is not an answer."""
    if status != 200:
        return f"{status} {raw[:300].decode(errors='replace')}"
    ended = next((e for e in events if e.get("type") == "error" or "error" in e), None)
    return None if ended is None else f"the stream ended in an error: {json.dumps(ended.get('error'))[:300]}"


class ClaudeCode:
    """Claude Code: its settings file's ``env``, which it reads at start. It sends Anthropic's Messages format, and adds
    ``/v1/messages`` to the address itself."""

    name = "claude-code"
    command = "claude"
    takes_over = True

    @staticmethod
    def compacts(target: Target) -> bool:
        """Whether its own compaction is of use on this window: it begins where a quarter of the window or more is
        still left to the conversation. Below that it compacts every turn (on 8,192 and 16,384 it did, and each turn
        then paid for a summary and read its prompt anew)."""
        return target.context - target.output - CLAUDE_CODE_COMPACTS_BEFORE >= target.context // 4

    def output(self, target: Target) -> int:
        """Its longest answer: the tool's usual one; with compaction off, an eighth of the window and at least 1,024,
        since every position it keeps for an answer is taken from where the conversation stops."""
        if self.compacts(target):
            return target.output
        return min(target.output, max(SHORT_OUTPUT, target.context // 8))

    def room(self, target: Target) -> int:
        """How long a prompt may grow before it stops the conversation itself."""
        return target.context - self.output(target) - CLAUDE_CODE_STOPS_BEFORE

    def settings(self, target: Target) -> dict:
        env = {
            "ANTHROPIC_BASE_URL": target.url,
            "ANTHROPIC_AUTH_TOKEN": target.key,
            # Every model it may pick by name (its main one, its small fast one for titles and summaries, its subagents')
            # is the pool's: a Claude model's name is refused by the entry.
            "ANTHROPIC_MODEL": target.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": target.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": target.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": target.model,
            "ANTHROPIC_SMALL_FAST_MODEL": target.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": target.model,
            # Without them it takes the window for a Claude model's and never compacts, or compacts every turn.
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(target.context),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.output(target)),
            # It would otherwise send its telemetry and update checks, which have nothing to do with the pool.
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
        if target.context <= SMALL_WINDOW:
            env["CLAUDE_CODE_SIMPLE"] = "1"  # its few basic tools: the full set alone would fill a third of the window
        if not self.compacts(target):
            env["DISABLE_AUTO_COMPACT"] = "1"
        return {"env": env}

    def path(self, home: pathlib.Path, environ: Mapping[str, str]) -> pathlib.Path:
        folder = environ.get("CLAUDE_CONFIG_DIR")
        return (pathlib.Path(folder) if folder else home / ".claude") / "settings.json"

    def parse(self, text: str) -> dict:
        return _json_parse(text)

    def render(self, settings: dict) -> str:
        return _json_render(settings)

    def beside(self, target: Target) -> dict[str, str]:
        return {}

    def merged(self, existing: dict, target: Target) -> dict:
        env = existing.get("env") if isinstance(existing.get("env"), dict) else {}
        return {**existing, "env": {**env, **self.settings(target)["env"]}}

    def notes(self, target: Target) -> list[str]:
        said = [f"The address has no /v1 at the end ({target.url}): Claude Code adds /v1/messages itself.",
                "No Anthropic login or key is used: the token is the pool entry's own key.",
                f"It is told the window is {target.context} positions and may ask for answers of up to "
                f"{self.output(target)}; from the window it works out where to compact the conversation (a model it does "
                "not know is otherwise taken to have a window of its own guessing)."]
        if not self.compacts(target) and target.context >= CLAUDE_CODE_LEAST_WINDOW:
            said.append(f"On this window its own compaction would run every turn, so it is off (DISABLE_AUTO_COMPACT=1): "
                        f"a conversation ends at about {self.room(target)} positions with \"Prompt is too long\"; "
                        "start a new one there (/clear).")
        if target.context <= SMALL_WINDOW:
            said.append(f"The window is small ({target.context}): CLAUDE_CODE_SIMPLE=1 gives it its few basic tools only, "
                        "since its full prompt is about 12,000 positions before the conversation begins.")
        if target.context < CLAUDE_CODE_LEAST_WINDOW:
            said.append(f"The window is too small for Claude Code ({target.context}): it stops a conversation itself, "
                        f"\"Prompt is too long\", unless the window is at least {CLAUDE_CODE_LEAST_WINDOW}. "
                        "Serve the model for more positions (the front's --context).")
        return said

    @staticmethod
    def _asked(target: Target, question: str, max_tokens: int) -> dict:
        """A request with what Claude Code sends with every one (as 2.1.337 does): its billing line first in the system
        prompt, thinking, effort, the clearing of old thinking, a placeholder tool marked to be loaded later, and the
        environment as a system message after the user's."""
        return {"model": target.model, "max_tokens": max_tokens, "stream": True,
                "thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "medium"},
                "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
                "metadata": {"user_id": "{}"},
                "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=0; cc_entrypoint=cli;"},
                           {"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
                "tools": [{"name": "DeferredToolPlaceholder", "description": "Never call this tool.",
                           "input_schema": {"type": "object", "properties": {}}, "defer_loading": True}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": question}]},
                             {"role": "system", "content": "# Environment\nA check from fjotur connect."}]}

    def check(self, target: Target, post: Post) -> list[str]:
        headers = {"Authorization": f"Bearer {target.key}", CALLER_HEADER: "check", "anthropic-version": "2023-06-01", "Content-Type": "application/json",
                   "anthropic-beta": "claude-code-20250219,context-management-2025-06-27,advanced-tool-use-2025-11-20"}
        said = []
        if target.context < CLAUDE_CODE_LEAST_WINDOW:
            said.append(f"window: failed, {target.context} positions; Claude Code needs at least {CLAUDE_CODE_LEAST_WINDOW}")
        status, raw = post("/v1/messages?beta=true", self._asked(target, QUESTION, THINKING_ROOM), headers)
        events = _sse(raw) if status == 200 else []
        text = "".join(e["delta"].get("text", "") for e in events if e.get("type") == "content_block_delta")
        stop = next((e["delta"].get("stop_reason") for e in events if e.get("type") == "message_delta"), None)
        broken = _broken(status, raw, events) or (None if stop else "the stream ended without a stop reason")
        said.append(f"question: failed, {broken}" if broken else f"question: {status}, answered {text.strip()!r} ({stop})")
        name, description, schema = WEATHER_TOOL
        calling = self._asked(target, CALLING, THINKING_ROOM)
        calling["tools"] = [{"name": name, "description": description, "input_schema": schema}, *calling["tools"]]
        status, raw = post("/v1/messages?beta=true", calling, headers)
        events = _sse(raw) if status == 200 else []
        used = [e["content_block"] for e in events if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use"]
        given = "".join(e["delta"].get("partial_json", "") for e in events if e.get("type") == "content_block_delta")
        if broken := _broken(status, raw, events):
            said.append(f"tool call: failed, {broken}")
        elif used:
            said.append(f"tool call: called {used[0]['name']} with {given}")
        else:
            said.append("tool call: answered without calling the tool (the model chose not to; the request itself went through)")
        return said


class OpenCode:
    """OpenCode: a provider of its own in its settings file, spoken to in the chat completions format. On a small window
    also an agent of its own, with a short prompt and the tools that edit and run files only, made the default."""

    name = "opencode"
    command = "opencode"
    takes_over = True
    PROVIDER = "fjotur"
    AGENT = "fjotur"
    # Left out on a small window, about 2,200 positions together (1.19.6): subagents, the to-do list, fetching web pages,
    # and the skill tool, which also lists in the prompt every skill OpenCode finds, Claude Code's under ~/.claude among
    # them. Left: bash, edit, glob, grep, read, write. The agent's prompt is then about 3,400 positions.
    DROPPED_TOOLS = ("task", "todowrite", "webfetch", "skill")
    KEEPS_BACK = 20_000  # the most it takes off ``limit.input`` by itself (1.19.6, session/overflow.ts)

    @staticmethod
    def small(target: Target) -> bool:
        return target.context <= SMALL_WINDOW

    def output(self, target: Target) -> int:
        """Its longest answer: what was measured for this model (``tool_answers``), else the tool's usual one; on a small
        window, an eighth of the window and at least 1,024."""
        if not self.small(target):
            lengths = MEASURED.get(target.model)
            return target.output if lengths is None else max(target.output, lengths.answer(target.context))
        return min(target.output, max(SHORT_OUTPUT, target.context // 8))

    def input(self, target: Target) -> int:
        """Its ``limit.input``. It compacts the conversation once an answer has brought it to this less the longest answer
        (less ``KEEPS_BACK``, where that is smaller), so on a wide window it is what makes that the window less one
        longest answer: the answer's room taken off here as well would compact at three quarters of the window, and the
        pool reads a compacted conversation whole again. What a tool gives back is added after that look, unseen; on a
        small window one file is a good part of it, so there the answer's room is taken off twice."""
        output = self.output(target)
        room = target.context - output
        return room if self.small(target) else room + min(output, self.KEEPS_BACK)

    def settings(self, target: Target) -> dict:
        output = self.output(target)
        made = {"provider": {self.PROVIDER: {
                    "npm": "@ai-sdk/openai-compatible", "name": "Fjotur pool",
                    "options": {"baseURL": f"{target.url}/v1", "apiKey": target.key},
                    "models": {target.model: {"name": f"{target.model} (Fjotur pool)", "tool_call": True,
                                              # without input it never compacts the conversation
                                              "limit": {"context": target.context, "input": self.input(target),
                                                        "output": output}}}}},
                "model": f"{self.PROVIDER}/{target.model}"}
        if self.small(target):
            # Its full prompt alone is longer than a window of 8,192 holds: refused before the first answer.
            made["agent"] = {self.AGENT: {"mode": "primary", "model": made["model"], "prompt": AGENT_PROMPT,
                                          "description": "Works with the Fjotur pool's model in its short window.",
                                          "tools": {name: False for name in self.DROPPED_TOOLS}}}
            made["default_agent"] = self.AGENT
        return made

    def path(self, home: pathlib.Path, environ: Mapping[str, str]) -> pathlib.Path:
        folder = environ.get("XDG_CONFIG_HOME")
        return (pathlib.Path(folder) if folder else home / ".config") / "opencode" / "opencode.json"

    def parse(self, text: str) -> dict:
        return _json_parse(text)

    def render(self, settings: dict) -> str:
        return _json_render(settings)

    def beside(self, target: Target) -> dict[str, str]:
        return {}

    def merged(self, existing: dict, target: Target) -> dict:
        """Ours put in; on a wide window, the agent an earlier small one wrote taken out, and the default agent with it
        where it was ours."""
        ours = self.settings(target)
        providers = existing.get("provider") if isinstance(existing.get("provider"), dict) else {}
        agents = {name: agent for name, agent in (existing.get("agent") if isinstance(existing.get("agent"), dict) else {}).items()
                  if name != self.AGENT}
        merged = {"$schema": "https://opencode.ai/config.json", **existing, "provider": {**providers, **ours["provider"]},
                  "model": ours["model"], "agent": {**agents, **ours.get("agent", {})}}
        if "default_agent" in ours:
            merged["default_agent"] = ours["default_agent"]
        elif merged.get("default_agent") == self.AGENT:
            del merged["default_agent"]
        if not merged["agent"]:
            del merged["agent"]
        return merged

    def notes(self, target: Target) -> list[str]:
        output = self.output(target)
        said = [f"It is told the window is {target.context} positions, that a prompt may fill {target.context - output} "
                f"of them (it compacts the conversation before that), and that answers may be up to {output}.",
                f"The pool's model becomes OpenCode's default ({self.PROVIDER}/{target.model}); other providers stay as they were.",
                "Its first start fetches the provider's package from npm, once."]
        if self.small(target):
            said.append(f"The window is small ({target.context}): its full prompt is about 11,000 positions before the "
                        f"conversation begins, so the agent '{self.AGENT}' is its default, with a short prompt and the tools "
                        f"that read, edit and run files only (no {', '.join(self.DROPPED_TOOLS)}); its prompt is about 3,400. "
                        "Its other agents (Tab) still send the full prompt.")
        return said

    def check(self, target: Target, post: Post) -> list[str]:
        headers = {"Authorization": f"Bearer {target.key}", CALLER_HEADER: "check", "Content-Type": "application/json"}
        said = []
        status, raw = post("/v1/chat/completions", {"model": target.model, "max_tokens": 64, "stream": True,
                                                    "messages": [{"role": "user", "content": QUESTION}]}, headers)
        chunks = _sse(raw) if status == 200 else []
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        broken = _broken(status, raw, chunks) or (None if chunks else "the stream was empty")
        said.append(f"question: failed, {broken}" if broken else f"question: {status}, answered {text.strip()!r}")
        name, description, schema = WEATHER_TOOL
        status, raw = post("/v1/chat/completions", {
            "model": target.model, "max_tokens": 256, "stream": True, "messages": [{"role": "user", "content": CALLING}],
            "tools": [{"type": "function", "function": {"name": name, "description": description, "parameters": schema}}]}, headers)
        chunks = _sse(raw) if status == 200 else []
        calls = [d for c in chunks if c.get("choices") for d in c["choices"][0]["delta"].get("tool_calls") or []]
        if broken := _broken(status, raw, chunks):
            said.append(f"tool call: failed, {broken}")
        elif calls:
            said.append(f"tool call: called {calls[0]['function']['name']} with {calls[0]['function']['arguments']}")
        else:
            said.append("tool call: answered without calling the tool (the model chose not to; the request itself went through)")
        return said


class Codex:
    """Codex CLI: a profile of its own, ``fjotur.config.toml`` beside its ``config.toml`` (which is not touched), used
    with ``codex --profile fjotur``. It sends OpenAI's Responses format, and adds ``/responses`` to the address."""

    name = "codex"
    command = "codex --profile fjotur"
    takes_over = False
    PROVIDER = "fjotur"
    PROFILE = "fjotur"
    INSTRUCTIONS = "fjotur-instructions.md"  # beside the profile; a relative path is read from the profile's folder
    # Turned off on a small window (0.177.4), with its prompt for models it does not know (17,700 characters) replaced:
    # its first request was about 10,000 positions, and is then about 3,000 (exec_command, write_stdin and its question
    # to the user left, and the list of its own skills).
    FEATURES_OFF = ("goals", "apps", "plugins", "image_generation", "view_image", "browser_use", "computer_use",
                    "tool_suggest", "sleep_tool")

    @staticmethod
    def small(target: Target) -> bool:
        return target.context <= SMALL_WINDOW

    def output(self, target: Target) -> int:
        """The room it keeps for an answer: it compacts the conversation before the prompt reaches the rest of the
        window. It sends no limit of its own; the entry fits an answer to the room its prompt leaves."""
        if not self.small(target):
            return target.output
        return min(target.output, max(SHORT_OUTPUT, target.context // 8))

    def settings(self, target: Target) -> dict:
        made: dict = {"model": target.model, "model_provider": self.PROVIDER, "model_context_window": target.context,
                      "model_auto_compact_token_limit": target.context - self.output(target)}
        if self.small(target):
            made |= {"model_instructions_file": self.INSTRUCTIONS, "web_search": "disabled",
                     "features": {name: False for name in self.FEATURES_OFF}, "agents": {"enabled": False}}
        made["model_providers"] = {self.PROVIDER: {"name": "Fjotur pool", "base_url": f"{target.url}/v1",
                                                   "experimental_bearer_token": target.key, "wire_api": "responses"}}
        return made

    def path(self, home: pathlib.Path, environ: Mapping[str, str]) -> pathlib.Path:
        folder = environ.get("CODEX_HOME")
        return (pathlib.Path(folder) if folder else home / ".codex") / f"{self.PROFILE}.config.toml"

    def parse(self, text: str) -> dict:
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            raise RuntimeError("it is not TOML") from None

    def render(self, settings: dict) -> str:
        return _toml_render(settings)

    def merged(self, existing: dict, target: Target) -> dict:
        """The profile is ours whole: written anew (the file as it was is kept beside it)."""
        return self.settings(target)

    def beside(self, target: Target) -> dict[str, str]:
        return {self.INSTRUCTIONS: AGENT_PROMPT + "\n"} if self.small(target) else {}

    def notes(self, target: Target) -> list[str]:
        said = [f"Start it with `codex --profile {self.PROFILE}`; without it Codex uses its own settings, which stay as they were.",
                f"It is told the window is {target.context} positions and compacts the conversation once it reaches "
                f"{target.context - self.output(target)}.",
                "The entry's key is in the profile, which is readable by its owner only."]
        if self.small(target):
            said.append(f"The window is small ({target.context}): its full first request is about 10,000 positions, so "
                        f"its own prompt is replaced by a short one ({self.INSTRUCTIONS}) and its web search, subagents and "
                        f"{', '.join(self.FEATURES_OFF)} are off; its first request is then about 3,000.")
        return said

    def check(self, target: Target, post: Post) -> list[str]:
        headers = {"Authorization": f"Bearer {target.key}", CALLER_HEADER: "check", "Content-Type": "application/json"}
        said = []
        status, raw = post("/v1/responses", {"model": target.model, "stream": True, "store": False,
                                             "input": [{"type": "message", "role": "user",
                                                        "content": [{"type": "input_text", "text": QUESTION}]}]}, headers)
        events = _sse(raw) if status == 200 else []
        text = "".join(e.get("delta", "") for e in events if e.get("type") == "response.output_text.delta")
        broken = _broken_response(status, raw, events)
        said.append(f"question: failed, {broken}" if broken else f"question: {status}, answered {text.strip()!r}")
        name, description, schema = WEATHER_TOOL
        status, raw = post("/v1/responses", {
            "model": target.model, "stream": True, "store": False, "tool_choice": "auto",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": CALLING}]}],
            "tools": [{"type": "function", "name": name, "description": description, "parameters": schema}]}, headers)
        events = _sse(raw) if status == 200 else []
        calls = [e["item"] for e in events if e.get("type") == "response.output_item.done" and e["item"]["type"] == "function_call"]
        if broken := _broken_response(status, raw, events):
            said.append(f"tool call: failed, {broken}")
        elif calls:
            said.append(f"tool call: called {calls[0]['name']} with {calls[0]['arguments']}")
        else:
            said.append("tool call: answered without calling the tool (the model chose not to; the request itself went through)")
        return said


TOOLS: dict[str, Tool] = {tool.name: tool for tool in (ClaudeCode(), OpenCode(), Codex())}


def context_of(model: str, key: str, post: Post) -> int:
    """How many positions the entry serves ``model`` for, as it says itself: asked in the way that is answered on every
    machine that has the pool's API, the driver or not."""
    status, raw = post("/api/show", {"model": model},
                       {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    if status == 0:  # nothing answered (``post_to``)
        raise RuntimeError("the pool's API does not answer on this machine: `fjotur status` says how this machine and its pool stand")
    if status != 200:
        raise RuntimeError(f"the entry did not say how long {model} may be ({status}): {raw[:300].decode(errors='replace')}")
    try:
        return int(json.loads(raw)["model_info"]["fjotur.context_length"])
    except (ValueError, KeyError, TypeError):
        raise RuntimeError(f"what answered did not say how long {model} may be: is this the pool's API? {raw[:300].decode(errors='replace')}") from None


def read_whole_each_turn(model: Mapping | None) -> str | None:
    """What whoever points a coding tool at the pool is told where the pool remembers no answered conversation for
    the model: such a tool sends its whole conversation with every turn, and all of it is then read again each
    time. ``model``: what the pool says of the model in ``pool.json``. None where a conversation is kept, where the
    model is not laid out now, and where nothing is known (the pool is on another machine)."""
    if not model or not model.get("layout") or model.get("kept") != 0:
        return None
    why = model.get("kept_why") or "no conversation is kept, so every turn of one is read whole again"
    keeping = {int(tokens): said["kept"] for tokens, said in (model.get("contexts") or {}).items() if said.get("fits") and said.get("kept")}
    longest = max(keeping, default=None)
    way = (f"At a context of {longest} it would keep {keeping[longest]}: choose {longest} as its length on the driver's Models page (`fjotur open`)."
           if longest else "No context the pool offers would keep one on these devices.")
    return (f"This pool remembers no conversation between turns ({why}). A coding tool sends its whole conversation with "
            f"every turn, so each turn waits for all of it to be read again. {way}")


def write(tool: Tool, target: Target, path: pathlib.Path, clock: Callable[[], float] = time.time) -> pathlib.Path | None:
    """Put ``target``'s settings into the tool's file: the file as it was copied beside it first (returned; None when
    there was none), then the merged file written whole, readable by its owner only."""
    existing, backup = {}, None
    if path.exists():
        try:
            existing = tool.parse(path.read_text(encoding="utf-8"))
        except RuntimeError as why:
            raise RuntimeError(f"{path}: {why}; it is left as it is") from None
        backup = path.with_name(f"{path.name}.before-fjotur-{time.strftime('%Y%m%d-%H%M%S', time.localtime(clock()))}")
        shutil.copy2(path, backup)
        os.chmod(backup, 0o600)  # the old file may hold keys of its own
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f".{path.name}.fjotur-{os.getpid()}")
    descriptor = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        out.write(tool.render(tool.merged(existing, target)))
    os.replace(fresh, path)
    os.chmod(path, 0o600)
    for name, text in tool.beside(target).items():
        (path.parent / name).write_text(text, encoding="utf-8")
    return backup


def run(tool: Tool, target: Target, say: Callable[[str], None], *, do_write: bool, do_check: bool, post: Post,
        home: pathlib.Path, environ: Mapping[str, str], clock: Callable[[], float] = time.time, also: Sequence[str] = ()) -> int:
    path = tool.path(home, environ)
    say(f"{tool.name} → {target.model} at {target.url} (window {target.context}, answers up to {tool.output(target)})")
    shown = json.loads(json.dumps(tool.settings(target)).replace(target.key, "<the entry's key>")) if target.key else tool.settings(target)
    say(f"settings for {path}:")
    for line in tool.render(shown).splitlines():
        say("  " + line)
    for note in (*tool.notes(target), *also):  # (``also``: what is to be known of the pool whatever the tool)
        say(f"- {note}")
    if do_write:
        try:
            backup = write(tool, target, path, clock)
        except (OSError, RuntimeError) as error:
            say(f"not written: {error}")
            return 2
        say(f"written to {path}" + (f" (the file as it was: {backup})" if backup else ""))
        if tool.takes_over:
            undo = f"cp {shlex.quote(str(backup))} {shlex.quote(str(path))}" if backup else f"rm {shlex.quote(str(path))}"
            say(f"From now on `{tool.command}` uses the pool. To go back to your own settings: {undo}")
    else:
        say("nothing written; add --write to put these into the file")
    failed = False
    if do_check:
        for line in tool.check(target, post):
            say(f"check: {line}")
            failed = failed or ": failed," in line
    return 1 if failed else 0


def post_to(url: str, timeout: float = 600.0) -> Post:
    """Requests to the entry at ``url`` (no ``/v1``), by HTTP."""
    import urllib.error
    import urllib.request

    def post(path: str, body: dict, headers: dict) -> tuple[int, bytes]:
        request = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except OSError as error:
            return 0, str(error).encode()

    return post
