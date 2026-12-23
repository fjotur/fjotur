[中文](coding-tools.zh-TW.md)

# Using the pool from a coding tool

A coding agent such as Claude Code can use the model your pool serves as its own model: every step it plans, every edit
and every tool call is then computed on your machines. Nothing goes to Anthropic or another provider, and you need no
account with them. This is different from the [MCP server](mcp.md), where an agent keeps its own model and asks the
pool as one of its tools.

`fjotur connect` sets a tool up. Run it on the driver, the machine that made the pool and serves the endpoint (`fjotur
endpoint` says which one). **Run the coding tool itself there too:** in a pool on the home network the endpoint answers
only on that machine, and the settings are written there.

```bash
fjotur connect claude-code
```

It asks the endpoint how long a text the model is served for and prints the settings the tool needs. Two flags:

- `--write` puts them into the tool's own settings file. The file as it was is copied beside it first, only Fjotur's
  own keys are merged in, and the file is made readable by you alone, because it then holds the endpoint's key.
- `--check` sends one question and one request that calls a tool, the way that tool sends them, and says what came back.
  Both worked if you see `question: 200` and `tool call: called …`. A line with `failed` says what went wrong. `answered
  without calling the tool` means that the connection works and the model did not use the tool that time.

When the pool serves more than one model, add `--model <name>`.

The length it asks for is written into the tool's settings as a number, so the tool does not follow when the pool's
length changes later. Run `fjotur connect <tool> --write` again after that: on a longer length the tool would
otherwise compact its conversation early and leave the rest unused, and on a shorter one its requests would be
refused as too long. At 40,960 tokens or fewer the settings also trim the tool's own prompt (see each tool
below). Running it again on a longer length gives OpenCode and Codex CLI their own prompt back; for Claude Code, first
take `CLAUDE_CODE_SIMPLE` and `DISABLE_AUTO_COMPACT` out of `env` in `~/.claude/settings.json`, as they are not removed.

## Claude Code

```bash
fjotur connect claude-code --write --check
```

This writes into the `env` part of `~/.claude/settings.json` (the old file is kept as
`settings.json.before-fjotur-<time>`):

| Setting | Value |
| --- | --- |
| `ANTHROPIC_BASE_URL` | The endpoint's address, without `/v1` |
| `ANTHROPIC_AUTH_TOKEN` | The endpoint's key |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` | The pool's model, so every request Claude Code makes goes to it |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | The length the model is served for. Without it Claude Code guesses, and compacts the conversation at the wrong time |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | One eighth of that length, at least 4,096, and never more than half of it. When its compaction is off (below), one eighth and at least 1,024: 1,024 at 8,192 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` |
| `DISABLE_AUTO_COMPACT` | `1`, only when the window is too small for Claude Code's own compaction to help: it would then compact the conversation every turn (it did at 8,192 and 16,384, and each turn took 10 to 40 seconds) |
| `CLAUDE_CODE_SIMPLE` | `1`, only when the model is served for 40,960 tokens or fewer: Claude Code's full prompt is about 12,000 of Qwen's tokens before the conversation starts and would leave too little room |

Then start Claude Code as usual. It prints `[claude-code:unrecognized_model]` when it starts, because it doesn't know
the pool's model by name; that is expected.

Claude Code needs the model served for at least 8,192 tokens. Told less, it stops on its own before the window is
full: at 2,048 to 3,584 it refuses its first prompt, at 4,096 it stops in the middle of the first turn. `--check`
fails with that reason when the endpoint serves less. With its compaction off, a conversation ends with "Prompt is too
long" when it reaches the window less the room kept for an answer (about 4,100 positions at 8,192); `connect` says where,
and `/clear` starts a new one.

To go back to Anthropic's models, put back the copy `--write` left beside the file, or remove those keys.

## OpenCode

```bash
fjotur connect opencode --write --check
```

This adds a provider named `fjotur` to `~/.config/opencode/opencode.json` (OpenAI-compatible, the endpoint's address
with `/v1`, the endpoint's key), sets the model's context, input and output limits, and makes `fjotur/<model>` the
default model. The old file is kept beside it, as for Claude Code.

When the model is served for 40,960 tokens or fewer, it also adds an agent named `fjotur` and makes it the default.
OpenCode's own prompt is about 11,000 of Qwen's tokens before the conversation starts (OpenCode 1.19.6 with its ten
tools, and the skills it finds under `~/.claude` listed), more than a window of 8,192 holds, so the endpoint refuses
its first request. The `fjotur` agent has a short prompt of its own and only the tools that read, edit and run files
(`bash`, `edit`, `glob`, `grep`, `read`, `write`); without subagents, the to-do list, fetching web pages and skills, its
prompt is about 3,400 tokens. Answers are kept to one eighth of the window and at least 1,024, and OpenCode compacts the
conversation before the prompt reaches the rest. OpenCode's other agents (Tab) still send its full prompt. On a wider
window `connect` takes the `fjotur` agent out again.

This was tried with OpenCode 1.19.6. OpenCode 2 (the npm package `@opencode/cli`) reads the same settings, going by its
source at 2.6.7, but has not been tried yet. It has tools that the `fjotur` agent does not leave out, so with 40,960 tokens
or fewer its prompt may be longer than said above.

`opencode run` waits for input on stdin when it is not a terminal: from a script, give it `< /dev/null`.

## Codex CLI

```bash
fjotur connect codex --write --check
codex --profile fjotur
```

Codex speaks only OpenAI's Responses format (`/v1/responses`), which the endpoint serves. `connect` writes a profile of
its own, `fjotur.config.toml` beside Codex's `config.toml` (in `~/.codex`, or `$CODEX_HOME`), and leaves `config.toml`
as it is: Codex uses the pool only when started with `--profile fjotur`. The profile names a provider `fjotur` (the
endpoint's address with `/v1`, the Responses format, the endpoint's key; the file is readable by you alone), the
model, the length it is served for, and where Codex compacts the conversation: before the prompt reaches the window
less one eighth of it, and at least 1,024.

When the model is served for 40,960 tokens or fewer, the profile also replaces Codex's own prompt with a short one
(`fjotur-instructions.md`, beside the profile) and turns off its subagents, goals, web search, apps, plugins, image
tools, browser and computer use. Codex 0.177.4's first request is otherwise about 10,000 tokens; with them off it is
about 3,000, its tools `exec_command` and `write_stdin` and its question to the user.

`codex exec` takes `--profile` and `--sandbox` before `resume`, not after it:
`codex exec --profile fjotur --sandbox workspace-write resume --last "..."`.

## How it went

- **Checked so far:** with the model served for 8,192 tokens, the three tools ran four turns of one conversation on a real
  pool: create `hello.py`, run it, change it to print the date, run it again. On Qwen4-35B-A3B (3-bit) Claude Code
  2.1.337 (`CLAUDE_CODE_SIMPLE=1`, its compaction off) got all four right in 26.3, 6.4, 25.3 and 7.3 seconds, and
  OpenCode 1.19.6 (the `fjotur` agent) in 58.6, 11.0, 33.8 and 9.7 seconds, its first turn including the request that
  names the conversation, and Codex 0.177.4 (`--profile fjotur`) in 34.4, 5.5, 10.9 and 5.6 seconds. On Qwen2.5 1.5B Claude Code's turns took 0.9 to 5.3 seconds, but the model is too small to
  write code: it called a tool that does not exist, said it had no permission to write, and wrote no file. Four short turns are a check that the tools connect, not a
  measure of everyday coding.
- **Look whether your pool remembers the conversation.** A coding tool sends its whole conversation with every turn.
  While the pool remembers it, a turn reads only what is new; otherwise every turn reads all of it again, and the wait
  grows with the conversation. As installed, a pool often remembers none:
  [how to see it, and how to have it remember one](host.md#remembering-conversations).
- **Speed decides how usable it is.** An agent sends many turns, each one read and then answered, so a
  turn takes as long as your machines take to do both; a model that thinks before it answers takes longer per
  turn.
