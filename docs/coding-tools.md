# Using the pool from a coding tool

A coding agent such as Claude Code can use the model your pool serves as its own model: every step it plans, every edit
and every tool call is then computed on your machines. Nothing goes to Anthropic or another provider, and you need no
account with them. This is different from the [MCP server](mcp.md), where an agent keeps its own model and asks the
pool as one of its tools.

`fjotur connect` sets a tool up. Run it on the driver, the machine that serves the endpoint (`fjotur endpoint` says
which one):

```bash
fjotur connect claude-code
```

It asks the endpoint how long a text the model is served for and prints the settings the tool needs. Two flags:

- `--write` puts them into the tool's own settings file. The file as it was is copied beside it first, only Fjotur's
  own keys are merged in, and the file is made readable by you alone, because it then holds the endpoint's key.
- `--check` sends one question and one request that calls a tool, the way that tool sends them, and says what came back.

When the pool serves more than one model, add `--model <name>`.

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
default model.

## Not yet

- **Codex CLI** needs OpenAI's `/v1/responses`, which the endpoint doesn't serve yet.
- **Checked so far:** Claude Code 2.1.337 ran through a real pool (Qwen2.5 1.5B on one NVIDIA card, the model served
  for 8,192 tokens, `CLAUDE_CODE_SIMPLE=1`, its compaction off): `--check` passed and four turns of one conversation
  took 5.3, 3.9, 2.7 and 0.9 seconds from the command to the answer, Claude Code's own start included. Later turns read
  almost all of their prompt from what the pool kept of the earlier ones. The 1.5B model is too small to write code:
  it called a tool that does not exist, said it had no permission to write, and wrote no file. How usable it is with a larger model is not measured yet. The OpenCode settings have not yet been tried in
  OpenCode.
- **Speed decides how usable it is.** An agent sends many turns, each one reading what is new and then writing, so a
  turn takes as long as your machines take to write its answer; a model that thinks before it answers takes longer per
  turn.
