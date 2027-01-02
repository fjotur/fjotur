[中文](coding-tools.zh-TW.md)

# Using the pool from a coding tool

A coding agent such as Claude Code can use the model your pool serves as its own model: every step it plans, every edit
and every tool call is then computed on your machines. Nothing goes to Anthropic or another provider, and you need no
account with them. This is different from the [MCP server](mcp.md), where an agent keeps its own model and asks the
pool as one of its tools.

**For coding we suggest Qwen4-35B-A3B.** With version 1.10.1 and OpenCode we had it make 7 changes in a project, each
once, with a 64K context and the pool remembering one conversation. It got 6 right; in one of those it had not ended by
itself when its time was up. That is few runs, so take it as a sign and no more; how long the work takes is still being
measured.

**Break large work into small steps, and run the result yourself before you use it,** also where the model says that it
is done and the tests pass. We also asked it for a small tool of about 100 lines, written from nothing: of five tries,
with settings that differed, one gave something usable. Qwen2.5 0.5B and 1.5B connect but are too small to write code.
**Qwen3.5 4B with an 8K context did not manage a small correction either:** we asked it to put right one mistake in a
program of about ten lines, four times with Claude Code and four with OpenCode, and it never did. Claude Code ran out of
context each time; OpenCode left the program wrong three times and was stopped after 8 minutes once. Codex's requests
were all refused then, a fault of Fjotur's that is corrected in 1.12. With a 32K context we have tried it once, with
Codex: after 8 minutes it had changed nothing, and we stopped it. We have not yet used the other models on Fjotur to
change a project.

8K, where a new pool starts, is enough to check
that the tool connects, not for work on a project: choose 64K on the Models page if it fits. If "Rereads chats" then
stands beside it, every turn is slow until you [have the pool remember one conversation](host.md#remembering-conversations).

How much to lend for Qwen4-35B-A3B with a 64K context, as measured on a PC's processor and an RTX 4070 Ti together: 27 GiB
in all ran it and remembered no conversation; 35 GiB in all remembered two, once the pool was set to. A Mac lending 11 GiB
with the same card reached 32K at most.

`fjotur connect` sets a tool up. Run it on the computer you write code on: the machine that made the pool, or any other
of your own that joined it. Each has the pool's endpoint at its own address, `http://127.0.0.1:47312`, with a key of its
own, and the machine that made the pool answers.

`fjotur endpoint` says whether a machine has it, and why not. A machine that joined before Fjotur could do this has it
off: turn it on for that machine on the API access page of the one that made the pool, or there in a terminal with
`fjotur pool api <machine> on`. Someone else's computer does not have it, and for now is given no
part of a model to run.

Turning it off stops only the programs on that machine: its own web page can still chat with the pool's models. To keep a
machine from using the pool at all, take it out with `fjotur pool remove <machine>` on the one that made the pool. It
then stops lending too, and needs a new invite to join again.

```bash
fjotur connect claude-code
```

It asks the endpoint for the model's context length (how much text it can take in at once, counted in tokens) and prints
the settings the tool needs. Two flags:

- `--write` puts them into the tool's own settings file. The file as it was is copied beside it first, only Fjotur's
  own keys are merged in, and the file is made readable by you alone, because it then holds the endpoint's key.
- `--check` sends one question and one request that calls a tool, the way that tool sends them, and says what came back.
  Both worked if you see `question: 200` and `tool call: called …`. A line with `failed` says what went wrong. `answered
  without calling the tool` means that the connection works and the model did not use the tool that time.

When the pool serves more than one model, add `--model <name>`.

The context length is written into the tool's settings as a number, so the tool does not follow when the pool's
context length changes later. Run `fjotur connect <tool> --write` again after that:

- **Made longer,** the tool would otherwise compact its conversation early and leave the rest unused.
- **Made shorter,** its requests would otherwise be refused as too long.
- **From 40,960 tokens or less to more:** at 40,960 or less the tool's system prompt (what it tells the model before you
  ask anything) is also made shorter. Running it again gives OpenCode and Codex CLI their own back; for Claude Code, first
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
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | The model's context length. Without it Claude Code guesses, and compacts the conversation at the wrong time |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | One eighth of the context length, at least 4,096, and never more than half of it. When its compaction is off (below), one eighth and at least 1,024: 1,024 at 8,192 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` |
| `DISABLE_AUTO_COMPACT` | `1`, only when the context is too short for Claude Code's own compaction to help: it would then compact the conversation every turn (it did at 8,192 and 16,384, and each turn took 10 to 40 seconds) |
| `CLAUDE_CODE_SIMPLE` | `1`, only when the context length is 40,960 tokens or less: Claude Code's full prompt is about 12,000 of Qwen's tokens before the conversation starts and would leave too little room |

Then start Claude Code as usual. It prints `[claude-code:unrecognized_model]` when it starts, because it doesn't know
the pool's model by name; that is expected.

Claude Code needs a context length of at least 8,192 tokens. Told less, it stops on its own before the context is
full: at 2,048 to 3,584 it refuses its first prompt, at 4,096 it stops in the middle of the first turn. `--check`
fails with that reason when the endpoint gives less. With its compaction off, a conversation ends with "Prompt is too
long" when only the room kept for an answer is left (after about 4,100 tokens at 8,192); `connect` says where,
and `/clear` starts a new one.

To go back to Anthropic's models, put back the copy `--write` left beside the file, or remove those keys.

## OpenCode

```bash
fjotur connect opencode --write --check
```

This adds a provider named `fjotur` to `~/.config/opencode/opencode.json` (OpenAI-compatible, the endpoint's address
with `/v1`, the endpoint's key), sets the model's context, input and output limits, and makes `fjotur/<model>` the
default model. The old file is kept beside it, as for Claude Code.

When the context length is 40,960 tokens or less, it also adds an agent named `fjotur` and makes it the default.
OpenCode's own prompt is about 11,000 of Qwen's tokens before the conversation starts (OpenCode 1.19.6 with its ten
tools, and the skills it finds under `~/.claude` listed), more than a context of 8,192 holds, so the endpoint refuses
its first request. The `fjotur` agent has a short prompt of its own and only the tools that read, edit and run files
(`bash`, `edit`, `glob`, `grep`, `read`, `write`); without subagents, the to-do list, fetching web pages and skills, its
prompt is about 3,400 tokens. Answers are kept to one eighth of the context and at least 1,024, and OpenCode compacts the
conversation before the prompt reaches the rest. OpenCode's other agents (Tab) still send its full prompt. With a longer
context `connect` takes the `fjotur` agent out again.

This was tried with OpenCode 1.19.6. OpenCode 2 (the npm package `@opencode/cli`) reads the same settings: 2.6.7, with
Qwen4-35B-A3B and a context of 64K, read files, ran commands and wrote files with them. It was not tried at 40,960
tokens or fewer; it has some tools the `fjotur` agent does not turn off, so its prompt may be longer there than said above.

Two things seen with 2.6.7:

- **While the model thinks, the screen says only `Thinking…`**, for several minutes when it thinks for long. To see what
  it thinks, press Ctrl+P, type `thinking`, and in the settings that open change Thinking to `show` and Verbosity to
  `medium` with the right arrow key. `opencode run --thinking` prints it too, but only once the model has stopped thinking.
- **It gives a job up after three answers in a row that reach the output limit** (8,192 tokens at 64K), and says
  `Response still truncated after two output token limit continuations`. Qwen4-35B-A3B at times spends a whole answer
  thinking. In our few tries it got further when asked for one small step at a time.

`opencode run` waits for input on stdin when it is not a terminal: from a script, give it `< /dev/null`.

## Codex CLI

```bash
fjotur connect codex --write --check
codex --profile fjotur
```

**In version 1.11.3 and earlier, every request from Codex is refused with Qwen3.5 4B, Qwen3.6 35B or Ornith 1.5 35B,**
even where `--check` says it is connected. Use Qwen4-35B-A3B, or Claude Code or OpenCode instead.

Codex speaks only OpenAI's Responses format (`/v1/responses`), which the endpoint serves. `connect` writes a profile of
its own, `fjotur.config.toml` beside Codex's `config.toml` (in `~/.codex`, or `$CODEX_HOME`), and leaves `config.toml`
as it is: Codex uses the pool only when started with `--profile fjotur`. The profile names a provider `fjotur` (the
endpoint's address with `/v1`, the Responses format, the endpoint's key; the file is readable by you alone), the
model, its context length, and where Codex compacts the conversation: when the prompt leaves only one eighth of the
context free (at least 1,024 tokens).

When the context length is 40,960 tokens or less, the profile also replaces Codex's own prompt with a short one
(`fjotur-instructions.md`, beside the profile) and turns off its subagents, goals, web search, apps, plugins, image
tools, browser and computer use. Codex 0.177.4's first request is otherwise about 10,000 tokens; with them off it is
about 3,000, its tools `exec_command` and `write_stdin` and its question to the user.

`codex exec` takes `--profile` and `--sandbox` before `resume`, not after it:
`codex exec --profile fjotur --sandbox workspace-write resume --last "..."`.

## How it went

- **All three tools connect, and finished a small exercise of four turns.** That checks that they connect and does not
  measure everyday coding. The exercise was one conversation on a real pool with a context length of 8,192 tokens: create
  `hello.py`, run it, change it to print the date, run it again. On Qwen4-35B-A3B (3-bit) all four turns were right, in
  these seconds:

  | Tool | Turn 1 | Turn 2 | Turn 3 | Turn 4 |
  | --- | --- | --- | --- | --- |
  | Claude Code 2.1.337 (`CLAUDE_CODE_SIMPLE=1`, its compaction off) | 26.3 | 6.4 | 25.3 | 7.3 |
  | OpenCode 1.19.6 (the `fjotur` agent; turn 1 includes naming the conversation) | 58.6 | 11.0 | 33.8 | 9.7 |
  | Codex 0.177.4 (`--profile fjotur`) | 34.4 | 5.5 | 10.9 | 5.6 |

  On Qwen2.5 1.5B Claude Code's turns took 0.9 to 5.3 seconds, but the model is too small to write code: it called a tool
  that does not exist, said it had no permission to write, and wrote no file. 0.5B is smaller still: in OpenCode 2.6.7 we
  asked it to make `hello.py` and run it, on two occasions. Asked the ordinary way it made no file either time; told which
  tool to use, it did. `--check` had said both times that the tool was connected, so connecting does not mean that the
  model can write code.
- **Look whether your pool remembers the conversation.** A coding tool sends its whole conversation with every turn.
  While the pool remembers it, a turn reads only what is new; otherwise every turn reads all of it again, and the wait
  grows with the conversation. "Rereads chats" beside the context length on the Models page means that it remembers none,
  which is often so as installed; to change it you edit a settings file on the first computer:
  [how](host.md#remembering-conversations).
- **Speed decides how usable it is.** An agent sends many turns, each one read and then answered, so a
  turn takes as long as your machines take to do both; a model that thinks before it answers takes longer per
  turn.
