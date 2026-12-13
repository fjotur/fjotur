[中文](mcp.zh-TW.md)

# The MCP interface for agents

Last updated: 2026-12-01. Status: implemented; this document describes it as it was actually built. It draws on what The Crucible did, and on what it regretted.

It lets an agent such as Claude Code "ask a model in the pool" and "see the pool's state" directly. The web page, the `fjotur` command and this interface are three ways into the same thing: each tool maps to one action on the web page and one `fjotur` command, and all three call the same layer of code rather than each keeping its own copy.

## Principles

- **One thing a user does is one tool**, named "verb_noun". Similar ways of doing it are told apart by parameters, not split into several tools.
- **The same kind of thing always has the same shape.** The answer from `ask_model` is exactly the same as the answer `job_result` returns; a `job_id` given by any tool can be used by every other tool.
- **A tool's description says what it returns first, then its parameters.** The descriptions of synchronous tools say plainly "to ask several questions at once, use `start_job`".
- **The first version only reads and asks.** It changes no settings; if changes are opened up later, the owner must also turn them on in the settings file, and they are off by default.
- **Tools that will never exist:** reading or replacing API keys, and making invite codes. Both are credentials, and once given to an agent they enter the model's context.
- **Identity comes from the environment, not from a parameter.** When called through brunna it is `BRUNNA_CALLER`; without it, the caller is this machine's owner, connected directly, and is served as usual. The name in `clientInfo` only goes into the record. Every call records its caller; no tool has a "who am I" parameter.
- **It talks only to this machine's host.** The MCP server runs on the agent's machine, over stdio, and connects only to this machine's host through its local interface, the same path the web page takes; it does not hold the front's key. The local interface's token and port are written by the host at every start into `secrets/page-token.json` next to the settings file (`{"token", "port"}`, permissions 600). MCP reads it again on every call, and the token never enters the agent's context. stdout carries only the protocol; logs always go to stderr. How it finds the host: through brunna, it reads `mcp.local.toml` in the workspace, which is not under version control; when the user connects it themselves, it uses the same lookup as `fjotur` (`--settings`, `FJOTUR_SETTINGS`, the location `fjotur install` recorded).
- **Answers are always text (JSON).** brunna passes on only text and images, and does not pass on tool annotations, so "read-only" is written in the tool descriptions. The server must answer `initialize` and `tools/list` within 20 seconds.
- **What can be seen is decided by role, as on the web page.** On a `supplier` machine, `get_pool` and `ask_model` both return `not_allowed`.

## Tools

### `get_pool`: see the pool's state

Returns: this machine's name and role, and the driver's name; how old this state is (`age_s`) and whether it is out of date (`stale`); each machine's state (`online`, `paused`, `yielded`, `offline`; telling "computing" apart from "idle" has to wait until the front reports how many pieces of work each machine has in hand, to be added later), the code for why it stepped aside (`pause`, `full_screen`, `on_battery`, `input`, or null if none), the kind of each unit and the memory it lends; and for each model, which devices hold it and which layers each computes.

Parameters: none.

Layer numbers count from 1 and include both ends, the same as on the web page and in `served_by`. The content is a tidied version of the local interface's `/api/status` and `/api/pool`, without local paths or English sentences giving reasons.

### `list_models`: which models can be asked

Returns: each model's name, version fingerprint (the first 12 characters of the sha256 of the weights in the list), size, number of layers, state (`ready` can be asked now, `downloaded` is downloaded but the pool cannot hold it now or its devices are not there, `not_downloaded`), and the reason when it cannot be asked.

Parameters: none.

### `ask_model`: ask one model and wait for it to finish answering

Returns (called "the answer" below; `job_result` returns exactly the same):

```json
{
  "text": "…",
  "model": "Qwen/Qwen2.5-14B-Instruct",
  "model_revision": "599bab54075a",
  "finish_reason": "stop",
  "temperature": 0.7,
  "seed": 1234567,
  "sampling": null,
  "deterministic": true,
  "served_by": {"layers": [{"device": "mini.gpu", "first": 1, "last": 26}], "helpers": [], "by_helper": false, "carries": 0},
  "metrics": {"queue_ms": 0, "first_token_ms": 0, "total_ms": 0, "input_tokens": 0, "output_tokens": 0, "tokens_per_second": 0},
  "interrupted": null,
  "warnings": []
}
```

- `metrics.queue_ms` is null in the first version: the front cannot yet tell how much time went to queueing and how much to reading the earlier text. This will be added later.
- `temperature` is the temperature actually used, and `seed` is the seed actually used to draw words (the one the request gave, or one the front made); both are null when taking the highest score. `sampling` appears only when the requested temperature was not followed (for example on a phone whose App has not been rebuilt yet), and says what was requested, what was actually used, and why. `deterministic` is true in two cases: taking the highest score, or drawing by a seed; the same request then writes the same text on any device with a whole-number engine. The pool has only whole-number engines for now; once floating point engines (MLX, torch, which draw different words) are mixed in, this has to change again.
- There are only temperature and seed; `ask_model` has no parameters such as top-k or top-p (the front does not support them yet either).
- `interrupted` is not an error: when a device steps aside or goes offline partway, the part already written is returned, `finish_reason` is `interrupted`, `interrupted` says which machines and the reason codes, and `warnings` also says so in a sentence. A partial failure does not make the whole call fail. (The front's own `/v1/chat/completions` is different: there an answer that breaks off is an error; see [joining.md](joining.md).)
- `warnings` holds things that make the result worse but should not cause a refusal, such as "the requested temperature 0.7 was 0 this time" or "the answer stopped at `max_tokens`".

Parameters:

| Parameter | Description |
| --- | --- |
| `model` | Required; a name from `list_models` |
| `messages` or `prompt` | One of the two; `messages` is in OpenAI's format, `prompt` is a shortcut for asking a single sentence |
| `system` | Optional |
| `temperature` | Optional, default 0 |
| `seed` | Optional; when the temperature is above 0 and none is given, the front makes one. The `seed` in the answer is the seed actually used; the same request with the same seed writes the same text on any device with a whole-number engine |
| `max_tokens` | Optional, default 1024 (for models that think first, the thinking counts toward it) |
| `thinking` | Optional, true or false: for models that can choose whether to think first (for example Qwen4), whether they think; if not given, the model's own default is followed. The thinking goes into the answer's `thinking`, separate from `text`; if the limit is reached while still thinking, before a single word of the answer, `warnings` says so |
| `timeout_seconds` | Optional, default 300, at most 800 (brunna waits at most 900 seconds when passing on one call) |

Past `timeout_seconds` it returns a `timeout` error, but that question does not stop: the error carries its `job_id`, and `next` says "get it later with `job_result`; for long questions, or several at once, use `start_job` instead".

### A set of asynchronous tools: `start_job`, `job_status`, `job_result`, `cancel_job`, `list_jobs`

Why they exist: several synchronous calls an agent sends at once get run one after another. To run them in parallel, hand them in first and check on them afterwards.

- **`start_job`**: returns `{"job_id", "state"}`, right away. One of two parameters: `ask` (its content is the same as `ask_model`'s parameters) or `command` (a command job, in the format of docs/job-contract.md). Asking a model and a command job are the same kind of job, and their `job_id`s work everywhere.
- **`job_status`**: returns something small: `state` (`queued`, `running`, `done`, `failed`, `cancelled`, `lost`), how many words have been written, and how long it has queued. Parameter `job_id`; `wait_seconds` is optional, at most 60, and it returns early when the state changes.
- **`job_result`**: a job that asks a model returns "the answer", exactly the same as `ask_model`; a command job returns its record and output (as job_result does now). When it is too long, get it in parts with `from_char` and `max_chars`. If it is not finished yet, it returns a `not_finished` error, with `state` attached to the error.
- **`cancel_job`**: returns the `state` after cancelling.
- **`list_jobs`**: returns this caller's jobs and the `state` of each, newest first. Parameter `state` is optional.

Jobs that ask a model run in the host, not in the MCP process: MCP lives as long as the agent's session, while the host keeps running. The local interface gains `POST /api/asks`, `GET /api/asks/<id>` and `DELETE /api/asks/<id>`, and the records are kept in the host's folder; MCP only passes messages along. What was not finished before the host restarted is marked `lost`, and the part already written is kept. Command jobs still live in the job service; a `job_id` starting with `ask-` is asking a model, anything else is a command job, and MCP routes it by that prefix, so for the agent it is one set of tools and one kind of id. A command job's `job_result` still gives the absolute path of each output and does not move files.

The current `job/mcp.py` (`submit_job` and three others, command jobs only) is merged into this set: `submit_job` is renamed `start_job`, and the old name and old parameters (`which`, `key`) stay until the callers on brunna have all switched, then they are removed. A command job's key cannot start with `ask-`.

## Errors

When a tool fails, it returns **a tool result marked as an error** (`isError: true`) whose content is a piece of JSON text, not a sentence such as "Error: …"; otherwise the agent would use that sentence as the answer. MCP says tool failures are to be returned this way, and this way they always reach the agent's model; JSON-RPC errors are used only for errors in the protocol itself (no such method, not JSON). That JSON has `error` (one sentence in English) and:

- `code`: the same set of codes as the web page: `unknown_model`, `not_allowed`, `driver_unreachable`, `not_driver`, `busy`, `timeout`, `not_finished`, `not_found`, `bad_request`, `failed`.
- `next`: what can be done next, one sentence in English.
- The valid options, for example `unknown_model` comes with `available` (the models that can be asked now), and `not_found` for a job comes with the few most recent `job_id`s.

Unreasonable parameters (no such model, `max_tokens` not positive, `timeout_seconds` over 800) are refused before anything runs. A mistyped `job_id` does not start a new job.

## On member machines

Asking a model has to go through the meeting point to the driver; this is the step "members talk through the meeting point". Until then, `ask_model` and the `ask` of `start_job` on a member return `not_driver`, with `next` saying "use it on <driver>, or wait for this machine to be updated". `get_pool` and `list_models` work on members as usual (when the role is `owner`).

## Opened later

- **Tools that change things** (`pause_device`, `resume_device`, `set_lend`, `download_model`): they appear in `tools/list` only when the owner turns them on in the settings file; those that change the whole pool exist only on the driver.
- **Progress notifications**: the synchronous `ask_model` sends MCP progress notifications (the number of words written so far). First see whether Claude Code shows them; if it doesn't, this is not done.
