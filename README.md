[中文](README.zh-TW.md)

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-animated-dark.svg">
  <img alt="" src="docs/images/mark-animated-light.svg" width="96" height="96">
</picture>

<h1>Fjotur</h1>

<h3>Connect your devices. Run models none of them can run alone.</h3>

[![Release](https://img.shields.io/github/v/release/fjotur/fjotur)](https://github.com/fjotur/fjotur/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[Install](#install) · [Updating](#updating) · [Quick start](#quick-start) · [Features](#features) · [Models](#models) ·
[How it works](#how-it-works) · [Limitations](#status-and-known-limitations) · [Docs](#documentation) · [Contributing](CONTRIBUTING.md)

</div>

---

Fjotur joins the machines you already have, a Mac
and a Windows PC with an NVIDIA card for example, into one AI machine behind one OpenAI-compatible endpoint, so they
run one model together, each lending the memory it can spare. For the [models compared so far](#same-text-measured),
whichever device does the work writes the same text for the same request, and if one is switched off mid-answer while
another has room for its part, the answer carries on with the same text after a pause.

## Install

One computer is enough to start: a Mac with Apple silicon, a Windows PC or a Linux machine (see [what it runs on](#what-it-runs-on-and-how-fast)).
Add more on the same network (the same Wi-Fi or cable) for a bigger model or a longer context. On a Mac, macOS asks once whether Fjotur may find
devices on the local network; allow it. Using the pool from outside the home still needs a free Tailscale account,
signed in with the same account on each machine, and `fjotur pool create --network tailnet`.

On each Mac or Linux machine (a terminal):

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

If Linux says `curl` is not found, as on a freshly installed Ubuntu desktop, run `sudo apt install curl` first (that alone
needs an administrator's password), then the line above again.

On each Windows PC (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

The installer needs no administrator rights. It downloads a fixed version of `uv` (Python's installer) and checks its SHA-256, then sets up a fixed Python, Fjotur
and what this machine's
engine needs, and ends by keeping Fjotur running and opening
its local page in the browser (over ssh, it prints the page's address instead). The step-by-step guide,
with what to do when stuck, is [docs/install-guide.md](docs/install-guide.md).

To type `fjotur` commands, open a new terminal (or PowerShell) window afterwards: the one you installed from may not find
them.

## Updating

Update every machine in the pool: each one is updated on its own.

On a Mac or a Linux machine (a terminal):

```bash
fjotur upgrade
```

On a Windows PC, run the install command again (PowerShell). Coming from 1.10.1 or earlier, then restart the computer
and log in: until then the Fjotur already running is the old one ([why](#status-and-known-limitations)).

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

### Taking it off a machine

`fjotur uninstall` stops Fjotur running on a machine. `fjotur uninstall --purge` also removes everything
else it put there: its settings (on the machine that made the pool, the pool's keys too), the downloaded models, the
installed program, the `fjotur` command and, on a Mac, Fjotur.app. It lists each with its size and asks first. The
Python and the download cache that `uv` keeps are left, as other programs may use them: `uv cache clean` empties the
cache.

## Quick start

On the machine that stays on most, create the pool: on the page the installer opened, pick a model and how much memory
to keep for yourself, or in a terminal run the command below. The first time, it downloads a model (by default Qwen3.5 4B,
about 5 GB, where the machine lends 7 GiB or more as the pool is made, otherwise Qwen2.5 1.5B, about 2 GB):

```bash
fjotur pool create
```

The first time on a Windows PC, `fjotur pool create` and `fjotur join` build the engine for its processor: two or three
minutes in which nothing is printed. Let it finish.

For Qwen4-35B-A3B, a larger mixture-of-experts model, name it instead. It downloads about 30 GB once and needs about
20 GiB lent in all. One machine that lends enough runs it by itself; or, for example, a Mac lending 11 GiB and a PC
with a 12 GB NVIDIA card run it together. If it doesn't fit, the local page says how much more memory it needs, and *This device* is where a machine lends more. The first start
measures each device for a few minutes before it answers.

```bash
fjotur pool create --model Qwen/Qwen4-35B-A3B
```

Invite each other machine from the first one. It prints an invite, a line starting with `fj1.`; on the other machine,
run `fjotur join` and paste it when asked:

```bash
fjotur invite macbook
```

```bash
fjotur join
```

On the driver, the machine that made the pool, ask it something: on the local page's Chat screen (`fjotur open`), or from
a program running on that machine. `fjotur endpoint` prints the address, the models the pool serves and where the key is; `<model>` is
one of those names, such as `Qwen/Qwen3.5-4B`. In a Mac or Linux terminal:

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}],
       "temperature": 0.8, "seed": 7}'
```

In PowerShell on Windows:

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

A tool made for Ollama that lets you enter a key, such as Open WebUI, takes the same address without `/v1`; what
it can't do there is in [docs/web-api.md](docs/web-api.md).

To use the pool from a coding tool, run this on the driver, with `opencode` or `codex` in place of `claude-code` for
those. Then start the tool on that machine too, since the endpoint answers only there:

```bash
fjotur connect claude-code --write --check
```

Claude Code needs the model served for at least 8,192 tokens. Qwen3.5 4B, Qwen2.5 0.5B and Qwen2.5 1.5B
start at 2,048, so choose 8K on the Models screen first (Qwen3.5 4B goes on up to 128K). Qwen2.5 14B and 32B hold 2,048 at
most, so they can't be used from a coding tool. Qwen4-35B-A3B and the other larger models start at 8,192. What each tool
needs is in [docs/coding-tools.md](docs/coding-tools.md).

| Command | What it does |
| --- | --- |
| `fjotur open` | Opens the local page |
| `fjotur status` | What this machine is doing now |
| `fjotur endpoint` | The endpoint's address, the models it serves and where its key is (on the driver) |
| `fjotur connect <tool> --write` | Sets Claude Code (`claude-code`), OpenCode (`opencode`) or Codex CLI (`codex`) to use the pool: [docs/coding-tools.md](docs/coding-tools.md) |
| `fjotur pause` / `fjotur resume` | Stop lending this machine / lend it again |
| `fjotur leave` | This machine leaves the pool |
| `fjotur logs` | This machine's recent log |
| `fjotur upgrade` | Installs the newest release, checked against its owner's signature as the installer does. On Windows, run the install command again instead: see [Updating](#updating) |
| `fjotur run --memory <GiB> [--each 'data/*'] -- <command>` | Hands this folder and a command to the pool as command jobs, one for each file `--each` matches; `--memory` is the most one of them needs, and it shows the plan first. Command jobs have to be [turned on](docs/job-contract.md#turning-command-jobs-on) first |
| `fjotur wait` / `fjotur get` / `fjotur cancel` `<batch>` | Follows a batch of command jobs / fetches what is done into `./fjotur-out/` / stops it |
| `fjotur jobs status` | The command jobs running and queued on this machine |

## Features

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="The local page: Qwen4-35B-A3B loaded with its 40 layers split between a Mac mini and a PC's NVIDIA card; a batch is under way, and while the PC's owner is using it, the Mac mini carries on alone" src="docs/images/overview.png" width="800">
</picture>
</p>

- **Pools your machines.** A Mac with Apple silicon, a Windows PC with an NVIDIA card, and their processors join one
  pool. The model is split by its layers across the devices that have room, and the local page shows where each layer
  runs.
- **One endpoint, in the formats apps speak.** OpenAI's chat completions and Responses, Anthropic's Messages, and
  Ollama's, for a tool that lets you enter a key, such as Open WebUI. An MCP server for agents is included
  ([docs/mcp.md](docs/mcp.md)).
- **Your coding tool on your own machines.** `fjotur connect` sets up Claude Code, OpenCode or Codex CLI to use the
  pool's model instead of a provider's ([docs/coding-tools.md](docs/coding-tools.md)). Claude Code needs the model served
  for at least 8,192 tokens. As installed, a pool often [remembers no conversation](docs/host.md#remembering-conversations),
  and then every turn reads the whole conversation again.
- **Models switched on the page.** Download a model on the Models screen and press Run: the pool serves it in
  place of the one before. It is refused, with nothing changed, while the pool has work or the model doesn't fit; there is [one more thing to know](#status-and-known-limitations) if you chose a length before.
- **Batches.** Hand in many documents or a table's rows with one instruction on the local page, or use OpenAI's batch
  API ([docs/web-api.md](docs/web-api.md)). Your own programs can be shared out too, once
  command jobs are [turned on](docs/job-contract.md#turning-command-jobs-on): `fjotur run` hands a folder and a command
  to the pool, one job for each file.
- **The same text on every kind of device.** Fjotur's own engine computes in whole numbers, so the same request (the
  same temperature and seed) writes the same text whichever devices run it. Which models this has been checked for, and on which devices, is in
  [the table below](#same-text-measured). Another machine can recompute an answer and
  compare it word for word.
- **Whole-number weights, measured against the original.** Each open-weight model is turned into whole numbers
  once, and the result is checked against the original model on the same questions:
  [how close it is](#close-to-the-original-model).
- **Your machines, your network.** Machines on the same Wi-Fi or cable reach each other directly: nothing else to
  install, no account with us and no server of ours in between. To use the pool from outside the home, machines join
  over your own [Tailscale](https://tailscale.com) network instead, which may pass their traffic through its relay
  servers, still encrypted so that the relay can't read it.
- **Your machine comes first.** A machine steps aside while something fills its screen or a laptop runs on its
  battery, and comes back when it is free.

## What it runs on, and how fast

| Machine | |
| --- | --- |
| Mac with Apple silicon | Supported |
| Windows with an NVIDIA card | Supported: the card, and the processor beside it |
| Windows without an NVIDIA card | Runs on the processor. Every release is installed on a clean Windows machine with no card, which makes a pool of the smallest model and answers a question |
| Linux with an NVIDIA card | Supported: the card, and the processor beside it. Checked on Ubuntu 24.04 with a Tesla T4 on x86_64, in a pool driven from Windows |
| Linux without a card, or on Arm | Runs on the processor. Every release is installed on two clean Ubuntu 24.04 machines with no card, one x86_64 and one Arm, which each make a pool of the smallest model and answer a question |
| AMD or Intel graphics cards | Not yet |

Measured on 2026-12-21 with version 1.10 and Qwen4-35B-A3B, the 3-bit file this release serves: one request at a
time, a new text each time, thinking on, so a prompt counts as read when the first thinking token appears. Nothing
else used the pool meanwhile; the Mac mini's load average before each run was between 0.5 and 8.2. Each cell gives the
time to read the new prompt, then how fast the answer was written, from the median time between its pieces. About 1K, 8K and the shorter prompts below are the
median of three runs, leaving out the first request, which also loads the model; the longer ones are one run each.

| Machines (layers each holds) | About 1K | About 8K | About 32K | About 64K | About 128K |
| --- | --- | --- | --- | --- | --- |
| A Mac mini (M4 Pro) lending 11 GiB to its processor, and an RTX 4070 Ti 12 GB in a Windows PC (22 + 18; 21 + 19 for 32K) | 1,081 tokens in 4.5 s; 32 tokens/s | 8,003 in 26.0 s; 27/s | 31,901 in 99.3 s; 22/s | Does not fit | Does not fit |
| A Mac mini lending 18 GiB to its processor, and the RTX 4070 Ti (35 + 5; 33 + 7 for 128K) | | | | 64,464 in 334 s; 26/s | 127,925 in 667 s; 21/s |
| One Windows PC: its processor, lending 16 GiB, and its RTX 4070 Ti (21 + 19) | 1,081 in 6.5 s; 14/s | 8,003 in 44.2 s; 13/s | 31,901 in 184 s; 10/s | | |
| The Mac mini's processor alone, lending 30 GiB (40) | | | | 64,464 in 392 s; 38/s | 127,925 in 808 s; 34/s |

These pools were laid out by writing alone, as a pool is when its devices have not all been timed for reading; one
whose devices have been may split the layers otherwise, and read long prompts at another speed.

Shorter prompts on the first setup: 569 tokens in 3.2 s, 1,952 in 7.0 s; on the one-PC setup, 4.3 s and 10.9 s.

With 1.10.1, that one PC also answered a prompt of 64,456 tokens, its first token after 436 s, and one of 127,916, after
1,194 s.

Reading a long new prompt is the slow part. While the pool still remembers a conversation, its next turn reads only what
is new: on that PC, the first token of a second turn came after 0.6 s when it was remembered, and after 23 s when it was
read whole. The pool remembers
up to four conversations, as many as fit in memory beside the model, and **as installed that is often none**. The Models
page says how many, beside the context length. How to have it remember one, and what that costs, is in
[docs/host.md](docs/host.md#remembering-conversations).

Only a small result passes between the machines for each token, never the weights. The one-PC setup is slower because
the layers that don't fit on the card run on the PC's processor, which is slower at this than the Mac's.

## Models

| Model | Kind | Split across machines | Same text on every kind of device |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | mixture of experts, 40 layers | yes: served with 28 layers on a Mac mini's processor and 12 on an RTX 4070 Ti; whether that text is one machine's has not been checked | not checked yet |
| Qwen4-35B-A3B | mixture of experts, 40 layers | yes | yes, on the three kinds in [the table below](#same-text-measured) |
| Qwen4-35B-A3B-4bit (the same model from a 4-bit file: closer to the original, and larger) | mixture of experts, 40 layers | served on one Mac mini lending 26 GiB; across two machines not measured yet | not checked yet |
| Ornith-1.5-35B-A3B (by ornith-ai; its weights are closest to those of Qwen3.6-35B-A3B) | mixture of experts, 40 layers | yes: served with 35 layers on a Mac mini's processor and 5 on an RTX 4070 Ti; whether that text is one machine's has not been checked | not checked yet |
| Qwen3.8-27B | linear and full attention, 64 layers | yes: served with 45 layers on a Mac mini's processor and 19 on an RTX 4070 Ti; whether that text is one machine's has not been checked | not checked yet |
| Qwen3.5 4B (the default where 7 GiB or more is lent) | linear and full attention, 32 layers | between two units on one machine (7 and 25 layers), with the same text; across two machines not checked yet | yes, on the M4 Pro processor and an NVIDIA T4 |
| Qwen2.5 0.5B Instruct | dense, 24 layers | yes | yes |
| Qwen2.5 1.5B Instruct (the default where less than 7 GiB is lent) | dense, 28 layers | yes | yes |
| Qwen2.5 14B Instruct | dense, 48 layers | yes | yes |
| Qwen2.5 32B Instruct | dense, 64 layers | not yet (one machine's processor) | not checked yet |

These are the models this release supports; each is pinned to a version of the original and to the hash of its
whole-number file.

## Same text, measured

For the same model and the same request, these devices gave identical hashes of the scores, of the text written, of
its scores and of the saved state (— means not recorded):

| Model | Apple M4 Pro, processor | x86 processor (Windows) | NVIDIA RTX 4070 Ti | Apple GPU (Metal) |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | not checked yet | not checked yet | not checked yet | — |
| Qwen4-35B-A3B | same | same | same (layers 2 to 39 on the card, in four parts; the rest on the x86 processor) | not supported yet |
| Ornith-1.5-35B-A3B | not checked yet | not checked yet | not checked yet | — |
| Qwen3.8-27B | not checked yet | not checked yet | not checked yet | — |
| Qwen3.5 4B | same | — | — | — |
| Qwen2.5 0.5B | same | same | same | same |
| Qwen2.5 1.5B | same | same | same | — |
| Qwen2.5 14B | same | same | same (24 layers on the card) | — |

How the whole-number model is defined, step by step, is in [reference/integer_spec.py](reference/integer_spec.py);
every engine core is checked against it bit for bit. Qwen3.5 4B was also run on a rented NVIDIA T4: the card's scores
matched the definition bit for bit, and the text written through the front matched the M4 Pro processor's turn by turn.
Qwen3.8-27B has not been compared between devices yet: on the M4 Pro processor its scores after a short text matched
the definition bit for bit, and that is all that is recorded.

## Close to the original model

Fjotur turns a model's weights into integers once: 8-bit for Qwen2.5 and Qwen3.5 4B; Qwen3.8-27B keeps the bits of the community 4-bit file it is made from; for Qwen4-35B-A3B, so that it fits on home
machines, experts mostly at 3 bits (a few at 4 or 5), its large word table at 4 and the rest at 6 to 8. That makes a model close to the original, not the same. Against
the original model run in 32-bit floating point:

| Model | Multiple-choice answers right: original → whole-number | Same answer as the original |
| --- | --- | --- |
| Qwen2.5 0.5B | 235 → 227 of 600 | 551 of 600 |
| Qwen2.5 1.5B | 165 → 159 of 300 | 277 of 300 |

The questions are answered by their first letter, with no examples, so the numbers can't be compared with published
scores; with 300 questions, a difference under about 5 points is noise. Over eight conversations in the model's own
chat format, the next word the model scores highest is the original's at 94.3% of 1,624 positions for 0.5B and 93.5%
for 1.5B. Qwen3.5 4B, made from the original's own files and read the same way against those weights run in 64-bit
floating point, is the original's at 97.1% of 1,718 positions, and at 97.4% of the 1,332 positions in the answers; its multiple-choice questions have not
been asked yet. The 14B and 32B files are to be made again, and their numbers are left out until then.

Qwen3.8-27B, read the same way against its original weights, is the original's at 92.0% of 2,050 positions over
eight conversations, and at 95.6% of the 1,332 positions in the answers. The community 4-bit file it is made from,
computed in floating point, is itself at 93.7% and 96.1%; against that file, the whole-number model is the same at
98.7% of the answer positions. One known limit: 54 of its 248,320 tokens, and about 900 more slightly, are read
differently from the original (fragments of web-page boilerplate and of rare words, which ordinary prose and code
seldom contain), so a text that has one may be answered differently.

Qwen4-35B-A3B, read the same way against its original weights, is the original's at 86.7% of 1,802 positions over
eight conversations, and at 89.5% of the 1,316 positions in the answers. The community 3-bit file it is made
from, computed in floating point, is itself at 86.8% and 89.4%, so nearly all of that gap is the 3-bit file's; against
that file, the whole-number model is the same at 94.4% of the answer positions. Against the same 4-bit weights computed in floating
point, whole numbers answered 222 of 300 questions right to their 218, and 44 of 50 checkable tasks on both, so no
loss could be measured; the 3-bit file now shipped is level with that 4-bit file (243 and 240, 43 and 44). A 4-bit
file of it is also listed, as Qwen4-35B-A3B-4bit (35.5 GiB in place of 28.3): made from a community 4-bit file, it
is the original's at 89.5% of the 1,802 positions and at 92.5% of the 1,316 in the answers, against the 3-bit file's
89.5% there, and on one Mac mini it needs 26 GiB lent where the 3-bit file needs 20. Long answers have not been
measured for any model.

Qwen3.6-35B-A3B, made from a community 4-bit file and read the same way against its original weights, is the original's at 95.9% of 1,718 positions over eight conversations, and at 96.1% of the 1,332 positions in the answers. Ornith-1.5-35B-A3B, made from its publisher's 4-bit file, is at 89.2% and 92.6%; that 4-bit file, computed in floating point, is itself at 88.7% and 91.7%, so its gap is the file's, not the whole numbers'. On both, the scores after a short text matched the definition bit for bit on the M4 Pro processor.

## How it works

One machine, the driver, takes requests and decides where each part of the model runs. A model is cut into ranges of
layers; each device that has room holds one range, and a request flows through them in order, one token at a time. The
other devices connect out to a meeting point on the driver over your home network or tailnet, so only the driver has
to be reachable. On Windows, the first `fjotur pool create` asks once for an administrator's approval to let machines on
the same network reach it.
The engine on every device computes in whole numbers, following one written specification, which is why an Apple GPU,
an NVIDIA card and a processor write the same text and can check each other.

When a device leaves in the middle of an answer, its layers are loaded where there is room and the answer goes on. That
takes seconds for a small model. For the 35B mixture-of-experts model it took about a minute, measured with an earlier
4-bit file of it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pool-dark.svg">
  <img alt="Your app talks to one endpoint; layers 1 to 24 of a 48-layer model run on a Mac mini's GPU, layers 25 to 48 on a PC's NVIDIA card, connected over your own network" src="docs/images/pool-light.svg" width="800">
</picture>

## Status and known limitations

Not yet: other model families, and machines of people you don't know.

- **Models:** only the [models](#models) in the table, all from one family so far. Qwen4-35B-A3B: a 12 GB card
  can't hold all of it, so the card's column was checked a part at a time; on a Mac it runs on the processor, because
  the Mac GPU core doesn't compute its kinds of layer.
- **Long thinking:** Qwen4-35B-A3B thinks before it answers, and the prompt, the thinking and the answer share the
  context length the pool serves (8K to 128K, chosen on the page). Everyday questions fit in 8K; there, one hard
  counting problem used all of it thinking and gave no answer. The chat
  says when a reply hit that limit; turning Think off there leaves the positions to the answer.
- **Known issues of this release** are under its version in the [changelog](CHANGELOG.md), with what to do meanwhile.
- **Upgrading on Windows (1.5.0 to 1.10.1):** `fjotur upgrade` can fail with `[WinError 32]` and leave the version there
  before. Run the [install command](#install) again instead, then restart the computer and log in: until then the
  Fjotur already running is the old one.
- **Switching models after choosing a length (1.10.0 and 1.10.1):** if you chose a context length on the Models screen,
  switching to another model there can leave the pool serving nothing for up to 30 minutes. What to do first is under
  1.10.1 in the [changelog](CHANGELOG.md).
- **Close to, not the same as, the original model.** The whole-number model differs a little from the floating-point
  one it was made from, so for the same prompt it does not always choose the same tokens the original would
  ([measured](#close-to-the-original-model)).
- **"Same text on every device" holds between Fjotur's whole-number engines,** not for floating-point engines such
  as MLX or PyTorch, which a pool can also use.
- **Sampling:** temperature, seed, `top_k`, `top_p`, `presence_penalty` and `frequency_penalty`. A device running an
  older Fjotur than the driver turns away a request that asks for the last four.
- **Speed** depends on your machines and the link between them. The numbers in the docs were measured on a few
  machines and are not general results.
- **Your own machines only.** Pools are for machines you own or trust; lending to and borrowing from strangers is not
  part of this repository. Command jobs, too, take programs only from your own projects and run them only on your own
  machines; they are not a way to run other people's work. If you join a pool someone else made, its driver can see
  everything you ask in that pool, and if you lend your machine to command jobs (it isn't lent unless you turn that
  on), the driver can run programs on it under your account.
- **Systems:** tested on macOS with Apple silicon, on Windows with NVIDIA cards, on Ubuntu 24.04 with an NVIDIA card,
  and on Ubuntu 24.04 without a card, on x86_64 and on Arm. On Linux, Fjotur runs as
  your own background service, with no `sudo`, and comes back after a restart.
- **Linux desktops:** a Linux machine without a screen always lends. Typing or moving the pointer makes a machine step
  aside only if you turn that on ("This device is in use", under This device on its local page). Fjotur can tell on
  GNOME, and on KDE under X11; on KDE under Wayland it can't yet. On Wayland it can't see a full-screen window either,
  so there it keeps lending until you pause it. Checked in
  virtual machines running GNOME 46 and KDE Plasma 5.27, not yet on a Linux desktop someone sits at.
- **NVIDIA drivers:** the installer reads which CUDA the card's driver runs (`nvidia-smi`, top right). 13.2 or newer
  gets PyTorch 2.15.0 built for CUDA 13.2, checked on a real card; 12.6 to 13.1 gets PyTorch 2.14.1 built for CUDA 12.6,
  not yet checked on a real card; older drivers stop the install with a request to update the driver first.
- **Outside the home:** reaching the pool from outside the home needs Tailscale for now.

## What it connects to

Nothing is sent to us: this release collects no usage statistics. Besides your own machines, it connects only to these
services:

- **While installing:** GitHub (the release, and fixed versions of `uv` and of Python), PyPI (Python packages), `download.pytorch.org` (PyTorch, on a
  machine with an NVIDIA card only).
- **While running:** Hugging Face, to download the models you choose; and, only if your pool uses it, Tailscale
  (its coordination server learns which machines are yours; it does not see what they send each other). A command job
  also fetches the inputs you give it from where you say.

## Device catalog

The device catalog is to show which machines, pooled, run which model, and how fast. From the local page, *Make a device
catalog report* runs one standard test (about a minute, while the pool serves Qwen2.5 1.5B or 14B) and shows the report it would share: each device's kind,
model and memory, the system's major version, the speed and the hash of the answer; never machine names, addresses,
keys or anything you asked. In this release the report stays with you: you can copy it, and nothing sends it anywhere.
Sending opens once the catalog's terms say what is collected, who keeps it, what it is used for and how to have an
entry removed.

## Documentation

Every document is in English and in Traditional Chinese (`docs/<name>.zh-TW.md`).

| | |
| --- | --- |
| [docs/install-guide.md](docs/install-guide.md) | Step-by-step install, and what to do when stuck |
| [docs/ai-setup.md](docs/ai-setup.md) | For an AI assistant setting Fjotur up for someone: what to run, what to ask, how to tell it worked |
| [docs/architecture.md](docs/architecture.md) | How the pool is built: units, placement, what is decided where |
| [docs/wire.md](docs/wire.md) | The protocol between machines, frame by frame |
| [docs/cores.md](docs/cores.md) | The whole-number engine on each kind of processor |
| [reference/](reference/) | The whole-number model's specification and reference implementation |
| [docs/mcp.md](docs/mcp.md) | The MCP tools for agents |
| [docs/coding-tools.md](docs/coding-tools.md) | Claude Code, OpenCode or Codex CLI with the pool as their model: `fjotur connect` |
| [docs/host.md](docs/host.md) | A machine's settings file (`host.toml`), and how the pool remembers conversations |
| [docs/web-api.md](docs/web-api.md) | The local page and the API behind it |
| [docs/privacy.md](docs/privacy.md) | What stays on your machines, and what another member's machine can see |
| [docs/job-contract.md](docs/job-contract.md) | Command jobs: what one is handed in as, and what comes back |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |
| [docs/releases.md](docs/releases.md) | How versions are numbered, and how a release is checked and signed |

## Contributing and security

Contributions are welcome under the same license; sign off each commit with `git commit -s`. See
[CONTRIBUTING.md](CONTRIBUTING.md). Questions and ideas go in this repository's issues. To report a security problem,
use GitHub's private vulnerability reporting on this repository rather than a public issue; [SECURITY.md](SECURITY.md)
says what to send and what counts.

## License

The code and documentation in this repository are licensed under the [Apache License 2.0](LICENSE): the engine, the
pool that runs one model across your own machines, the local web page, the API and MCP endpoints, and the meeting
point you can host yourself. The Fjotur name and logo are not; see [NOTICE](NOTICE).

What we promise:

- **The engine and the personal pool stay Apache 2.0.** We will not relicense the code in this repository to a more
  restrictive license. That is also why we ask contributors only for a [DCO sign-off](CONTRIBUTING.md), not a CLA.
- **Pooling your own machines stays free.** What this release does for machines you own (the pool, the local page,
  the OpenAI-compatible endpoint, the MCP server) will not be taken out of the free edition and sold back to you.
- **Your machines, no account.** Pooling your own computers needs no account with us and no server of ours. Nothing is
  sent to us automatically; sharing anything about your devices is something you choose to do, after seeing what it
  contains.

What is separate:

- **Commercial use** of the code is allowed on Apache 2.0's terms. The license covers the code; it gives no rights to
  the name or logo, to anyone's machines, or to any service we run.
- **The name and logo.** "Fjotur" and its logo identify this project and are not licensed with the code. A modified
  version, or a product or service built on this code, needs its own name and logo and must not suggest it is official
  or endorsed by us. Saying in plain text that it is derived from Fjotur is fine.
- **Paid offerings,** if and when they exist (for example tools for teams, device testing across many consumer
  machines, or a network for lending and borrowing idle machines), are separate products with their own terms. They
  may build on this code; pooling your own machines never needs them.

See [NOTICE](NOTICE) for attributions.

## The name

Fjotur (say "FYO-tur") is Old Norse *fjötur*, a fetter. In Norse myth the gods bound the wolf Fenrir with one:
Gleipnir, the ribbon the dwarves made from six things that do not exist, the sound of a cat's footsteps and the roots
of a mountain among them. It was thin as silk, and nothing could break it. Many machines that were never meant to work
together, bound into one.

## With brunna

Fjotur is one of the projects in the [brunna](https://github.com/imaknas/brunna) ecosystem. brunna is a self-hosted
platform that lets coding agents work on their own under rules you set.

Fjotur works on its own; you don't need brunna to use it. Under brunna it is a service: a project's agents call its
MCP tools to ask the pool's models and to hand command jobs to the pool, the owner decides which projects may call it,
and each call is recorded against the project that made it. [brunna-service.yaml](brunna-service.yaml) is how brunna runs
it (its CLI and MCP server, run in brunna's sandbox). Other projects in the same ecosystem include [The Crucible](https://github.com/imaknas/the-crucible), which asks
models from several families the same question side by side.
