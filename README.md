[中文](README.zh-TW.md)

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mark-animated-dark.svg">
  <img alt="" src="docs/images/mark-animated-light.svg" width="96" height="96">
</picture>

<h1>Fjotur</h1>

<h3>Connect your devices. Run LLMs none of them can run alone.</h3>

[![Release](https://img.shields.io/github/v/release/fjotur/fjotur)](https://github.com/fjotur/fjotur/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

[Install](#install) · [Quick start](#quick-start) · [Updating](#updating) · [Features](#features) · [Models](#models) ·
[How it works](#how-it-works) · [Limitations](#status-and-known-limitations) · [Docs](#documentation) · [Contributing](CONTRIBUTING.md)

</div>

---

Fjotur joins the computers you already have, a Mac and a Windows PC with an NVIDIA card for example, so that they run one
AI model together. Each lends only the memory it can spare. Apps on your own
computers in the pool can use it through an OpenAI-compatible address.

## Install

One computer is enough to start: a Mac with Apple silicon, a Windows PC or a Linux machine. Add more on the same network
for a bigger model or a longer context.

On each Mac or Linux machine (a terminal):

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

On each Windows PC (PowerShell; not yet with [Smart App Control](docs/when-it-fails.md#installing) on):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

It needs no administrator rights, keeps Fjotur running and opens its page in a browser. For `fjotur` commands, open a
new terminal. Step by step: [docs/install-guide.md](docs/install-guide.md).

## Quick start

Create the pool on **the first computer**, best the one that stays on most: while it is off or asleep, the pool stops.
On the page the installer opened, pick a model, or in a terminal:

```bash
fjotur pool create
```

It picks the largest model that fits, downloads it the first time (0.6 to 5 GB), and prints a line starting with `ready`
when it is done. For a larger one, name it: `fjotur pool create --model Qwen/Qwen4-35B-A3B`.

To add another computer, run this on the first one, then `fjotur join` on the other, and paste the invite it printed:

```bash
fjotur invite macbook
```

Ask something on the local page's Chat (`fjotur open`). If an answer comes back, it works.

From your own program, on any of your computers in the pool (address and key: its page, *API access*;
[joined before 1.12](docs/install-guide.md#4-ask-questions): turn it on first):

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}],
       "temperature": 0.8, "seed": 7}'
```

From a coding tool, with `opencode` or `codex` in place of `claude-code` for those
([what each needs, and which model to choose](docs/coding-tools.md)):

```bash
fjotur connect claude-code --write --check
```

Every command is in [docs/install-guide.md](docs/install-guide.md#common-commands).

## Updating

Update every machine in the pool. With 1.10.1 or earlier, run the [install command](#install) again, the first computer
first; from 1.11.0 on, `fjotur upgrade` does it, in any order. Nothing has to be invited again. To take Fjotur off a machine, see [the guide](docs/install-guide.md#taking-fjotur-off-a-machine).

## Features

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="The local page: Qwen4-35B-A3B computing with its 40 layers split between a Mac mini and a PC's NVIDIA card, and a batch under way" src="docs/images/overview.png" width="800">
</picture>
</p>

- **Pools your machines.** The model is split by its layers across the devices that have room: Macs, NVIDIA cards and
  processors together.
- **The computer you use can lend too.** You decide how much memory. It stops by itself while something fills the screen or
  a laptop runs on its battery.
- **An answer survives a lending machine leaving,** where the others have room for its part. The first computer has to stay on.
- **One endpoint:** OpenAI's, Anthropic's and Ollama's formats, and an [MCP server](docs/mcp.md) for agents.
- **Batches:** many documents or a table's rows with one instruction, on the page or by [OpenAI's batch API](docs/web-api.md).
- **The same text on every kind of device.** The engine computes in whole numbers, so the same request writes the same text
  whichever devices run it ([what was checked](docs/models.md#same-text-measured)).
- **Your machines, your network.** Connections are encrypted, with no account with us and no server of ours in between. An
  invite works like a key: a machine that joins can see what it is given to work on, so invite only machines you trust.

## What it runs on

| Machine | |
| --- | --- |
| Mac with Apple silicon | Supported |
| Windows or Linux with an NVIDIA card | Supported: the card, and the processor beside it |
| Windows or Linux without one, or Linux on Arm | Supported, on the processor |
| AMD or Intel graphics cards | Not yet |

A Mac mini (M4 Pro) and an RTX 4070 Ti together read a new prompt of about 6,200 tokens in 34 seconds and write 22 tokens a
second with Qwen4-35B-A3B. More setups, and how they were measured, are in
[docs/models.md](docs/models.md#speed-measured).

## Models

| Model (its name in a command) | Download | Suggested to lend, one machine alone |
| --- | --- | --- |
| `Qwen/Qwen3.6-35B-A3B` | 22 GB | 23.7 GiB |
| `Qwen/Qwen4-35B-A3B` | 30 GB | 21.4 GiB |
| `Qwen/Qwen4-35B-A3B-4bit` (the same model from a 4-bit file: closer to the original, and larger) | 38 GB | 26.8 GiB |
| `ornith-ai/Ornith-1.5-35B-A3B` (by ornith-ai; its weights are closest to those of Qwen3.6-35B-A3B) | 22 GB | 24.2 GiB |
| `Qwen/Qwen3.8-27B` | 21 GB | 24.4 GiB |
| `Qwen/Qwen3.5-4B` (the default where 8.1 GiB or more can be lent) | 4.9 GB | 6.8 GiB |
| `Qwen/Qwen2.5-0.5B-Instruct` (the default below 4.0 GiB) | 0.6 GB | 2.5 GiB |
| `Qwen/Qwen2.5-1.5B-Instruct` (the default from 4.0 GiB) | 1.8 GB | 3.7 GiB |
| `Qwen/Qwen2.5-14B-Instruct` | 15 GB | 16.2 GiB |
| `Qwen/Qwen2.5-32B-Instruct` (retired: only for a pool that has it already) | 33 GB | 35.1 GiB |

[Split over several machines](docs/models.md#how-much-to-lend-when-a-model-is-split), a model needs more, as do more or
longer chats; the Models screen says how much is short. Fjotur uses its own files, not GGUF files you have. They are
[close to the originals](docs/models.md#close-to-the-original-model), not the same.

## How it works

The first computer takes requests and decides where each part of the model runs. Each device holds a range of layers, and a
request flows through them in order. The others connect out to the first computer, so only that one has to be reachable.
[docs/architecture.md](docs/architecture.md) has the rest.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pool-dark.svg">
  <img alt="Your app talks to one endpoint; layers 1 to 22 of a 40-layer model run on a Mac mini's processor, layers 23 to 40 on a PC's NVIDIA card, connected over your own network" src="docs/images/pool-light.svg" width="800">
</picture>

## Status and known limitations

- **Known issues of this release** are under its version in the [changelog](CHANGELOG.md), with what to do meanwhile.
- **Models:** only those in the table, and text only: they can't read images.
- **Reading a long new prompt is the slow part,** and as installed a pool often
  [remembers no conversation](docs/host.md#remembering-conversations), so each turn reads all of it again.
- **Your own machines only.** If you join a pool someone else made, their computer sees what you ask in it, and can run
  programs on yours if you turn command jobs on, which are off as installed.
- **Outside the home,** reaching the pool needs [Tailscale](docs/install-guide.md#using-tailscale) for now.
- **Systems and drivers** that were tested, and what a Linux desktop can't detect:
  [docs/install-guide.md](docs/install-guide.md#systems-and-drivers).

## What it connects to

Nothing is sent to us: this release collects no usage statistics. Besides your own machines, it connects only to these
services: while installing, GitHub, PyPI and, with an NVIDIA card, `download.pytorch.org`; while running, Hugging Face for
the models you choose, and Tailscale only if your pool uses it. A command job also fetches the inputs you give it from
where you say.

## Documentation

Every document is in English and in Traditional Chinese (`docs/<name>.zh-TW.md`).

| Document | What it covers |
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
[CONTRIBUTING.md](CONTRIBUTING.md). Questions and ideas go in this repository's issues; companies that want to use
Fjotur can email us from [fjotur.com](https://fjotur.com/#pricing). To report a security problem, use GitHub's private
vulnerability reporting on this repository rather than a public issue; [SECURITY.md](SECURITY.md) says what to send and what counts.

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

Fjotur works on its own. It is also a service of [brunna](https://github.com/imaknas/brunna), a self-hosted platform that
lets coding agents work under rules you set; [brunna-service.yaml](brunna-service.yaml) is how brunna runs it.
