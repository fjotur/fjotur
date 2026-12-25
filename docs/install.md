[中文](install.zh-TW.md)

# Install: a brand new Mac or Windows machine joins the pool within 15 minutes

This is the design from early December 2026, kept as a record. Several parts have changed since: the home network is the default, not Tailscale; the installer brings its own checked `uv` and installs signed files; and releases are on GitHub. To install, follow [install-guide.md](install-guide.md).

There is only one name: Fjotur. The package name, the import name and the command are all `fjotur`.

The bar for the personal edition (2026-12-01): without looking at the code, following one page of instructions, a brand new Mac and a brand new Windows machine join the pool and answer a question within 15 minutes.
This document is the design; the page for users is written separately (`docs/install-guide.md`).

## The user's steps

The first machine (the pool's owner):

1. Paste one command (Terminal on a Mac, PowerShell on Windows). It installs `uv` (a Python installer, which installs Python along with it) and `fjotur`,
   and picks the parts to install from this machine's hardware (the card's part only on Windows with an NVIDIA card).
2. The command checks Tailscale: if it is not installed, it says where to download it; if it is not logged in, it says "open Tailscale and log in"; it checks again every 5 seconds and goes on by itself once it is ready.
3. `fjotur pool create`: this machine becomes the driver and also lends its own computing (it first lists what it plans to lend, and the owner presses Enter to agree); choose a model (default 1.5B);
   keep running; wait until the first model has downloaded and the front can answer, then print the address and key for "connecting an app", and the command to type to add a second machine.

Other machines:

1. The same one-line install command (it waits for Tailscale the same way; log in to the same account).
2. On the driver, `fjotur invite <name>`, and paste the printed `fjotur join fj1....` into this machine.
3. `fjotur join` exchanges it for this machine's credentials, lists what it plans to lend (press Enter to agree), and keeps running; once this machine's unit has been scheduled by the pool, it says "joined, lending X".

## The parts

### The install command

- `install.sh` (macOS, Linux) and `install.ps1` (Windows), kept where releases are published. They do only three things: install uv (with uv's official install command),
  install `fjotur` with `uv tool install` (Python 3.13 is brought by uv), and run `fjotur setup`. The checks and explanations after that are all in `fjotur setup`
  (written in Python, with tests), not written once in each of the two shell scripts.
- Which parts are installed (optional dependencies in pyproject):
  - `whole`: numpy, ziglang (a C compiler; on a Mac there is no need to wait for the Xcode command line tools pop-up, and Windows already uses it);
  - `front`: transformers, jinja2 (tokenizing; only the driver needs them, but which machine will be the driver is known only at `pool create`, so they are installed everywhere by default; they are not large);
  - `card`: the CUDA build of torch (about 2.5 GB, installed only on Windows or Linux with an NVIDIA card; installed from PyTorch's index).
- **Where releases are published** is not decided yet (a release in a public GitHub repo, or PyPI). Until it is, the install command accepts the address or path of a wheel.

### `fjotur setup`: open the web page once installed (from 2026-12-13)

`fjotur setup`, which the install command runs last, sets the host to keep running (the same as `fjotur install`), waits for the local web page to respond (at most two minutes), then opens it in the browser. If the host is already running, it does not reinstall and just opens the web page. On a machine with no pool yet, the host only opens the web page, and the user creates or joins a pool on the web page (see "When there is no pool yet" in web-api.md), without opening a terminal again. Over ssh, or on Linux with no screen, it does not open a browser and only prints the address; `--no-browser` does the same.

### `fjotur setup --check`: check this machine

The checks that `fjotur setup` used to do have moved under `--check`. They are checked in order, each says the next step, one line per item:

1. Whether Tailscale is installed (on a Mac, the App Store version's command line is at `/Applications/Tailscale.app/Contents/MacOS/Tailscale`, not on PATH).
2. Whether it is logged in (`BackendState` in `tailscale status --json` is `Running`), and this machine's address on the tailnet.
3. Whether the whole-number engine compiles (`inventory --build`), and what this machine can lend (`propose`).
4. How much disk is left in the model folder.

### How other machines connect to the driver: made an interface

"How the pool reaches this machine's meeting point" is an interface, with one implementation per kind of network. For now there is only Tailscale: `fjotur pool create` itself opens
`tailscale serve --bg --tcp <port> tcp://127.0.0.1:<port>`, and the meeting point still listens only on 127.0.0.1. This way:

- Python does not have to listen on an outward-facing network card, and Windows does not pop up a firewall prompt;
- the one opened by hand on mini (2026-11-30) is the same approach, and later mini will have it opened by Fjotur too, no longer a special case;
- supporting the home network later (without installing Tailscale) means adding one implementation.

The address in the invite is this machine's tailnet address (`100.x`).

### What `fjotur pool create` and `fjotur join` still need

Right now `pool create` needs the `[front]` settings written by hand first, and the `accept_shared_secret` it writes is still true; `join` writes `weights = []` and
lends nothing, leaving the user to write `[[unit]]` themselves. Change them to:

- `pool create`: when there are no settings, write them itself (machine name, `[front]` with the model chosen from the list and its number of layers, the HTTP key file, and in `[pool]`
  `accept_shared_secret = false` and `meeting_point = "its own"`), open the Tailscale path, and `propose` this machine's units for the owner to confirm;
- `join`: `propose` units for the owner to confirm (`--yes` does not ask);
- both say they are done only at the end, once things really work: the driver waits until the front is READY and the first model is scheduled, a member waits until its unit appears in the pool (by asking the meeting point).
  If that does not happen, say which step it is stuck on (Tailscale, download at what %, compiling, the reason it was refused).

### Models

`pool create --model <name>`, default chosen by the memory this machine can lend: Qwen3.5-4B from 8.1 GiB, Qwen2.5-1.5B from 4.9 GiB, Qwen2.5-0.5B below that (a machine with 8 GB gets 0.5B). Whole-number model files are downloaded from
`fjotur` on Hugging Face ([models.md](models.md) "Where the whole-number model files come from"); until those repos are public, new machines cannot get whole-number model files, and the bar cannot be met.

## How to verify

- Automatic: each check in `fjotur setup` is tested with a fake command line and fake Tailscale answers; the settings written by `pool create` and `join` can be read back,
  and are the same as ones written by hand.
- Real machines: a Mac with no Xcode command line tools and no Python, and a new Windows machine (it can be Windows Sandbox or a new user account),
  following the users' page and timing it. We have no brand new machines at hand; this step needs the maintainer, or a borrowed machine.

## Not decided yet

- Where releases are published: a public GitHub repo, PyPI, or both. Before the repo goes public, its history must be scanned for personal data and credentials.
- Where the whole-number model files are kept (already asked).
