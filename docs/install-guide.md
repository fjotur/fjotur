[中文](install-guide.zh-TW.md)

# Fjotur: turn your computers into one

One computer is enough to start (a Mac with Apple silicon, a Windows PC or a Linux machine; on Windows and Linux, an NVIDIA graphics card makes it faster). Installing takes about 15 minutes, and downloading the model comes on top. For a bigger model or a longer context (how much text it can take in at once, counted in tokens; 1,000 tokens is roughly 750 English words), add more on the same network (the same Wi-Fi or network cable).

No sign-up, and nothing else to install (on Linux, perhaps `curl`: see step 1). If you also want to reach your pool at home from outside, see "Using Tailscale" at the end.

## 1. Install Fjotur on every machine

**Mac**: open "Terminal", paste this line and press Enter:

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

**Linux**: open a terminal, paste the same line and press Enter. If it says `curl` is not found, as on a freshly installed Ubuntu desktop, run `sudo apt install curl` first (that alone needs an administrator's password), then the line again.

**Windows**: open "PowerShell", paste this line and press Enter. If you have an NVIDIA graphics card, its driver must be new enough: type `nvidia-smi` in PowerShell, and the "CUDA Version" at the top right must be 12.6 or newer.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

It installs Fjotur and what it needs by itself (no administrator rights needed), keeps Fjotur running in the background, and finally opens this machine's **local web page** in your browser.
To open the page again later, type `fjotur open` in a **new** terminal window (the one used to install may not find `fjotur`). When you install over ssh, no browser is opened; the page's address is printed instead. The address alone does not open the page in a browser that was never opened this way: use `fjotur open`, the Fjotur icon, or the address `fjotur open --no-browser` prints.

Your Mac may show a "Background Activity" notification for Fjotur. That's normal: it lets Fjotur run in the background. Later, when you join a pool on a Mac, the system asks once whether Fjotur may find devices on your local network: press "Allow".

## 2. The first computer: create your pool

Pick **the first computer** (the pool's driver): it takes the questions. If you want to use the pool from a coding tool or your own programs, pick the computer you work on: for now, only programs on the first computer can reach it. If you only want to chat on the page, pick the one that stays on most. When it is turned off or goes to sleep, the whole pool stops until it is back. Create the pool on its web page:

- Pick a model. Each one says how much it downloads and whether it fits on this machine; one that does not says "Needs more machines", and you can still pick it: it will fit once the others join and lend enough (each one's own page, "This device", is where it lends more).
- "Keep for myself" is the memory this machine keeps for your own use, and the page says how much it can lend with it. If unsure, leave the default.
- Press "Create". If this machine is Windows, the first time a window asking for administrator approval pops up; press "Yes". It only lets computers on the same network connect in.
- The first time, it downloads the model (by default Qwen3.5 4B, about 5 GB, where this machine can lend 8.1 GiB or more; Qwen2.5 1.5B, about 2 GB, from 4.9 GiB; Qwen2.5 0.5B, about 0.6 GB, below that) and the page shows the progress; then the first start measures speed, and when it is done Chat opens. Where the page writes GB for what it can lend, it means these GiB.

## 3. The other computers: join

On the **first computer**'s web page, press "Add device", give the second computer a name and press "Create invite code". It gives you an invite, a line starting with `fj1.`;
copy it. On the **second computer**, open a **new** Terminal window (or a new PowerShell; the one used to install cannot find `fjotur`), type `fjotur join`, press Enter, and paste the invite when it asks.
When it says it has joined, you're done; the first computer's page shows it too. The invite works once, until the time shown on the page.

You can also do it all in a terminal: type `fjotur invite macbook` on the first computer (replace `macbook` with the second computer's name), and `fjotur join` on the second, pasting the code when it asks.

## 4. Ask questions

On the first computer's web page, open "Chat", type a question and press Enter. If an answer comes back, everything works.

The "API access" page on the first computer shows the "Endpoint" and the "API key", each with "Copy": any app on the first computer that supports the OpenAI format can connect to them, and the page's "Setup" says what to fill in.
`fjotur endpoint` in a terminal prints the address, and which file holds the key.

To ask from PowerShell on Windows (put in the port, the key and the model shown above):

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

**From a coding tool:** Claude Code, OpenCode and Codex CLI can use the pool as their model.

1. On the Models page, check the model. For coding we suggest Qwen4-35B-A3B, which got 6 of 7 changes to a project right with version 1.10.1 (each tried once, with a 64K context and the pool remembering the conversation); Qwen2.5 1.5B connects but could not write code. Break large work into small steps, and run what it wrote yourself before you use it. 8K, where a new pool starts, is enough to check that the tool connects, not for work on a project: choose 64K there if it fits. A pool made before 1.11.0 may be shorter than 8K, and Claude Code can't work with less.
2. On the first computer, run `fjotur connect claude-code --write --check`, with `opencode` or `codex` in place of `claude-code` for those.
3. Start the tool on that computer as usual. Other computers can't reach the endpoint yet.

If every turn is slow, look at the context length on the Models page: "Rereads chats" beside it means that the pool remembers no conversation and reads all of it again each time, which is often so as installed. To change that you edit a settings file on the first computer: [how](host.md#remembering-conversations).

By default, an installed machine does **not** stop because you are typing or moving the mouse; it stops only when something is full screen or a laptop is on battery, and goes on again when you leave full screen.
If you want "stop while I'm using it", you can turn it on later in the settings on the local web page.

## Common commands

| Command | What it does |
| --- | --- |
| `fjotur open` | Opens the local page |
| `fjotur status` | What this machine is doing now |
| `fjotur endpoint` | The endpoint's address, the models it serves and where its key is (on the first computer) |
| `fjotur connect <tool> --write` | Sets Claude Code (`claude-code`), OpenCode (`opencode`) or Codex CLI (`codex`) to use the pool: [docs/coding-tools.md](coding-tools.md) |
| `fjotur pause` / `fjotur resume` | Stop lending this machine / lend it again |
| `fjotur leave` | This machine leaves the pool; Fjotur and the models stay on it |
| `fjotur logs` | This machine's recent log |
| `fjotur upgrade` | Installs the newest release, checked against its owner's signature as the installer does. With 1.10.1 or earlier, run the install command again instead: see [Updating](../README.md#updating) |
| `fjotur run --memory <GiB> [--each 'data/*'] -- <command>` | Hands this folder and a command to the pool as command jobs, one for each file `--each` matches; `--memory` is the most one of them needs, and it shows the plan first. Command jobs have to be [turned on](job-contract.md#turning-command-jobs-on) first |
| `fjotur lend commands` | Lets this machine run command jobs, after saying what that means: they run as you, with no sandbox. `--off` turns it off. macOS and Linux |
| `fjotur wait` / `fjotur get` / `fjotur cancel` `<batch>` | Follows a batch of command jobs / fetches what is done into `./fjotur-out/` / stops it |
| `fjotur jobs status` | The command jobs running and queued on this machine |

## Stuck

- **The page says Windows Firewall needs an administrator's approval to let Fjotur through**: the first computer is Windows, and the administrator window earlier was closed or "No" was pressed. Press "Retry" on the page, and press "Yes" this time.
- **When a Mac joins, Terminal says "Fjotur is not allowed on the local network"**: the "Allow" window was dismissed. Go to "System Settings > Privacy & Security > Local Network" and turn Fjotur on. No need to type the command again; once it is on, it carries on joining by itself.
- **Joining says "Cannot reach …: it may be off, or on another network"**: the first computer is off, or the two machines are not on the same network. Turn on the first computer and connect it to the same network; it keeps trying.
- **Joining cannot reach the first computer**: make sure both machines are connected to the same network. Some routers' "guest network" does not let computers connect to each other; switch to the normal network and try again.
- **"this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer"**: the graphics card's driver is too old. Update the driver with the NVIDIA App or from NVIDIA's website, then paste the install command again.
- **On a Mac, `fjotur leave` says it cannot reach the first computer**: perhaps when the system asked whether "Terminal" may find devices on the local network, it was not allowed. On the first computer, type `fjotur pool remove <this machine's name>`; that also removes it from the pool.
- **Answers are slower than you expected**: look at the Overview, which shows the layers each device holds. The layers that don't fit on the graphics card run on the processor, which is slower. AMD and Intel graphics cards aren't used yet. A long new question also takes a while to read before the first word: on one PC, whose 12 GB NVIDIA card and processor shared Qwen4-35B-A3B, about 6,200 tokens took 56 seconds.
- **An M4 Mac reads long texts slowly**: `xcode-select --install` in Terminal makes it somewhat faster. Everything works without it.
- **The download takes a long time**: the model has to be downloaded the first time; the page shows the progress.
- **The page stays at "First start: measuring speed", saying this machine has stepped aside for now**: it is keeping itself for you (something is full screen, it is on battery, or it has less memory free than "Keep for myself"). It carries on measuring once that goes away; if it is memory, lower "Keep for myself" on that same page.
- **The page goes blank while the pool is being created** (before 1.11.3): the computer is short of memory. See [what to do](when-it-fails.md#the-page-goes-blank-while-the-pool-is-being-created).
- **The page does not open**, or says to open it from the icon: Fjotur may still be starting; wait a minute and type `fjotur open`. If the browser says it cannot read a file, type `fjotur open --no-browser` and paste the address it prints; the address lets whoever has it use the page, so show it to nobody. If it still does not, `fjotur status` says how it stands.
- **Something else**: look for your message in [When something fails](when-it-fails.md). If it isn't there, fill in the [problem form](https://github.com/fjotur/fjotur/issues/new?template=problem.yml) with what `fjotur status` prints. The form is public, so take out names and addresses you don't want seen.

## Using Tailscale

To reach your pool at home from outside as well, you need Tailscale for now; later this will be built in, with nothing extra to install.

How:
1. On every machine, download and install from <https://tailscale.com/download>, open it, and log in with **the same account** (a Google, Apple or Microsoft account all work).
2. Create the pool on the first computer in a terminal instead: type `fjotur pool create --network tailnet` (the page cannot choose Tailscale yet). The others join as above, and the page's "Add device" reminds you that the new machine needs Tailscale, logged in with the same account.

If you get stuck:
- **"Tailscale is not logged in"**: open Tailscale and log in, with the same account as the other machines.
- **"Tailscale would not forward port 47311"**: open Tailscale's admin page and make sure Serve is not turned off. Paste us the whole line it printed.

## Taking Fjotur off a machine

There are three ways, by how far you want to go:

| Command | What it does | To come back |
| --- | --- | --- |
| `fjotur leave` | This machine leaves the pool, and Fjotur stops. The program and the downloaded models stay | Run `fjotur join` on it with a new invite |
| `fjotur uninstall` | Fjotur only stops. The machine still belongs to the pool | Run `fjotur install`; no new invite is needed |
| `fjotur uninstall --purge` | Everything is removed, after a list of it and a question | Install again, then join |

To remove everything, run `fjotur leave` first and `fjotur uninstall --purge` after it, since `--purge` does not tell the
first computer. If you forgot, run `fjotur pool remove <that machine's name>` on the first computer.

The first computer can't use `fjotur leave`. `fjotur uninstall --purge` there ends the whole pool.

`--purge` removes these from the machine: its settings (on the machine that made the pool, the pool's keys too), the downloaded models, the
installed program, the `fjotur` command and, on a Mac, Fjotur.app. It lists each with its size and asks first. The
Python and the download cache that `uv` keeps are left, as other programs may use them: `uv cache clean` empties the
cache. Some things stay as well:

- The folder with the `fjotur` command (`~/.local/bin`) stays on your `PATH`. Other programs installed with `uv` use it too,
  and it does no harm.
- On Linux, your services go on running when you are not logged in. If nothing else needs that, turn it off with
  `loginctl disable-linger`.
- The settings of the coding tools you connected still point at the pool. For Claude Code and OpenCode, copy the file
  `fjotur connect` kept back over the present one:
  `cp ~/.claude/settings.json.before-fjotur-<time> ~/.claude/settings.json`, and the same with `~/.config/opencode/opencode.json`. If you connected more than once, take
  the earliest copy; if you had no settings file before the first time, delete the present one instead. What you changed
  in that file since is lost, so look at both first. For Codex, delete `fjotur.config.toml` and `fjotur-instructions.md`
  in `~/.codex`; its own settings were never changed.
- The cache of Zig, the tool Fjotur builds its engine with, stays too: `~/.cache/zig` on macOS and Linux,
  `%LOCALAPPDATA%\zig` on Windows. If you use Zig yourself, your own files may be in the same folder, so don't delete
  all of it without looking.

After a machine has left, the first computer's Overview shows it as offline; it can no longer connect. It is gone from
the list once Fjotur starts again on the first computer (after that computer restarts, say). Ask something in Chat: if an
answer comes back, all is well. If the machines left have no room for the model, the Models screen says how much is short:
lend more, or change to a smaller model.

## Systems and drivers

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
