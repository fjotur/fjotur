[中文](install-guide.zh-TW.md)

# Fjotur: turn your computers into one

About 15 minutes. You need: one computer to start (a Mac with Apple silicon, a Windows PC or a Linux machine; on Windows and Linux, an NVIDIA graphics card makes it faster). For a bigger model or a longer context, add more on the same network (the same Wi-Fi or network cable).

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
To open the page again later, type `fjotur open` in a **new** terminal window (the one used to install may not find `fjotur`). When you install over ssh, no browser is opened; the page's address is printed instead.

On a Mac, a "Background Activity" notification saying Fjotur appears; this is what it uses to lend in the background. Later, when you join a pool on a Mac, the system asks once whether Fjotur may find devices on your local network: press "Allow".

## 2. The first machine: create your pool

Pick one machine to be the "host" (preferably the one that is on most often), and create the pool on its web page:

- Pick a model. Each one says how much it downloads and whether it fits on this machine; one that does not says "Needs more machines", and you can still pick it: it will fit once the others join.
- "Keep for myself" is the memory this machine keeps for your own use, and the page says how much it can lend with it. If unsure, leave the default.
- Press "Create". If this machine is Windows, the first time a window asking for administrator approval pops up; press "Yes". It only lets computers on the same network connect in.
- The first time, it downloads the model (by default Qwen3.5 4B, about 5 GB, where this machine lends 7 GiB or more, otherwise Qwen2.5 1.5B, about 2 GB) and the page shows the progress; then the first start measures speed, and when it is done the page goes to the overview.

## 3. The other machines: join

On the **first machine**'s web page, press "Add device", give the second machine a name and press "Create invite code". It gives you an invite, a line starting with `fj1.`;
copy it. On the **second machine**, open a **new** Terminal window (or a new PowerShell; the one used to install cannot find `fjotur`), type `fjotur join`, press Enter, and paste the invite when it asks.
It waits until this machine has really joined and started helping to compute before saying it is done, and the first machine's page says it has joined. An invite works once, and only until the time the page shows.

You can also do it all in a terminal: type `fjotur invite macbook` on the first machine (replace `macbook` with the second machine's name), and `fjotur join` on the second, pasting the code when it asks.

## 4. Ask questions

On the first machine's web page, open "Chat", type a question and press Enter. If an answer comes back, everything works.

The "API access" page on the first machine shows the "Endpoint" and the "API key", each with "Copy": any app on the first machine that supports the OpenAI format can connect to them, and the page's "Setup" says what to fill in.
`fjotur endpoint` in a terminal prints the address, and which file holds the key.

**From a coding tool:** Claude Code, OpenCode and Codex CLI can use the pool as their model. Choose 8K or longer on the Models page first: the default model starts at 2,048, and Claude Code cannot work with less than 8K. Then, on the first machine, type `fjotur connect claude-code --write --check`, with `opencode` or `codex` in place of `claude-code` for those, and start the tool on that machine too. As installed, the pool often remembers no conversation, so every turn waits while all of it is read again: [coding-tools.md](coding-tools.md) says how to see that and what to do.

By default, an installed machine does **not** stop because you are typing or moving the mouse; it stops only when something is full screen (a game, a video) or a laptop is on battery, and goes on again when it is plugged in or leaves full screen.
If you want "stop while I'm using it", you can turn it on later in the settings on the local web page.

On an M4 Mac without the Xcode command line tools, the whole-number engine does not use the chip's matrix units, so reading very long earlier text, or computing several answers at once, is somewhat slower;
with the tools installed (type `xcode-select --install` in Terminal) it uses them.

## Common commands

| Command | What it does |
| --- | --- |
| `fjotur open` | Open this machine's local web page |
| `fjotur status` | What this machine is doing now |
| `fjotur pause` / `fjotur resume` | Stop lending for now / lend again |
| `fjotur leave` | This machine leaves the pool |
| `fjotur upgrade` | Update to the newest version, checking the signature first as the install does. On Windows this can fail for now: paste the install command again instead, then restart the computer and log in |

## Stuck

- **The page says Windows Firewall needs an administrator's approval to let Fjotur through**: the first machine is Windows, and the administrator window earlier was closed or "No" was pressed. Press "Retry" on the page, and press "Yes" this time.
- **When a Mac joins, Terminal says "Fjotur is not allowed on the local network"**: the "Allow" window was dismissed. Go to "System Settings > Privacy & Security > Local Network" and turn Fjotur on. No need to type the command again; once it is on, it carries on joining by itself.
- **Joining says "Cannot reach …: it may be off, or on another network"**: the first machine is off, or the two machines are not on the same network. Turn on the first machine and connect it to the same network; it keeps trying.
- **Joining cannot reach the first machine**: make sure both machines are connected to the same network. Some routers' "guest network" does not let computers connect to each other; switch to the normal network and try again.
- **"this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer"**: the graphics card's driver is too old. Update the driver with the NVIDIA App or from NVIDIA's website, then paste the install command again.
- **On a Mac, `fjotur leave` says it cannot reach the first machine**: perhaps when the system asked whether "Terminal" may find devices on the local network, it was not allowed. On the first machine, type `fjotur pool remove <this machine's name>`; that also removes it from the pool.
- **Answers are slower than you expected**: look at the Overview, which shows the layers each device holds. The layers that don't fit on the graphics card run on the processor, which is slower. AMD and Intel graphics cards aren't used yet. A long new question also takes a while to read before the first word: on one PC, whose 12 GB NVIDIA card and processor shared Qwen4-35B-A3B, about 8,000 tokens took 44 seconds.
- **The download takes a long time**: the model has to be downloaded the first time; the page shows the progress.
- **The page stays at "First start: measuring speed", saying this machine has stepped aside for now**: it is keeping itself for you (something is full screen, it is on battery, or it has less memory free than "Keep for myself"). It carries on measuring once that goes away; if it is memory, lower "Keep for myself" on that same page.
- **The page does not open**: Fjotur may still be starting; wait a minute and type `fjotur open`. If it still does not, `fjotur status` says how it stands.
- Other problems: paste us what `fjotur status` prints.

## Using Tailscale

To reach your pool at home from outside as well, you need Tailscale for now; later this will be built in, with nothing extra to install.

How:
1. On every machine, download and install from <https://tailscale.com/download>, open it, and log in with **the same account** (a Google, Apple or Microsoft account all work).
2. Create the pool on the first machine in a terminal instead: type `fjotur pool create --network tailnet` (the page cannot choose Tailscale yet). The others join as above, and the page's "Add device" reminds you that the new machine needs Tailscale, logged in with the same account.

If you get stuck:
- **"Tailscale is not logged in"**: open Tailscale and log in, with the same account as the other machines.
- **"Tailscale would not forward port 47311"**: open Tailscale's admin page and make sure Serve is not turned off. Paste us the whole line it printed.
