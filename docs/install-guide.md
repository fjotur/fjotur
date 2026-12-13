[中文](install-guide.zh-TW.md)

# Fjotur: turn your computers into one

About 15 minutes. You need: two or more computers (a Mac with Apple silicon, or Windows with an NVIDIA graphics card), connected to the same network (the same Wi-Fi or network cable).

No sign-up, and nothing else to install. If you also want to reach your pool at home from outside, see "Using Tailscale" at the end.

## 1. Install Fjotur on every machine

**Mac**: open "Terminal", paste this line and press Enter:

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

**Windows**: open "PowerShell", paste this line and press Enter. If you have an NVIDIA graphics card, its driver must be new enough: type `nvidia-smi` in PowerShell, and the "CUDA Version" at the top right must be 12.6 or newer.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

It installs Fjotur and what it needs by itself (no administrator rights needed). The command is called `fjotur`.
The last line says what this machine can lend (for example "cpu: the processor, 16 GiB of its memory").

On a Mac, a "Background Activity" notification saying Fjotur appears; this is what it uses to lend in the background. Later, when you create or join a pool on a Mac, the system asks once whether Fjotur may find devices on your local network: press "Allow".

Once installed, **open a new Terminal window** (or a new PowerShell), so that the commands below can find `fjotur`.

## 2. The first machine: create your pool

Pick one machine to be the "host" (preferably the one that is on most often), and type on it:

```bash
fjotur pool create
```

- It lists the memory this machine plans to lend; press Enter to agree.
- If this machine is Windows, the first time a window asking for administrator approval pops up; press "Yes". It only lets computers on the same network connect in.
- The first time, it downloads a model (Qwen2.5 1.5B by default, about 2 GB) and shows the progress.
- When it is done, it prints an address and a key: this is the way in to your model, and any app that supports the OpenAI format can connect to it.

## 3. The other machines: join

On the **first machine**, type (replace `macbook` with the name you want to give the second machine):

```bash
fjotur invite macbook
```

It prints an invite code starting with `fj1.`; copy it. In the **second machine**'s terminal, type `fjotur join`, paste the code when it asks, and press Enter.
It also lists what it plans to lend; press Enter to agree. It waits until this machine has really joined and started helping to compute before saying it is done.

## 4. Ask questions

On the first machine, type `fjotur endpoint` to see the address and key of the way in.

By default, an installed machine does **not** stop because you are typing or moving the mouse; it stops only when something is full screen (a game, a video) or a laptop is on battery, and goes on again when it is plugged in or leaves full screen.
If you want "stop while I'm using it", you can turn it on later in the settings on the local web page.

On an M4 Mac without the Xcode command line tools, the whole-number engine does not use the chip's matrix units, so reading very long earlier text, or computing several answers at once, is somewhat slower;
with the tools installed (type `xcode-select --install` in Terminal) it uses them.

## Common commands

| Command | What it does |
| --- | --- |
| `fjotur status` | What this machine is doing now |
| `fjotur pause` / `fjotur resume` | Stop lending for now / lend again |
| `fjotur leave` | This machine leaves the pool |
| `fjotur upgrade` | Update to the newest version, checking the signature first as the install does |

## Stuck

- **"Windows Firewall does not let the other machines on this network reach port 47311"**: the first machine is Windows, and the administrator window earlier was closed or "No" was pressed. Type `fjotur pool create` again, and press "Yes" this time.
- **When a Mac joins, Terminal says "Fjotur does not have local network permission"**: the "Allow" window was dismissed. Go to "System Settings > Privacy & Security > Local Network" and turn Fjotur on. No need to type the command again; once it is on, it carries on joining by itself.
- **Joining says "cannot reach …: that machine may be off"**: the first machine is off, or the two machines are not on the same network. Turn on the first machine and connect it to the same network; it keeps trying.
- **Joining cannot reach the first machine**: make sure both machines are connected to the same network. Some routers' "guest network" does not let computers connect to each other; switch to the normal network and try again.
- **"this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer"**: the graphics card's driver is too old. Update the driver with the NVIDIA App or from NVIDIA's website, then paste the install command again.
- **On a Mac, `fjotur leave` says it cannot reach the first machine**: perhaps when the system asked whether "Terminal" may find devices on the local network, it was not allowed. On the first machine, type `fjotur pool remove <this machine's name>`; that also removes it from the pool.
- **The download takes a long time**: the model has to be downloaded the first time; `fjotur status` shows the progress.
- Other problems: paste us what `fjotur status` prints.

## Using Tailscale

To reach your pool at home from outside as well, you need Tailscale for now; later this will be built in, with nothing extra to install.

How:
1. On every machine, download and install from <https://tailscale.com/download>, open it, and log in with **the same account** (a Google, Apple or Microsoft account all work).
2. When creating the pool on the first machine, type `fjotur pool create --network tailnet` instead; everything else is as above.

If you get stuck:
- **"Tailscale is not logged in"**: open Tailscale and log in, with the same account as the other machines.
- **"Tailscale would not forward port 47311"**: open Tailscale's admin page and make sure Serve is not turned off. Paste us the whole line it printed.
