[中文](ai-setup.zh-TW.md)

# Setting up Fjotur for someone: steps for an AI assistant

This page is for an AI assistant (a coding agent, a chat assistant with a terminal) that is helping a person pool their
computers with Fjotur. It says what to run, what to ask the person, and how to tell that it worked. The person-facing
guide is [install-guide.md](install-guide.md), in English and in Traditional Chinese.

The install commands fetch the latest GitHub release.

## What you need from the person

- **One computer to start, or several.** Macs with Apple silicon, Windows PCs or Linux machines; on Windows and Linux an
  NVIDIA card makes it faster, but is not required. With one, make the pool there and skip the joining step; more
  machines can join later, for a bigger model or a longer context.
- **A terminal on each computer** that you can run commands in, or the person runs the commands you give them.
- **All of them on the same network** (the same Wi-Fi or cable). A pool is on the home network unless asked otherwise.
  On a Mac, macOS asks once whether Fjotur may find devices on the local network; the person allows it themselves.
  Reaching the pool from outside the home still needs Tailscale on every machine, signed in with the same account.
  Then the person signs in to Tailscale themselves; never type, ask for or store their password or a
  sign-in code; and the pool is made with `fjotur pool create --network tailnet`.
- **Which is the first computer** (the pool's driver), the one that makes the pool and takes requests. To use the pool from
  a coding tool or the person's own programs, the computer they work on, since for now they reach the pool only there; to
  only chat on the page, the one that stays on most. While it is off or asleep, the whole pool stops.

## 1. Install, on every computer

Mac or Linux (Terminal; on Linux, if `curl` is not found, `sudo apt install curl` comes first, and its owner types the
password):

```bash
curl -LsSf https://github.com/fjotur/fjotur/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/fjotur/fjotur/releases/latest/download/install.ps1 | iex"
```

No administrator rights are needed. The installer keeps Fjotur running and ends by opening its local page in the
browser (over ssh it prints the page's address instead). Open a new terminal afterwards, then check that `fjotur version` prints a version.

## 2. Ask before lending

`fjotur pool create` and `fjotur join` print what the machine would lend (which processor or graphics card, how much
memory) and ask `lend these? [Y/n]`.

- **Show that list to the person and get their yes before answering.** It is their machine and their memory.
- With no one to answer (stdin closed), the command takes the default, which is yes. So do not run these commands
  unattended before the person has agreed.
- After they agree you may pass `--yes`.
- `fjotur setup --check` prints what this machine could lend and lends nothing; use it to show the person first.

## 3. Create the pool, on the first computer

```bash
fjotur pool create
```

The first time it downloads a model (by default Qwen3.5 4B, about 5 GB, where the machine can lend 8.1 GiB or more; Qwen2.5 1.5B, about 2 GB, from 4.9 GiB; Qwen2.5 0.5B, about 0.6 GB, below that) and shows progress. It ends by printing the
endpoint's address and the key itself: do not repeat the key in the conversation.

On Windows the first `pool create` asks once for an administrator's approval, to let machines on the same network
reach this one (TCP 47311, the local network only). The person approves it themselves; tell them what it is for first.

## 4. Invite and join, one machine at a time

On the first computer (the name is the person's choice):

```bash
fjotur invite macbook
```

It prints an invite, a line starting with `fj1.`. It is good once and for an hour, and it lets a machine into the pool,
so treat it like a password: use it on the named machine and do not paste it anywhere else (no chat logs, issues or
shared notes).

On that machine, run this and paste the invite when it asks (`fjotur join <invite>` works too, but while it runs the
other programs on that machine can read its command line):

```bash
fjotur join
```

## 5. Check that it worked

A command that ends without an error is not proof. Check each of these:

1. On the joining machine, `fjotur status` names this machine and the pool it joins, and lists its units as running.
   `PAUSED` or `stepping aside` means it is not lending right now; say why to the person.
2. On the first computer, `fjotur pool` lists units with `(machine <name>)` for every machine that joined. A machine missing
   here has not joined, whatever its own terminal said.
3. Ask the pool something. `fjotur endpoint` prints the address, the models (one of them is `<model>`) and the file that holds the key. Read the key from that
   file into the request; do not print it in the conversation.

```bash
curl http://127.0.0.1:<port>/v1/chat/completions \
  -H "Authorization: Bearer <key>" -H "Content-Type: application/json" \
  -d '{"model": "<model>", "messages": [{"role": "user", "content": "Hello"}]}'
```

That is for a Mac or Linux terminal. In PowerShell on Windows:

```powershell
$body = @{ model = "<model>"; messages = @(@{ role = "user"; content = "Hello" }); temperature = 0.8; seed = 7 } | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "http://127.0.0.1:<port>/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Headers @{ Authorization = "Bearer <key>" } -Body $body
$answer.choices[0].message.content
```

A reply with text means the pool works. Tell the person the address and where the key file is; the local page
(`fjotur open`) shows which machine runs which part of the model.

## When something fails

| What it says | What to do |
| --- | --- |
| `this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer` | The NVIDIA driver is too old. Ask the person to update it (the NVIDIA App or NVIDIA's site), then run the installer again. Do not install a driver yourself. |
| `Windows Firewall does not let the other machines on this network reach port 47311` | The administrator's prompt on the first computer, on Windows, was declined or closed. Tell the person what it is for (the same network only, TCP 47311), run `fjotur pool create` again and let them approve it. |
| `Fjotur is not allowed on the local network` (on a Mac) | macOS was told no when it asked whether Fjotur may find devices on the local network. Ask the person to turn Fjotur on in System Settings > Privacy & Security > Local Network; joining carries on by itself once it is on. |
| Joining cannot reach the first machine | Check both are on the same network; a router's guest network often keeps machines apart. |
| `Tailscale is not logged in` | Ask the person to open Tailscale and sign in, with the same account as the other machines. |
| `Tailscale would not forward port …` | Ask the person to check in Tailscale's admin page that Serve is not turned off. Report the whole message. |
| The download takes long | The model downloads once; the local page (`fjotur open`) shows its progress. |
| `fjotur` is not found | Open a new terminal; the installer's changes reach new terminals only. |
| A unit `ended N times in the last 10 min` | Run `fjotur logs <unit>` and report the last lines to the person. |

## What not to do without asking

- Change Tailscale settings, its access rules or the person's network.
- A new pool is on the home network (the same Wi-Fi or cable); for machines on a tailnet instead, `--network tailnet`.
- Run `fjotur leave`, `fjotur pool remove` or `fjotur uninstall`.
- Turn off the stepping aside that keeps the person's machine theirs (a full screen, a laptop on battery).
