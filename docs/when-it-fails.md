[中文](when-it-fails.zh-TW.md)

# When something fails

Look for the words on your screen in the headings below; `…` stands for the part that differs from machine to machine.
Each entry says what the message means, what to do, in order, and what to attach if you report it. The messages are
those of version 1.11.3; `fjotur version` says which one you have. If `fjotur` is not found, open a new terminal window
first: the one used to install may not know the command yet.

Two commands help with nearly everything here, and are the same on macOS, Linux and Windows:

```bash
fjotur status
```

says how this machine stands, and why something is waiting or has stopped.

```bash
fjotur logs
```

prints the last 40 lines of the log.

## Installing

### "not installed: this card's driver runs CUDA …; Fjotur needs a driver that runs 12.6 or newer"

**What it means:** the NVIDIA card's driver is too old, so Fjotur was not installed. A version already here goes on running.

**What to do:**

1. Update the driver.
   - Windows: use the NVIDIA App, or download the driver from NVIDIA's website.
   - Linux: use your distribution's own driver tool. On Ubuntu that is "Additional Drivers".
2. Restart the computer.
3. Run `nvidia-smi`. The "CUDA Version" at the top right must be 12.6 or newer.
4. Paste the [install command](../README.md#install) again.

**If it still fails, attach:** the whole line starting with `not installed`, and what `nvidia-smi` prints.

### "not installed: uv could not install it (it says why above)"

**What it means:** the download or the installing of one of the packages Fjotur needs stopped part way. `uv`, the
program that installs them, says why in the lines above this one.

**What to do:**

1. Read the lines above. The usual reasons are a connection that broke off and a full disk.
2. Free some space on the disk, or wait until the connection is back.
3. Paste the [install command](../README.md#install) again. Settings and models already on this machine stay.

**If it still fails, attach:** everything the installer printed, from the install command to the end.

### "Fjotur is kept running, but its page does not answer yet"

**What it means:** Fjotur is installed, and its local page had not opened after two minutes. If the message says instead
that the port "is another program's on this machine", another program has taken the place where the page opens.

**What to do:** On Windows 11, first see whether [Smart App Control](#installing) is on: Fjotur does not work with it yet, and the steps below do not help then.

1. If it names a port, stop the program that uses it; the page then opens within seconds.
2. Otherwise wait a minute, then run `fjotur open`.
3. If the page still does not open, run `fjotur status`. If it says `the host is not running`, run `fjotur install`.

**If it still fails, attach:** what `fjotur status` and `fjotur logs` print.

### Fjotur is installed, but its page never opens or no model starts (Windows 11 with Smart App Control on)

**What it means:** Smart App Control is a protection in Windows 11. It blocks programs it does not recognize and that are not signed. Some of the programs Fjotur uses are not signed, so they can be blocked, and Fjotur does not run. From 1.12.0 the installer stops at the start and says so. Earlier ones go through to the end, and only say that the page does not answer yet.

If the protection came on after Fjotur was installed, the page may still open, while no model starts and the `fjotur` command may not run either.

**How to tell:** search for "Smart App Control" in the Start menu and open it. If it is on, this is the likely cause.

**What to do:** Fjotur does not work on this computer for now. Please use another computer. Please don't turn this protection off for Fjotur: Windows cannot make an exception for one program, so everything else would lose the protection too. Installing Fjotur again does not solve it.

To take Fjotur off this computer, `fjotur uninstall --purge` may be blocked as well. Use the steps under [Removing](#removing) instead, in "Fjotur was removed, but it is still running or some of its files are still there". They work here too; read "Before you start" there first, and leave out the last step, installing again.

(Seen with 1.11.3 on a virtual Windows 11 machine in Chinese, without a graphics card; removing it with those steps worked there. Updating it to 1.12 there failed both times we tried, and 1.11.3 stayed. We have not tried a computer with an NVIDIA card; it is very likely the same there.)

### "not installed: another program called fjotur is already here …" (Windows)

**What it means:** where the message names `.local\bin\fjotur.exe` in your user folder (it may be written `.EXE`) and you removed Fjotur before, that file was left behind by the removal. It happens when the uninstall was run by its full path, in a window that does not find `fjotur`. The installer takes the file for another program and leaves it alone. The last line it prints is another one, `not installed: python.exe -I did not work (why is said above)`: the reason is the line above it.

**What to do:** delete it in PowerShell, then paste the install command again:

```powershell
Remove-Item -LiteralPath "$env:USERPROFILE\.local\bin\fjotur.exe"
```

Where the message names another place, or you never had Fjotur here, it is another program: do not delete it.

## Creating the pool

### "Windows Firewall needs an administrator to allow Fjotur"

In a terminal: "not yet: Windows Firewall does not let the other machines on this network reach port …".

**What it means:** Windows asked for an administrator's approval, and the window was closed or "No" was pressed. The
other machines cannot reach this one without it. It only lets in computers on the same network.

**What to do:**

1. On the page, press "Retry". In a terminal, run `fjotur pool create` again.
2. Press "Yes" when Windows asks.

**If it still fails, attach:** the whole message, and whether the administrator window appeared.

### "Not enough disk space" or "The download failed"

On the Models page: "… more disk needed" or "Download failed". In a terminal: "… cannot be had here: …".

**What it means:** the model could not be downloaded to this machine. The words after the message say how much room it
needs and how much there is, or why the download stopped.

**What to do:**

1. If the disk is short, free that much space, for example by
   [deleting a model you no longer use](install-guide.md#deleting-a-models-files). If the connection broke off, check that this machine is on the internet.
2. Wait: Fjotur tries again by itself, every few minutes at first and later up to half an hour apart, and goes on from
   what it already has. To have it try at once, run `fjotur install`, which starts it again.
3. If you would rather not free the space, choose a smaller model.
4. If the message says a file's `sha256` is not the pinned one, the file that came is not the one Fjotur expects. It is
   not used, and waiting does not help: report it.

**If it still fails, attach:** the whole message, and what `fjotur logs FAILED -n 100` prints.

### The model does not download on a newly installed Windows

```
… cannot be had here: … from https://huggingface.co/…: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1035)> …
```

This happens with version 1.11.3 and earlier. `fjotur status` says the words above, and the page says "The download failed"
with the same words.

**What it means:** Windows has not yet stored the root certificate that confirms this website is the real one.

**What to do:**

1. Open Windows PowerShell on that computer and run this. It only asks for the website's page, and Windows then stores the
   certificate.

   ```powershell
   Invoke-WebRequest -UseBasicParsing https://huggingface.co
   ```

2. Run `fjotur install`, which starts Fjotur again, and the download with it.

**If it still fails, attach:** the whole message, and what `fjotur logs FAILED -n 100` prints.

Do not turn off certificate checks, and do not install a certificate someone sends you.

### "This machine has stepped aside for now"

In a terminal: "stepping aside: …", or "not started: this machine is short of memory".

**What it means:** nothing is broken. This machine is keeping itself for you: something fills the screen, it runs on
its battery, you paused it or are using it, or less memory is free than you keep for yourself. The words in the message say which.

**What to do:**

1. Leave the full screen, plug the machine in, or run `fjotur resume` if you paused it. Fjotur then goes on by itself.
2. If it is memory, close some programs.
3. If it is still short, lower "Keep for myself" under Memory on this machine's page, or choose a smaller model. On the first
   machine of the pool `fjotur pool create --keep-free-gib 2` does the same from 1.12 on, with the GiB to keep as its number.

**If it still fails, attach:** what `fjotur status` prints, and how much memory the machine has.

### The page goes blank while the pool is being created

Or it stays at "First start: measuring speed". Versions before 1.11.3 do this. [Upgrade](#upgrading) to 1.11.3 or later: the
page then says what is short. A pool that was made with too little memory stays as it is, though; if it does not start
after the update either, do the steps below.

**What it means:** less memory is free than you keep for yourself, so Fjotur stopped the model, and the page fails to show
it. We saw it on computers with 6 and 8 GB; it can happen on others too. The pool is there, but it does not start.

**What to do:**

1. Close the programs that take the memory. Then open the file `host.toml` in a text editor. It is in `~/.config/fjotur` on
   Linux, `~/Library/Application Support/fjotur` on macOS, and `%APPDATA%\fjotur` on Windows.
2. Look at `memory_gib` under `[[unit]]`. What was free beside what you keep when you pressed Create is written there, and
   closing programs later does not change it. For the smallest model, make it 1.2 if it is less; for another, the size of
   its download, a sixth more, and half a GB (tried only with the smallest).
3. On a computer with about 6 GB, also add these two lines at the end of the file. If it already has a line `[yield]`,
   change `keep_free_gib` below it instead.

   ```toml
   [yield]
   keep_free_gib = 2.5
   ```

4. Open a new terminal window and run `fjotur install`, which starts Fjotur again. The page comes back, and the model
   answers about half a minute later.

If the page goes blank again, add the lines of step 3, or use a smaller number in them; your other programs then have less.
(tried on Ubuntu 24.04 with the smallest model: with 6 GB all four steps, with 8 GB without step 3. In a virtual Mac with 8 GB,
for a pool made in a terminal, keeping 2 and lending 1.7 worked, and keeping less alone did not; both were set there without
editing the file. Not tried on Windows)

**To avoid it:** before pressing Create, type a smaller number in "Keep for myself" on the same page. For the
smallest model, 1 was enough with 6 GB, and 1.5 on a Mac with 8 GB. Make the pool on the page, then: `fjotur pool create` does
not ask this, and on such a Mac makes a pool that does not start. (6 GB: Ubuntu 24.04; the Mac: macOS 27 in a virtual machine
with Safari open)

**If it still fails, attach:** what `fjotur status` prints, and how much memory the machine has.

### "… needs … GB more lent to fit.", when you press Create

**What it means:** less memory is free now than the model takes beside what you keep for yourself, so no pool was made.
Nothing has to be undone. (from 1.11.3 on)

**What to do:**

1. Close the programs that take the memory. On a Mac with 8 GB that has just started, 0.1 to 0.4 GB may be short: quit
   the browser altogether, then open Fjotur's page again from its icon in the menu bar and type "Keep for myself" again,
   which is back at its default. Closing only the browser's other tabs, or small programs such as Maps and Music, was not
   enough.
2. Look at the number in "Keep for myself". For the smallest model, 1.5 is enough on a Mac with 8 GB, and 1 on a
   computer with 6 GB.
3. Press Create again. The line stays until you do, also when there is room by then.

Lowering "Keep for myself" by the amount the page says may not be enough, since what is free goes up and down; your
other programs then have less, too. (the Mac: in a virtual machine with Safari. Quitting Safari was tried twice: with
1.5 typed again the pool was made, and where it was not typed again, it was not. Lowering by the amount said was tried
once, and did not work. Refused and made on Ubuntu with 6 and 8 GB too, in virtual machines. Not tried on Windows with
memory only just enough)

**If it still fails, attach:** what the page says, and how much memory the machine has.

### "Qwen/Qwen4-35B-A3B needs … GB more lent to fit.", though three computers with 8 GB graphics cards lend enough

**What it means:** where three computers each have an 8 GB NVIDIA card, Fjotur can miss a way to divide Qwen4-35B-A3B that would fit, and say that more memory is needed. This is a fault in Fjotur, found by calculation. It was not found with two computers. With three 12 GB cards it was found only for the 4-bit version, when other programs already use much of each card; what to do is the same.

**What to do:** on each of the three, open its own page, go to "This device" and lend 8 GiB of main memory or more. All three need it; raising only one may not be enough. For the 4-bit version at a length of 32K, lend 9 GiB or more.

If one of them can't spare that much, choose a smaller model on the Models screen.

## Joining

### "Cannot reach …: it may be off, or on another network; still trying"

**What it means:** this machine cannot find the first computer, the one that made the pool (the pool's driver, as the messages call it). The invite is not used up, and
Fjotur keeps trying.

**What to do:**

1. On the first computer (the one that made the pool), check that it is on and awake, and that `fjotur status` there does not say `the host is not running`.
2. Connect both machines to the same network. A router's guest network often keeps computers from reaching each other:
   use the normal one.
3. If the first computer is a Windows PC, check that you allowed the firewall when the pool was created (above).
4. If the machines are in different places, the pool needs [Tailscale](install-guide.md#using-tailscale).

You need not run `fjotur join` again if the first computer can be reached before the invite ends, an hour after it was made.
After that, make a new invite on the first computer, and run `fjotur join` with it.

**If it still fails, attach:** what `fjotur status` prints on both machines, and how each one is connected (cable, Wi-Fi
or Tailscale).

### "Fjotur is not allowed on the local network" (Mac)

**What it means:** macOS asked whether Fjotur may find devices on your local network, and it was not allowed.

**What to do:**

1. Open System Settings > Privacy & Security > Local Network.
2. Turn Fjotur on. It then goes on joining by itself.

**If it still fails, attach:** the macOS version, and what `fjotur status` prints.

### "not joined: the pool did not take the invite: it is used up, has ended, or is not this pool's"

**What it means:** an invite works once, and only for a limited time. If the message says instead that the invite "is
not whole", a part of it was not copied.

**What to do:**

1. If it is not whole, copy all of it, from `fj1.` to the end, and run `fjotur join` again.
2. Otherwise make a new one on the first computer: "Add device" on its page, or `fjotur invite <machine>` in a terminal.
3. On the machine that is joining, run `fjotur join` and paste the new invite when it asks.

**If it still fails, attach:** the message, and what `fjotur status` prints on the first computer. Leave the invite out.

## Coding tools

### "the pool's API is not on this machine: …"

On the API access page: "This device can't use the API yet." A coding tool may only say that it cannot connect. Up to
version 1.11 the message is "this machine runs no LLM entry; the pool's is on its driver …".

**What it means:** each of your own computers in the pool has the API at its own address, and this one has not got it
just now. The end of the message says why.

**What to do:**

1. "the API is off for this machine": it joined before version 1.12. On the first computer, the one that made the pool,
   turn it on under "API access", or run `fjotur pool api <machine> on`.
2. "update it first", or "this machine runs no LLM entry": update Fjotur on the first computer, then on this one.
3. "another program on this machine listens at the API's port": close the program that uses port 47312.
4. "has not been reached yet": see that the first computer is on, and wait half a minute.
5. "this machine only lends": it was invited as someone else's computer, and those can't use the API.
6. Then run `fjotur connect claude-code --write --check` on the computer you write code on. For OpenCode or Codex CLI, put
   `opencode` or `codex` in place of `claude-code`.

**If it still fails, attach:** the lines starting with `check:`, and what `fjotur status` prints on both computers.

### "window: failed, … positions; Claude Code needs at least 8192"

`fjotur connect claude-code` also says "The window is too small for Claude Code", and Claude Code itself "Prompt is too
long".

**What it means:** the model is served for too short a text. A pool made with version 1.10.1 or earlier may still have a
length of 2,048.

**What to do:**

1. On the first computer's Models page, set the model's context length to 8K or more. 8K is enough to
   connect; for work on a project, choose 64K if it fits. If it does not fit, lend more memory or
   choose a smaller model. Qwen2.5 14B and 32B hold 2,048 at most, so they cannot be used from a coding tool.
2. On the first computer, set the tool up again, as it does not follow the new length by itself. For OpenCode or Codex CLI, put
   `opencode` or `codex` in place of `claude-code`:

   ```bash
   fjotur connect claude-code --write --check
   ```

3. If "Prompt is too long" comes only after a long conversation, the length is used up: start a new one with `/clear`.

**If it still fails, attach:** the lines starting with `check:`, the tool and its version, and the model's name.

### "This pool remembers no conversation between turns"

On the Models page: "Rereads chats".

**What it means:** the tool works, and every turn is slow. A coding tool sends the whole conversation with every turn,
and the pool has no memory left to remember it, so it reads all of it again.

**What to do:**

1. Look at the end of the message: where a shorter context would leave room, it names the length. Set that length on
   the Models page, but not below 8K for Claude Code.
2. Lend more memory, or choose a smaller model.
3. Or have the pool keep room for one conversation: [how](host.md#remembering-conversations).

**If it still fails, attach:** the message, what `fjotur pool` prints, and how long the first and second turns took.

## Upgrading

### "not upgraded: …"

When you pasted the install command, most of these messages start with "not installed: …" instead. If the download page
cannot be reached or the download breaks off, you see the error of `curl` (macOS, Linux) or PowerShell (Windows).

**What it means:** the new version did not take the place of the old one. Your settings and models stay. What to do
depends on the words that follow:

| The message says | What to do |
| --- | --- |
| "the download page cannot be reached", or "broke off" | Check that this machine is on the internet, then upgrade again later |
| "the Fjotur that ran here did not end, so the new version was not started" | Restart the computer, log in, and run the same command again. Until then the old version goes on running |
| "the new version's host did not come up", and "is put back" | The version before is running again. Run `fjotur status` to check, and report it. The message also offers the install command, which most likely ends the same way |
| "uv could not install it (it says why above)" | Do what [that entry](#not-installed-uv-could-not-install-it-it-says-why-above) says, then upgrade again |
| "could not be started again either" | Restart the computer, log in, and run `fjotur install` |
| "What was offered is not what Fjotur's owner signed", or "is not the file release … signed" | Do not install Fjotur again for now, and [report it privately](../SECURITY.md) |

How to upgrade, on every machine of the pool:

- **From 1.11.0 on:** run `fjotur upgrade`.
- **From 1.10.1 or earlier:** paste the [install command](../README.md#install) again. On Windows, `fjotur upgrade` can fail there.

**If it still fails, attach:** everything the command printed, the version before (`fjotur version`), and what
`fjotur logs` prints.

## Removing

### Fjotur is removed, but the system still tries to start it (Linux)

**What it means:** `fjotur uninstall --purge` deleted the files but could not stop the background service, and did not say
so. Nothing of Fjotur runs, but the system tries to start it again every 30 seconds.

**What to do:** see whether `systemctl --user list-units --all | grep fjotur` shows it. If it does:

```bash
systemctl --user stop fjotur-host.service
rm -f ~/.config/systemd/user/default.target.wants/fjotur-host.service
systemctl --user daemon-reload
```

(We made the stop fail on purpose, on Ubuntu 24.04, and these commands ended it.)

**If it still fails, attach:** what the first command prints, and your version of Linux.

### Fjotur was removed, but it is still running or some of its files are still there (Windows, removed with 1.11.3 or earlier)

**What it means:** Windows started Fjotur again while it was being removed, so some files could not be deleted. Running
the removal again does not finish it, not even after a restart.

If an installation ran for a long time and ended with `not installed: the new version's host did not come up (it did not say
so within 10 minutes); its log says more`, and removing 1.11.3 had failed here before, this is the cause too: clean up with
the steps below, then install again.

**Before you start:** do not install the new version yet: it waits for more than 10 minutes and then fails. If you have
already tried and it failed, the same steps below still apply. These steps delete everything Fjotur keeps on this
computer, as the removal would have.

- If this computer made the pool, the pool itself is gone: its members, invites, badges and records, and the keys that
  coding tools use. The other computers have to join a new pool.
- To keep the downloaded models, copy `%LOCALAPPDATA%\fjotur\models` to another place first. They are large.

**What to do:** in PowerShell, take away the two tasks that start Fjotur. A task that is already gone is reported as an
error; that is fine.

```powershell
schtasks /Delete /TN "fjotur host" /F
schtasks /Delete /TN "fjotur tray" /F
```

Once the tasks are gone, do not run `fjotur uninstall` again: it stops at `schtasks /Delete failed`, because it cannot
find the task, and deletes nothing. Go on with the steps below.

Save your other work and restart the computer. Then delete these, where they are there:

- in `%APPDATA%` and in `%LOCALAPPDATA%`: the folder `fjotur`, and folders whose names begin with `fjotur-removed-`
- the file `%USERPROFILE%\.local\bin\fjotur.exe`

On the computer that made the pool, the Windows Firewall rule you allowed then is still there, and lets others on the same
network reach that port. To remove it, open PowerShell as an administrator and run this (if your pool used another port,
put its number in place of 47311):

```powershell
Remove-NetFirewallRule -Name fjotur-meeting-point-47311
```

Then install Fjotur again.

(Tried on a virtual Windows 11 machine, by making the removal with 1.11.3 fail on purpose: after these steps Fjotur installed again. It also worked after trying to install the new version first and failing: the two tasks were still there then, and the two lines above deleted them.)

**If it still fails, attach:** which of these cannot be deleted, and what Windows says.

## Models

### "Couldn't run; back to …"

**What it means:** the pool could not run the model you chose, and went back to the one before. The line beside it says
why: "Fits if … lends … more", "The devices here can't run this model", or "Not ready within 30 minutes".

**What to do:**

1. If it says how much more is needed, lend that much more on that machine's page, or add another machine, then choose
   the model again.
2. If the devices can't run it, choose a smaller model.
3. If it was not ready in time, check that every machine is on and not paused, then choose it again.

**If it still fails, attach:** the model's name, the line beside it, and what `fjotur pool` prints.

### "The pool still has work. Switch models once it's done."

In a terminal: "a request is being answered, or a batch runs or waits: the model it needs stays; try again once they end".

**What it means:** something still needs the model that is running. In 1.11.0 and earlier it is also said by mistake for up
to 30 days after a batch has finished (7 for a trial). Nothing is lost, and the model goes on answering.

**What to do:**

1. Look at Work. If something is still running, wait for it, or cancel it.
2. If nothing is running, [upgrade](#upgrading) to 1.11.1 or later: the model can then be changed. To stay on the version
   you have, export the results you need, since the page does not open while Fjotur is stopped, and do step 3.
3. On the first computer, stop Fjotur, move all the files whose names begin with `batches.db` together, and start it again.
   `fjotur uninstall` only stops Fjotur and deletes nothing; do not add `--purge`.

   On a Mac:

   ```bash
   fjotur uninstall
   mkdir -p ~/fjotur-batches
   mv ~/Library/Application\ Support/fjotur/batches.db* ~/fjotur-batches/
   fjotur install
   ```

   On Linux:

   ```bash
   fjotur uninstall
   mkdir -p ~/fjotur-batches
   mv ~/.config/fjotur/batches.db* ~/fjotur-batches/
   fjotur install
   ```

   On Windows (not tried yet), do the same in `%APPDATA%\fjotur`.
4. Change the model. The list of batches is empty after this. To see the old ones again, run `fjotur uninstall`, move the
   new `batches.db` files away, put all the old ones back and run `fjotur install`; the model then cannot be changed again.

**If it still fails, attach:** `fjotur version`, a picture of Work, and when the last batch finished.

### "This model isn't running right now."

From the API: "this model is not served right now", with the reason in brackets.

**What it means:** the pool has no machine, or not enough memory, to run this model now.

**What to do:**

1. Look at the Overview: turn on the machines that are offline, and resume the ones that are paused.
2. On the first computer, run `fjotur pool`. Beside `not served` it says why.
3. If memory is short, lend more or choose a smaller model.
4. If "Different version; update first" stands beside the model, [upgrade](#upgrading) every machine to the same version.

**If it still fails, attach:** what `fjotur pool` prints, and `fjotur status` from each machine.

### "this model is not served right now", and `fjotur status` says "stepping aside"

**What it means:** Fjotur took memory to be short, and stopped the model to leave it to you. In 1.11.0 this can happen on a
computer with 16 GB or less although the model fits, and the model may not come back by itself. We saw it on pools made by
1.10.1, which go on lending as much after the update; a pool made new by 1.11.0 was tried once, with the smallest model,
and was not stopped. 1.11.1 stops a model much smaller than the memory lent less often; on a computer with 8 GB, or with a
model about as large as what is lent, it may still happen.

**What to do, from 1.11.1 on:** lending less no longer helps. Make room first, in one of these ways:

1. Close some programs.
2. Change to a smaller model on the Models screen (download it first).
3. Keep less for yourself: on the local page, This device > Memory, lower "Keep for myself". Your other programs then
   have less; 1 GB in place of 4 was enough when we tried, and nothing between was tried.

From 1.11.3 on, the third way is enough by itself: with room, the model is back within seconds. The page may first say
about 0.25 GB less than is short. If the model is not back, the page then says a new figure: lower "Keep for myself" by
that once more. If it is still not back, lower it further; a Mac with 8 GB may need 1.5 GB. Do not go below 1.5 GB on
such a Mac: if the model is still not back, close other programs, and if that does not help either, it has too little
memory free: use a computer with more. (tried on Ubuntu with 6 GB, in a virtual machine; the second lowering once)

After the first two ways, and in 1.11.1 and 1.11.2 after any, run `fjotur install`, which starts Fjotur again: with room, the model is back within a minute. Without room it does
not help: the model was stopped again after 23 seconds. If `fjotur status` says less than the model takes in the line of
the processor (1.2 GiB for the smallest), little was free when the pool was made, and what is lent has to be raised as well: do the
[steps for the blank page](#the-page-goes-blank-while-the-pool-is-being-created), also where the page is not blank.

Do not wait for the model to come back by itself on a computer with little memory. It does so only with about 2 GB to
spare beside the model and what you keep, and with 8 GB or less there may never be that much, even with every other
program closed: on 8 GB, with nothing changed in the settings, it was still stopped 18 minutes after the other program was
closed. With 16 GB it came back after about 12 minutes. (tried with the smallest model, in virtual machines: 16 GB with
macOS, 6 and 8 GB with Ubuntu; not on Windows)

**What to do in 1.11.0:** these helped when we tried them, on macOS and on Linux; neither was tried on Windows.

1. Lend less memory: on the local page, This device > Lend, then Apply. The model came back within half a minute, and the same
   shortage did not stop it again (with the smallest model, lending 2 GB on macOS and 1 GB on Linux; other models were not
   tried). Lend enough for the model you run.
2. Or run `fjotur install`. The model came back too, though it may be stopped again.

**If it still fails, attach:** `fjotur status`, and what `fjotur logs` prints.

### "every seat of … is taken, and the wait for one is reckoned at …"

**What it means:** every place to answer is in use. Where answers take four minutes or more, it can also be said the
moment an answer ends, though its place is about to be free. Coding tools, which send the next request at once, meet it
most.

**What to do:** send it again after a second or two. If it is refused again and again, another request is being
answered: wait for it to end.

**If it still fails, attach:** the whole message, and what `fjotur status` prints.

### The Fjotur icon is not in the menu bar (Mac)

**What it means:** Fjotur most likely runs, and the icon is behind the camera's notch. A menu bar with too many icons has
no room for all of them right of the notch, and macOS puts one that has just started at the left end, where it is hidden
first. That can happen after a restart or an update of Fjotur.

**What to do:**

1. Open Fjotur's page: run `fjotur open`. If it opens, Fjotur runs, with or without the icon.
2. Quit one or two other programs that have an icon in the menu bar, until Fjotur's shows.
3. Hold Command and drag it to the right. An app cannot choose its place by itself; from the version after 1.11.1 on,
   macOS keeps the one you gave it.

**If it still fails, attach:** what `fjotur status` prints, and how many icons your menu bar has.

## Slow answers

### "found …: Fjotur does not use it yet, and computes on the processor here"

The installer says this, and goes on. Answers can be slow without any message too.

**What it means:** this graphics card is one Fjotur cannot use yet, such as an AMD or Intel one, so the processor does
the work. With an NVIDIA card, the parts of a model that do not fit on the card run on the processor as well.

**What to do:**

1. Look at the Overview: it shows which device holds which layers.
2. If much of the model is on a processor, choose a smaller model, or add a machine with an NVIDIA card or a Mac with
   Apple silicon.
3. If only the first word is slow, the pool is reading a long text. If that happens on every turn of a conversation, see
   ["This pool remembers no conversation between turns"](#this-pool-remembers-no-conversation-between-turns).

**If it is slower than you would expect, attach:** what `fjotur pool` prints, each machine's processor, graphics card and
memory, the model's name, and the tokens per second.

### Since Fjotur last started, it writes much slower than usual (Windows, NVIDIA graphics card)

**What it means:** now and then Fjotur writes more slowly from one start on, and the same answer takes about 30% longer. We have seen it on one computer only, and do not know the cause yet.

**What to do:** once the answers being written are done, run `fjotur install`, which starts Fjotur again. After a new start it is usually as fast as before. An answer still being written is cut off.

**If it stays slow, attach:** what `fjotur version` and `fjotur pool` print, the graphics card's model, and the tokens per second you usually get and get now.

## Reporting it

Fill in the [problem form](https://github.com/fjotur/fjotur/issues/new?template=problem.yml) in English or Traditional
Chinese. What you send is public. It asks for:

- the message on your screen, copied whole;
- the version: what `fjotur version` prints;
- the system: macOS, Windows or Linux, and its version, for each machine;
- the machines: each one's processor, graphics card and memory, and which one made the pool;
- what `fjotur status` prints on the machine with the problem;
- what you did just before, and what the entry above asks you to attach.

**Before you post, read through what you paste, and take these out:**

- invites: the line starting with `fj1.`;
- keys: the one `fjotur pool create` prints at the end, and the one in a coding tool's settings file;
- your conversations, and the text of your files;
- from the log, more than you may expect: it holds machine names, addresses, and folder names with your account's name.
  Where something failed, it can hold a piece of what was being worked on;
- names and addresses you would rather not show. Write `driver.example` for a machine's name and `192.0.2.7` for its
  address.

If you did paste an invite or a key, deleting it is not enough. For an API key, press "Regenerate" on the API access
page: the old one stops working at once, and the tools that use it have to be set up again. For an invite nobody has
used, take that machine out on the first computer with `fjotur pool remove <machine>`.

A security problem goes in a [private report](../SECURITY.md), not in an issue.
