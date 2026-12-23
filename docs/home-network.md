[中文](home-network.zh-TW.md)

# No Tailscale on a home network

Last updated: 2026-12-23. Status: the code on the computer side is done (tested with Windows as a member and a Mac as the driver); a Mac as a member runs inside Fjotur.app, verified end to end (12-10); see "Mac as a member: running inside Fjotur.app".

Decided (2026-12-03): at launch, machines on the same home network must be able to find each other and form a pool on their own, without installing Tailscale first. Connecting back home from outside (through our relay, with iroh) is not in this document; it was first planned for after launch, and 【decided, 2026-12-09】 it is now done in the first version. Tailscale stays, as a choice for people who already use it.

## How a tailnet pool connects

The default since 2026-12-09 is the home network: there the meeting point listens on every address of the driver itself, and closes connections from beyond the local network before reading anything. A tailnet pool (`fjotur pool create --network tailnet`) connects like this:

- The meeting point (`meet.py`) runs on the driver and listens only on 127.0.0.1; `reach.Tailscale` uses `tailscale serve --tcp` to open that port onto the tailnet, so the program itself does not listen on outside network interfaces.
- The units of the other machines connect out to the meeting point on their own (`--join address:port`), with TLS-PSK using each machine's own credentials (`members.py`). The address is written into the driver's settings at `pool create`, `invite` puts it into the invite code, and the joining machine stores it and uses this address from then on.
- `reach.Reach` was an interface from the start, and when it was written it left room for "the home network" as a second way.

## Three things to change

1. **The meeting point listens on the home network.** A home network has no `tailscale serve` to forward through, so the meeting point has to listen on the network itself. It listens on "all interfaces", not bound to one address (if the router changes the address, the bound one stops working); connections that do not come from the local network (private addresses, link-local addresses) are refused before the handshake. After that it is TLS-PSK as before, and a connection that cannot guess the credentials does not get through the handshake.
2. **Find the meeting point's current address.** The invite code holds the driver's name on the home network (its Bonjour host name, for example `some-mac-mini.local`), not an IP (this is so on a Mac; a driver on Windows or Linux puts its IP there, since no name of theirs is relied on yet); on every connection the operating system resolves the name to the current address, so it is still found after the router changes the address. macOS, Windows 10 and later, and Linux with nss-mdns installed all resolve `.local` names, and so does iOS (with only the local network permission, not the multicast permission that needs separate approval), so the computer side needs no Bonjour code at all. Since 2026-12-22 a Mac driver's invite also carries the IP it has at that moment, which a joining machine uses when it cannot look the name up. Looking the address up ourselves and falling back to the last IP that connected (`where.Found`) is written, but nothing uses it yet. Advertising a Bonjour service (`_fjotur._tcp`) waits until the phone needs a "nearby pools" list. The places that keep connecting to the meeting point (the unit's connection, finding another machine through the meeting point, the program unit) share one "where the address comes from" object. Today it gives the address from the settings in both kinds of pool: a fixed one in Tailscale pools, and in home pools the name, which the system resolves at each connection.
   - **Why Bonjour names and not our own UDP broadcast**: for a phone app to send its own UDP broadcast or multicast, iOS needs a permission Apple approves separately; resolving `.local` names or finding services with Bonjour only needs to be declared in Info.plist. And on macOS our own multicast is blocked by the local network permission (see the experiment below), while the system's Bonjour is not.
   - **Security**: anyone can forge a Bonjour answer, but a forged one can only lead the machine to a wrong address, which does not get through the TLS-PSK handshake, so all it costs is a failed connection, and the machine tries again. So finding the address needs no separate verification; trust is still in the handshake.
3. **`reach.HomeNetwork`.** The second implementation of `Reach`: `address()` is this machine's address on the home network, `problems()` says when it has no home network address, and `open()` asks the Windows firewall to let the meeting point's port in (one administrator prompt; other systems need nothing). The meeting point itself does the listening, and nothing is advertised. `app.py` decides which one to use in one place only.

Each side seeing a confirmation phrase when joining is done separately from this.

## Experiment (2026-12-03, mini on macOS 27.0.1)

On mini the host is a LaunchAgent at the user level (`gui/501`). The same Python (production's `.venv`) was run as a temporary LaunchAgent and removed when done:

| What | Result |
|---|---|
| Connect out to the PC's home network address | **Blocked**: `No route to host` (errno 65), and no prompt appeared |
| Send our own mDNS query (multicast to 224.0.0.251) | **Blocked**: same as above |
| Listen on 0.0.0.0 and let the PC connect in | **Works**: the PC connected in successfully |
| Register a service through the system's Bonjour (`dns-sd -R`) | Registered (mDNSResponder answered registered and active); **whether other machines can see the service is not verified yet**: the MacBook could not be reached at the time, Python on the PC got no answer even to ordinary mDNS queries (probably the Windows firewall, or the network set to "Public"), and Windows' `Resolve-DnsName` does not look up services (PTR answered name does not exist) |
| The PC looks up mini's `.local` name with Windows' own resolver | **Works**: resolved to mini's home network address. mini's system Bonjour answers others on the network, whether or not our program is in a LaunchAgent |
| A device on the PC joins the meeting point listening on the home network on mini, using mini's `.local` name and port (this branch's code, `only_from=on_home_network`, a separate port and a test secret, not touching the real pool) | **Works**: the meeting point received that device. The PC used its existing code: connecting by name is resolved by the system anyway, so nothing changes on the device side |

Running in the sandbox's shell is blocked the same way (connecting out and mDNS).

So:

- **A Mac as the driver works**: other machines connecting in are not limited by the local network permission, and other machines can resolve its `.local` name.
- **A Mac as a member (connecting out to the home network)**: a LaunchAgent running Python directly is blocked; for the later solution see "Mac as a member: running inside Fjotur.app". The idea at the time was: Apple's TN3179 says launchd daemons and programs run as root are not limited by the local network permission; so the host on a Mac would be installed as a LaunchDaemon with `UserName` (which takes the administrator password once at install). This is **not verified yet**; trying it needs administrator rights on that Mac.
- **Windows members**: connecting out has no such limit. Finding the meeting point with Bonjour has to go through Windows' own mDNS (the system API), or a firewall rule added at install; not verified yet. When Windows is the driver, listening on the home network needs the firewall to allow it (done since 2026-12-09: `fjotur pool create` asks for it, with one administrator prompt).

## Mac as a member: running inside Fjotur.app (experiments 2026-12-09, 12-10, MacBook on macOS 26.6.2)

What macOS blocks is not LaunchAgents but apps that have not been allowed yet: it asks the user, and records the answer on "the responsible app". When launchd starts
Python directly, the responsible one is Python itself, and the name in the prompt and in the list is "python3.13".

| What was tried | Result |
|---|---|
| LaunchAgent runs the venv's Python directly, not allowed yet | Blocked, `EHOSTUNREACH` (errno 65) |
| The same, after allowing "python3.13" | Connects |
| LaunchAgent runs the program inside an ad-hoc signed app (it only starts Python), with `AssociatedBundleIdentifiers` added to the plist; python3.13 was already allowed at this point | **Blocked**: under the app, the app's permission is what counts |
| After allowing it (the list says "Fjotur") | Connects; grandchild processes connect too, by IP or by `.local` name |
| An app with the same bundle id: moved elsewhere, Info.plist changed and an icon added, the program swapped and re-signed | All connect, without asking again: the permission follows the bundle id |

So the host and the menu bar icon both run inside `~/Applications/Fjotur.app` (`host/macos_app.py`). The program in the app is
built from `host/macos/launcher.c`, with both kinds of Mac in the same file; most Macs have no compiler, so the built file goes into the package. It only
starts the command it is given, and passes launchd's stop signal down. An install writes this app again only when its version, program or icon has changed, and signs it itself with `codesign -s -` (no Apple
account needed); the bundle id is always `com.fjotur.Fjotur`, so upgrades don't ask again. The first time the user joins, they are asked once whether "Fjotur" may find devices on the local
network.

With python3.13's own permission turned off (12-10 18:36), inside the real Fjotur.app, connecting to mini by IP works, but looking up the `.local` name fails.
Trying from ssh gives the same: `/usr/bin/python3` (allowed in the list) can look it up, python3.13 cannot; the app's own program (same bundle id) can.
So when macOS decides on "looking up a name on the local network", it looks at the program that asks, not at which app it runs inside; for "connecting", it looks at the app.
So the app's program gained `Fjotur --resolve NAME`, and puts its own path into `FJOTUR_APP` for the programs it starts; a
Python process with this environment variable asks the app to look up `.local` names for it (`names.py`), and other names are looked up as before.

Verified end to end at 12-10 19:01 (with python3.13's own permission off): mini opened a temporary home network pool (its own port, not touching the real tailnet pool),
and on the MacBook `fjotur join`, the host and the unit all ran inside Fjotur.app and joined using `Alexs-Mac-mini.local` from the invite code; the driver could see the MacBook's
hardware report, and one chat question was answered by the MacBook's unit. When `fjotur join` runs in Terminal, Terminal's own permission is what counts, so a new user would be asked once whether "Terminal" may find devices on the local network,
with no way to see why. So `join` does not touch the home network itself: it stores the invite code next to the settings, starts the host, and the host running inside Fjotur.app exchanges it for credentials,
while `join` waits in Terminal for the host to say how it went (verified on the MacBook at 12-10 19:14: `join` run from the shell, the host got the credentials, four seconds later `join` said it had joined,
and then a chat question in the pool was answered by the MacBook). This way only "Fjotur" is asked, once. While waiting for the host to get the credentials, `join` says in the system's language what it is waiting for: when the host gets "no route to host" even to the router, macOS is not yet letting Fjotur onto the local network, and for the first 30 seconds it says "macOS is asking… please press "Allow"", after 30 seconds it says "Fjotur does not have local network permission: go to System Settings… and turn it on" (people who pressed "Don't Allow" are not asked again); when the router can be reached and only the driver does not answer, it says the driver may be off or not on this network (measured on the MacBook on 12-10: inside Fjotur.app, connecting to the router times out rather than being blocked; with python3.13's own permission off it is errno 65 at once). What still touches the home network from Terminal is only `fjotur leave` (it tells the pool this machine is leaving;
when it can't connect it says "the driver can remove this machine with `fjotur pool remove`") and `join --no-install`. Not verified yet: what the first
prompt looks like on a brand new Mac.

## Later, when the phone needs "nearby pools": how each platform advertises and finds services (one interface, one implementation each)

| Platform | Advertise (driver) | Find (member) |
|---|---|---|
| macOS | The system's mDNSResponder (`dns-sd -R`, or the dns_sd API) | Same as left (`dns-sd -B`/`-L`); whether it is limited by the local network permission needs verifying |
| Windows | The system's `DnsServiceRegister` (from Windows 10 1809) | The system's `DnsServiceBrowse`; or mDNS from Python plus a firewall rule |
| Linux | Avahi (`avahi-publish`) or mDNS in pure Python | Avahi or pure Python |
| Phone | Not a driver | iOS's `NWBrowser` (Info.plist declares `NSBonjourServices` and `NSLocalNetworkUsageDescription`) |

## Order

1. The "where the address comes from" object, connected to every place that uses the meeting point's address; Tailscale pools behave as before (shown by tests).
2. The meeting point listens on all interfaces and refuses non-local sources before the handshake.
3. The invite code holds the driver's `.local` name; test the PC against mini (Windows as a member, a Mac as the driver; this direction needs no administrator password).
4. `reach.HomeNetwork` and the choice in `app.py`; which one `pool create` uses by default. **Done**: since 2026-12-09 the default is the home network.
5. A Mac as a member. **Done 2026-12-10**, by running the host inside Fjotur.app instead of as a LaunchDaemon, so no administrator rights are needed.

## Not decided or not verified yet

- When Windows is the driver, whether other machines can resolve its `.local` name (Windows 10 and later answer for their own name, but this needs verifying); if they can't, use a Bonjour service. Until then such a driver's invite holds its IP, which no longer works once the router changes the address.
- Whether services advertised through the system's Bonjour can be seen by other machines, and why the PC gets no mDNS answers: needed only when building the phone's "nearby pools".
- Some routers' Wi-Fi blocks multicast between clients (client isolation); then only the stored address can be used, and the user should be able to see why.
