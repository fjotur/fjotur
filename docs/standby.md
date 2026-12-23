[中文](standby.zh-TW.md)

# Identity, being reached, and when the driver is away (second design)

2026-12-01. Replaces the parts of "When the driver is away" and "Identity and entrance" in [app.md](app.md) that conflict with it; those two sections of app.md stay as a record, marked at the top as replaced by this one.
Most of this version is not implemented yet; what has been built since is said where it belongs (the front's watchdog in section 1, the home network in section 5, parts of item 1 in section 6). The first draft (majority vote, terms) was reviewed separately once; all three reviewers found it doesn't hold in a three-machine home pool, and this version is rewritten after that review; the review results are at the end.

## What needs solving, in order of what has actually happened

1. **The front stuck** (2026-11-30, 25 minutes): the meeting point and the host were fine, but the front's watching loop was stuck, the model wasn't placed, and the pool couldn't answer.
2. **The driver restarting** (twice the same day, about a minute each; the host crashed once during a deployment, a few minutes): both announced and unannounced.
3. **The whole mini away** (has never happened, but it is the only driver, and it runs many other programs too).
4. **Credentials are symmetric**: each machine has its own credential, but it is a pre-shared secret, and the machine running the meeting point has to hold every machine's copy. So to let another machine also be the driver, every
   machine's secret would have to be sent to it (the maintainer: "naming several drivers first and then sending them all the credentials sounds like it could be improved").
5. **The way of being reached is a special case**: the mini can be reached by other machines through a Tailscale forward opened by hand (the maintainer: "there should be one general set of rules, not more and more special cases").
6. **A member machine compromised** (2026-12-07, the MacBook got data-stealing malware): isolating, revoking, replacing credentials, clearing copies of the shared secret, and putting it back were all done by hand across several
   sessions, and one step in between almost made the old credential valid again. When the compromised machine is a stranger's, no one will do this for them. See section six.

Items 1 and 2 can be solved without changing driver, and they happen most often; only item 3 needs another machine to take over. So the order is: first let the driver machine recover by itself and keep callers from being tied to the mini,
then let a second machine take over.

## 1. The driver machine recovering by itself

- **A watchdog for the front**: every 10 seconds the host sends the front a real health check through the local HTTP entrance (going the same way as requests, not another thread of the front reporting in by itself; that kind of
  reporting would still succeed with the kind of stuck seen on 11-30). After 3 misses in a row (or an answer saying the model isn't placed while there clearly are devices), the host restarts the whole front and writes it to the log and to
  `fjotur status`. The 11-30 case would have recovered by itself in about 30 seconds this way.
- **The host's loop doesn't stop because a measurement fails**: the host crashed during the 11-30 deployment because the outside program that reads idle time wasn't in the service's PATH. Outside programs the host calls are always written with full paths,
  and any measurement in the loop that fails is only written to the log, without stopping the host (this one is already done).

**The watchdog was built on 2026-12-01** (with the conditions as changed by the second round of review; `host/watchdog.py`): every 5 seconds the front writes `front-alive.json` (next to the settings): how long the current look at the devices
has been running, how long ago the watch over the devices last went round, whether the HTTP entrance is open, and how many requests in the last two minutes were refused because no model was placed. This is the front's state, not "this thread is still alive". The host looks every 10 seconds,
and restarts the whole front only in these cases: looking at devices has run over 5 minutes while requests are being refused; looking at devices has run over 30 minutes; open 15 minutes and still not taking requests; the HTTP entrance
has answered before but then fails to answer 3 times in a row (it asks for the model list, which touches no device and goes through no forwarding); no state written for over 60 seconds; the watch over the devices has not gone round for over 2 minutes, with no look at them running in that time (since 2026-12-16). Being idle, having no model placed, placing a model, and writing a long answer
don't count. At most 3 restarts an hour; beyond that it says so once and leaves it to the owner. A restart doesn't count as "crashing" and won't make the host give up on it. **Not done**: reusing the weights already placed on the units when restarting
(now the new front places them again, which takes a few seconds for 1.5B and a few minutes for 14B).

## 2. Callers not tied to the mini: a local entrance on every machine

- Each machine's host opens an entrance listening only on 127.0.0.1 (OpenAI-compatible, the same as the front's), forwarding to **the first driver that can be reached right now** (see section four); `fjotur endpoint`
  gives this address. The always-on callers on the brunna side (which now connect straight to 47312 on the mini) switch to their own machine's local entrance.
- Every few seconds the entrance health-checks the drivers on the list; when the first one doesn't respond, it switches to forwarding to the next within a few seconds; once the first one has responded steadily for 30 seconds, **new** requests go back to it, while streams in progress
  finish on their original driver, neither cut off nor drained.
- An announced restart (the driver says first "I'm restarting, at most N minutes"): the entrance still switches to forwarding to the next one (callers don't have to wait), but it doesn't count as a fault and isn't written as a warning.
- The local entrance also verifies callers (the entrance key), and doesn't take "coming from this machine" as authorization.

## 3. Identity: each machine's own key pair

- **The pool's key pair** (Ed25519): generated by `fjotur pool create` on the machine that creates the pool. The private key is used only to: issue machines' certificates, sign the revocation list, and sign the pool's settings (the driver list,
  the hash of the entrance key). **The private key need not stay resident**: the owner can move it somewhere offline and bring it out only to manage (invite, revoke, change the list); the resident copy is only on the machine that created the pool,
  visible only to the owner. The backup is a piece of encrypted text the owner keeps; after creating it, **a restore has to actually be rehearsed once** (`fjotur pool backup --check`), not just printed and taken as done.
- **Machines' key pairs**: each machine generates its own, and the protocol never sends a private key (it is kept in a file in the owner's account; this doesn't stop someone who gets the owner's account, it only keeps secrets from flowing between machines).
  When joining, a machine hands its public key to the machine that created the pool to sign, and gets back a certificate (X.509): the machine's number, name, role and expiry date.
- **Checking fingerprints when joining**: the new machine and the machine that created the pool each show a short fingerprint (worked out from both public keys), and the owner presses confirm only after seeing the two screens match. An invite only means "this machine may come and apply",
  not "the one applying is surely that machine".
- **Moving over from the current symmetric credentials**: a new certificate is not issued automatically on the strength of a symmetric credential (if a symmetric credential was ever leaked, automatic replacement would launder the impersonator into a legitimate one). The owner replaces all three machines one by one, checking
  fingerprints; once a machine is replaced, its symmetric credential is disabled. When all are replaced, symmetric credentials are turned off.
- **Connections**: standard mutually authenticated TLS 1.3 (Python's built-in `ssl`, no handshake of our own). Both sides check: signed by the pool, not expired, not on the revocation list, and **the expected
  machine** (when connecting to a driver, the other side must be a driver on the list; when a unit connects in, its name must match the machine on the certificate). So the machine running the meeting point **needs no other machine's secret**.
- **Expiry and renewal**: certificates last **one year** by default, and the machine that created the pool renews them when the owner uses it (from 60 days before expiry). Taking a machine away doesn't rely on expiry but on revocation: the revocation list is signed by the pool's key, has
  a version, and each machine keeps the newest one; on receiving a new list, the host actively cuts any connections the revoked machine still has open. **What can't be done, stated plainly**: a machine that is offline can't receive the new revocation list,
  and during that time it goes on trusting the old one; serving offline and revoking at once can't both be guaranteed.
- **The entrance key, honestly**: the pool's settings hold only the hash of the entrance key, so the key itself isn't on the driver's disk; but callers send the key with every request to the driver that receives it,
  so **the machine acting as driver can see the key at that moment, and the content of the requests too**. So the machines that can be driver are listed explicitly by the owner (section four), and by default only the machine that created the pool. Later, keeping the key hidden from the driver
  would need callers to sign requests with their own key pair; this version doesn't do that.
- **The cost**: adding the first dependency, `cryptography` (generating keys and signing certificates; the built-in `ssl` can only use them, not generate them). The phone path uses the new way directly when it is redone.

## 4. When the driver is away: follow the first reachable one in order, no voting

The first draft used a majority vote to choose the next driver; the review pointed out that a pool of three machines (one always on, one off at night, one often asleep) can hardly ever reach a majority, and that voting, terms and handing back all had gaps through which two drivers
could appear at once. This version doesn't vote:

- **The driver list**: an ordered list in the pool's settings, signed by the pool's key, **by default only the machine that created the pool**; the owner adds to it with `fjotur pool drivers mini pc`. **Only always-on,
  wired machines are added**: `fjotur pool drivers` refuses laptops and machines on Wi-Fi (macOS can't stop sleep when the lid is closed, so it would disappear halfway through standing in).
- **Every machine on the list keeps its meeting point and front open all the time** (not only once it stands in): the front is open but **places no model**, placing one only when a request is forwarded to it, and unloading it after being idle for a while.
  Each machine lets the pool reach its meeting point by the method in section five.
- **Each machine's host and units follow "the first reachable driver on the list"**: the host decides by itself, without asking anyone. When the first one can't be reached for a few seconds (30 seconds if unannounced, as announced if announced)
  it switches to the next; when the first one is back and steady for 30 seconds it switches back. Units don't restart: the host has units **wait at the meeting point of every driver on the list at once**, and they take whoever brings work.
- **A unit works for only one front at a time**: the unit holds this lock itself. When another front comes to place a model or send work, the unit answers "serving so-and-so", and that front uses another unit or
  waits. The front holding the lock renews it with the unit every few seconds; if not renewed for 30 seconds (for example its machine disappeared), the lock is released automatically and other fronts can use it. This is the only place a "lease" is needed, and it lives on the unit, covering only the unit itself,
  with no need for machines to agree on who is driver.
- **What happens when two drivers are there at once** (it happens when the network splits in two): each answers with the units it can reach; LLM requests share no state with each other, so the answers are all right, only
  each side has less compute. The reason nothing breaks is the unit lock above (one card is never placed by both sides at once). When the network is back, everyone follows the first one again in order, and the second front, once idle,
  unloads its model.
- **The job service doesn't move**: the other machines on the list don't open the job service; when the first one is away, the entrance for command jobs answers "the original driver is away, the jobs stay there, please don't resend".
- **Membership management doesn't follow the driver**: inviting, revoking and changing the list all need the pool's private key, regardless of who is driver; a driver only needs the pool's public key and the newest revocation list.
- **While standing in**: `fjotur status` says "this machine is standing in". It doesn't prevent sleep (only always-on machines are on the list).

## 5. Being reached: one set of rules, one implementation per kind of network

"How this machine lets the pool reach one of its ports" is an interface, with one implementation per kind of network:

- `problems()` (what keeps other machines from reaching this one), `address()` (which address they connect with: a name or an IP), `open(port)`, `opened(port)`.
- **There are two implementations** (`reach.py`). Tailscale: `tailscale serve --tcp <port> tcp://127.0.0.1:<port>` (only within the tailnet). The program listens only locally and leaves the forwarding to Tailscale,
  with no firewall change needed. The home network, the default since 2026-12-09: the meeting point listens on the local network itself ([home-network.md](home-network.md)). A public meeting point gets an implementation later.
- When this machine is added to the driver list, the host `open`s the meeting point's port and writes it into its own address record (signed with its own key, synced through the meeting point). The one opened by hand on the mini is taken over by the host.
- **The PC on Windows**: the host, meeting point and front are all on the Windows side (Tailscale is on the Windows side too), forwarding to Windows's 127.0.0.1; only command jobs run in WSL.
- When it can't be done (no Tailscale, this user has no permission to change serve), `fjotur status` says what is missing and which line the owner has to run, and this machine doesn't go on the list.

## 6. When a machine is compromised

The MacBook on 12-07 was the first time. It could be cleaned up then because the machine was the owner's own and someone happened to be there doing it step by step; once the pool is open to strangers, neither of those will be true.
So what this section has to do is turn what was done by hand that day into the pool's own rules and commands, and **before strangers are let in, items 1, 2, 5 and 6 below, and the part of item 4 about "connecting with a credential that has been
replaced", have to be done first**; the rest of item 4 and item 3 are done together with the key pairs in section three.

### What a member machine holds

To know what to replace when a machine has a problem, you first have to know what it holds. Today a member machine holds:

- **Its pool credential** (`secrets/credential.json`): whoever gets it can join the pool under its name.
- **The pool's shared secret**, as long as its settings still have `secret_file`: whoever gets it can join under any name, as long as the driver still accepts the shared secret. On 12-08 it was removed from the MacBook and the PC,
  and kept only in one place, the mini.
- **The local page's token** (`secrets/page-token.json`): it only opens that machine's own page, and replacing it has to be done on that machine.
- **The content that passes through it**: a machine with the role `owner` sees the questions and answers it computes; a program unit sees the inputs and outputs of the command jobs it runs. These can't be taken back, only listed.
  A machine with the role `supplier` gets no work containing content today: the meeting point refuses to let its units take models and command jobs (`transport.py`), so it holds no questions;
  if it ever starts computing, this item first has to be replaced by the rule in item 6.
- **The driver machine also has**: every member's symmetric credential (`members.json`), the entrance key, and the batch database. So a compromised driver means the whole pool has to be rebuilt, which is also why section three
  changes to key pairs.
- **Not managed by fjotur, but there in fact**: the SSH keys used for deploying between machines, and the owner account's password. The command can only remind, not do it.

### 1. Before strangers join, the shared secret has to be removed completely, and putting a revoked machine back has to be an explicit action

The shared secret is left over from before symmetric credentials, and the real pool no longer accepts it (`accept_shared_secret = false`), but the default in `host/plan.py` still accepts it, and so does a pool
that `fjotur pool create` adds to settings from before (a new pool is already written with `false`), so if someone ever starts a pool with the defaults, the copy that leaked can get in. So the default still has to change to not accepting it, and `fjotur pool create` has to write `false` every time; as long as the pool has any machine with the
`supplier` role, the driver refuses to start with settings that accept the shared secret.

Revocation has to change too. A revocation is an empty file `revoked/<machine>`, and when this was written `members.invite` deleted it first thing, so "sending an invite" also put the revoked machine back,
and between sending the invite and that machine actually using it, its old credential worked again (fixed on 2026-12-09: the file is now deleted only once the invite is used, after the old credential has been replaced; the two changes below are not built yet). When the MacBook was put back on 12-08, nothing went wrong only because it was deliberately replaced within a few seconds. Changed to:

- **Revoking by time**: `revoked/<machine>` records when it was revoked, and any credential issued to that machine before then is not accepted. A new credential is issued later than that and is naturally accepted, so sending an invite
  no longer needs to touch revocation, and the old credential can't come back to life in between.
- **Putting a revoked machine back has to be said out loud**: `fjotur invite` refuses to invite a machine that was revoked; `fjotur pool readmit <machine>` has to be used instead, which first says when and
  why this machine was revoked, and sends the invite only once the owner confirms. The confirming has to be done by the owner in person on the driver: the command asks the owner to type that machine's name in the terminal, accepts no `--yes`, and has no API. What it can't do is stated too: a
  program that can type in that terminal can type the name just as well; what stops it is the platform's permission checks on agents, not this command.

### 2. A "this machine has been compromised" command

`fjotur pool compromised <machine> [--since <time>]` does on the driver, all at once, what was done by hand on 12-07, and in a fixed order, without relying on memory:

1. **Revoke** that machine (revoking by time, so all credentials it holds stop working at once), and the meeting point cuts any connections it still has open.
2. **Always replace the shared secret**: regardless of whether that machine says it has it, since a compromised host will lie; replacing an unused shared secret costs nothing either. The hosts' reports (which need one more column,
   saying only whether the settings have `secret_file`, not its value) are used only to list which machines still need that line removed.
3. **When it is a machine on the driver list** (section four), the entrance key and all member credentials have to be replaced; until the key pairs are done this means rebuilding the pool, and the command says so plainly.
4. **List what it ever held**: the items on the list above that it actually had, plus what it computed after `--since`, that is, which models' answers it wrote in which periods,
   and which command jobs it ran (the jobs' numbers and callers). The owner or the callers use this list to decide which results to rerun, and the callers of the jobs are also notified.
5. **To-dos for the owner**: that machine's local page token, reinstalling, and SSH keys and passwords outside the machine are things the command can't do, so they are listed as to-dos.

Putting it back is a separate action (item 1's `readmit`), which waits until the owner says that machine is clean.

### 3. Each machine's own key pair

This is section three; here it only adds what it means for "compromised": the meeting point holds only each machine's public key, so when one machine has a problem only that one is revoked, without involving the others; when the driver machine has a problem, what matters is only the pool's
private key, and if the private key is normally kept offline, even that is fine. This is the premise for step 3 of item 2 shrinking from "rebuild the pool" to "revoke one machine". Section three is still waiting for the owner to decide.

### 4. Credentials need an expiry date, and renewing means replacing

Section three says they expire after a year and are renewed when the owner uses the driver. Here one thing has to be said honestly: **whoever holds a credential can renew it**, so an expiry date alone doesn't stop someone who stole the credential; they will renew it too.
What really helps is that **every renewal issues a new one and the old one stops working at once**: as soon as either the original machine or the thief renews, the one in the other's hands no longer works.

The signal can't just be waiting for "both sides renewing": the thief can renew first, and the next time the original machine connects, it holds a credential that has been replaced, which only looks like failing to connect. So **anyone connecting with a credential that has been
replaced is a signal**: the driver first suspends that machine (no work sent, disconnected) and notifies the owner, and the owner decides whether to go through item 2, or whether that machine just restored from an old backup and picked up the wrong
credential. This item doesn't need to wait for the key pairs: today `members.json` keeps only the newest credential for each machine, and just keeping the numbers of the replaced ones is enough to recognize "this is that machine's old one" rather than
"unknown".

Strangers' machines get short expiry (for example 30 days), renewed automatically while online; one's own machines stay at a year.

### 5. Deliberately returning wrong results

The bigger risk with strangers is not theft but returning wrong things. The pool already has spot checks: the front's `--check-share` gives a share of answers to another machine to reread, `--check-trust-after` lets
devices that are always right be checked a little less, and on disagreement the front prints `CHECKED` (see [joining.md](joining.md)). The whole-number engine computes exactly the same words on different devices, so the comparison is
word-for-word equality, not tolerance. But today it has four gaps:

- **The real pool doesn't have it on**; the default is not to check. Changed to: when the pool has machines with the `supplier` role, the front by default turns on spot checks for their answers; the owner can raise the rate but not turn it off. The draw is made after the answer
  has been handed over, so the writing machine doesn't know in advance which question will be checked (that is already so today).
- **Who checks**: today the machine chosen for a spot check is picked only by whether it has the whole model and whether it wrote this question, not by role, so a stranger who opens two `supplier` machines can have them check each other and always agree.
  Changed to: answers written by a `supplier` are checked and judged only by machines with the `owner` role; when no `owner` machine can check, it is recorded as not checked, and counted toward that machine's risk
  (the share of work sent to it is lowered), never taken as passing. There also needs to be an **operator** identity: several machines lent in by the same person count as one party, recorded at invite time as whose they are; otherwise one person opening
  ten machines gets ten votes.
- **It only says they differ, not who is wrong, and does nothing**. Changed to: on disagreement, another `owner` machine reads it again to judge; a device judged wrong stops taking work at once and goes through item 2,
  and the list in step 4 of item 2 also lists the answers it wrote after `--since`, not only blocking work from then on.
- **Some paths aren't checked at all today**: answers written by a helper aren't checked (`_check_all`: "a helper wrote it, and the main line is not asked to check"); when the queue
  waiting to be checked is full (8), it simply skips. For a `supplier` both have to be closed: what it writes as a helper has to be checked too; when the queue is full, no work is sent to it until the checks are done, instead of skipping,
  or else it could flood the queue first and then cheat without being caught.
- **Only answers with the whole model on one machine can be checked**. When the line is cut over several machines, it has to be possible to give the output of one stretch of layers to another machine to recompute, comparing the values that stretch sent out; the whole-number engine
  is bit-identical here as well.
- **Command jobs have no spot checks**. Changed to: a share of the jobs in the same `group` is given to another machine to rerun, comparing the hashes of the outputs; where the command itself isn't deterministic (for example it uses random numbers without a seed),
  they can't be compared, so such jobs have to say so when handed in, and are not sent to `supplier` machines.

### 6. Which work may be sent to strangers

The five items above are about after something goes wrong, but for strangers, whatever is put in their hands has already been given to them. Today's rule is to send no work that contains content (see "What a member machine holds"),
which is the right default. If `supplier` machines ever start computing, there first has to be a placement rule: **by default nothing is sent, and it is sent only when the caller says on that job that it may be**, and only of the kind that doesn't need the content
understood (see the third path in [privacy.md](privacy.md)); the team edition has no placement rule today, and when it gets one it follows this one too.

## In how many steps (each step works when done)

1. **The front's watchdog** (section one). On its own it solves the 11-30 case.
2. **A local entrance on every machine** (section two), forwarding only to the mini at first; brunna's always-on callers switch to the local entrance.
3. **Identity changed to key pairs** (section three), replacing machine by machine with fingerprint checks, and turning off symmetric credentials.
4. **The interface for being reached** (section five), with the host taking over the mini's hand-opened forward.
5. **A second driver** (section four): the PC goes on the list, keeping its meeting point and front open all the time; units wait on both sides; the unit lock; the local entrance forwards in order. First rehearse once by stopping the mini's host by hand.
6. (Later) a single-machine mode serving only its own owner when no driver can be reached; a queue for the job service.

Before strangers are let in, item 1 of section six also has to be done first (shared secret not accepted by default, revoking by time, `readmit` confirmed by the owner in person), item 2
(`fjotur pool compromised`, always replacing the shared secret), the part of item 4 "suspend and notify when someone connects with a credential that has been replaced", item 5 (`supplier` answers spot-checked and judged only by `owner`
machines, an operator counting as one party, helpers' answers checked too, no skipping when the queue is full) and item 6 (nothing sent by default, only when the caller says so). Item 3 and the rest of item 4 follow step 3
above.

## Not decided (not settled yet)

- Whether to add the PC to the driver list (this design: add it, second in order; not the MacBook).
- Where the pool's private key is normally kept: on the mini (convenient) or offline (safer, brought out only to manage).
- Adding the `cryptography` dependency.
- The first step (watchdog) and the second step (local entrance) depend on nothing else and can be done first.

## Review (2026-12-01, first draft)

Models from three different families reviewed separately, each from one angle, unable to see each other: A (GPT-6.2 Astra, security and trust), B (Gemini 4 Carbon, correctness of distributed systems and real failures at home),
C (Grok 4.7, opposing side: is it worth it, is there something simpler). The issues are the union; the "Checked" column is the result of my checking against the design or the code.

| Issue | Who | Checked | How this version changes it |
| --- | --- | --- | --- |
| A three-machine pool can't reach a majority: the common state is the PC on and the MacBook asleep, so when the mini is down the PC has only one vote, and automatic takeover never happens | B, C (A also raised it) | True, the first draft said so itself | No voting; follow the first reachable one in order |
| No one listens on the standby port, so reports can't get in | B | True: the first draft said "when not standing in, no one listens on that port" and also had reports sent to that port | Drivers on the list keep their meeting point open all the time |
| Reports aren't bound to who is chosen and there is no "one vote per term", so two drivers with the same term can be chosen at once | A, B | True | No voting |
| Old reports can be replayed; clocks across machines are unreliable | B | True (the first draft didn't state how fresh reports are) | No voting; each machine looks only at whether it can reach others right now |
| "No lease needed" is wrong reasoning: the old driver doesn't know it was cut off and keeps thinking it is driver; units get split in two | B, C, A | True | When two drivers are there at once, rely on the lock on the unit; each machine switches back in order |
| When handing back to the first one, no one can sign the next term | B | True | No terms; switching back to the first one is each machine's own judgment |
| After handing back, if the mini's problem is still there, it goes back and forth every 13 minutes | B | Plausible (not tested) | Switching back needs the first one's health checks steady for 30 seconds; only new requests go back, streams aren't cut |
| A stuck front shouldn't change driver; it should restart the front locally | B, C | True: on 11-30 the meeting point was reachable and the front hadn't placed the model | The watchdog in section one |
| The front's own heartbeat in another thread goes on succeeding and misses a stuck front | B | True: on 11-30 it was the front's watching thread that was stuck | The watchdog goes through the real HTTP entrance |
| Units only get where to connect at startup, so changing driver means restarting units | B | True (code) | Units wait at every driver's meeting point |
| "The entrance key is only stored as a hash, so a stand-in driver can't get it" is wrong: every request sends the key over | A | True | Rewritten honestly; the driver list is listed explicitly by the owner |
| Certificates of 30 days, and if the machine that created the pool is in repair for two weeks, the whole pool's certificates expire | B (C also raised the sleeping MacBook) | True | One year; revoking relies on the list, not on expiry |
| Automatically replacing symmetric credentials with new certificates would launder a once-leaked symmetric credential into a legitimate identity | A | True (by reasoning) | Replace machine by machine with fingerprint checks |
| An invite only proves holding the invite, not that it is that machine | A | True | Check fingerprints when joining |
| The pool creator's private key is on a machine used every day; the backup was never rehearsed | A, C | True | Can be offline; the backup needs a restore rehearsal |
| "The private key never leaves that machine" claims too much for a software private key | A | True | Rewritten |
| The revocation list may not be the newest; serving offline and revoking at once can't both be had | A | True | Stated; actively disconnect on receiving a new list |
| A laptop as standby: macOS can't stop sleep when the lid is closed | B, C | True (macOS behavior) | The list refuses laptops and Wi-Fi machines |
| The PC's host is on Windows and command jobs are in WSL; which side to forward to has to be decided first | C | True | Stated: all on the Windows side |
| The local entrance doesn't depend on keys, yet was placed at step four | C | True | Moved to step two |
| The whole key pair setup is too heavy; keep symmetric credentials and, when moving by hand, copy them only to the named machine | C | This is a trade-off, not an error | Not adopted: the maintainer doesn't want to send all the secrets to the driver, and the second driver in section four keeps its meeting point open all the time, so it would hold the secrets all the time; only key pairs avoid that |
| When a voting host is compromised, a majority can't guarantee a single result | A | True | No voting; it is stated that the home pool's security promise only goes as far as "the machines are the owner's" |


## Second round of review (2026-12-01, this version)

The same three angles, new conversation threads, unable to see each other or the first round's conversations: A (GPT-6.2 Astra, security), B (Gemini 4 Carbon, distributed systems and failures at home),
C (Grok 4.7, opposing side).

**All three agreed, and I checked it is true (errors in this version itself)**:

| Issue | Who | Checked |
| --- | --- | --- |
| The watchdog treats "devices present, no model placed" as a fault, but section four wants standby and idle fronts to place no model: it would restart a healthy front every 30 seconds; a model that takes over 30 seconds to load would never get placed; long streams would block its own check and be misjudged | A, B, C | True: section one and section four contradict each other directly |
| The watchdog goes through the local entrance, and when the entrance is already forwarding to the PC, it checks the PC, not the mini | A | True: section one says it goes through the local entrance, section two says the entrance forwards elsewhere |
| The timers are in the wrong order: the entrance switches away in a few seconds, the watchdog only rescues after 30 seconds, and the unit lock is released only after 30 seconds, so when the front is stuck, requests are first sent to a PC that can't get units | B, C | True (the numbers in the document) |
| If the front's renewal is in another thread, it keeps renewing while the front is stuck, and the lock is never released | B | True (the same reason as the watching thread being what was stuck on 11-30) |
| The lock records only the holder, which can't stop late work sent in an earlier round; after mini→PC→mini, old messages even have the right name | A, B | True: each grant needs a lease number that is never reused |
| With the model cut over several units, two fronts each locking a part wait for each other and neither can place it; "each side answers on its own, only with less compute" doesn't hold for a model cut by layers | B, C | True |
| When switching back to the first one, the PC still holds units (streams not finished, idle not yet unloaded), so the mini can't place the model | B, C | True |
| The signed settings have no version number, so an old list can come back to life | A, B | True: only the revocation list has a version |
| When the host itself crashes, the watchdog goes with it | C | Partly: the host is brought up by the operating system's always-on mechanism (brunna's keepalive on the mini, launchd on the MacBook, Task Scheduler on the PC); but one that crashes right at startup, as on 11-30, keeps starting over |

**Raised by only one, to be decided**:

- C: this version should only do the watchdog (with the conditions corrected, reusing the weights already placed on the units when restarting); remove the second driver, the unit lock and the key pairs entirely. Reasons: the PC is off at night and used for games during the day,
  so it isn't a qualified second driver; a cold front can't save the most common one-minute restart; the whole mini being away has never happened; and the second driver brings more new failures than it saves.
- B, A: the second driver can be fixed, but needs: a lease number per grant, units taken all together or released all together (or taken in a fixed order), the stand-in front actively unloading and releasing the lock when switching back, health checks reporting
  "whether the model can be assembled" and not only being alive, preventing Windows sleep while standing in, version numbers on the list and settings, fingerprints bound to the whole application (machine number, role, invite),
  the local entrance also letting callers verify it is Fjotur, and a recovery procedure for when the root key is lost.
- A: once the PC is on the driver list, it has the right to send work to units at any time (not only when the mini is away); the owner should understand this when adding it.
- B: when a command job is sent and the connection drops, its status has to be checkable (with an idempotency key); jobs running in WSL on the PC shouldn't be killed when the mini restarts.

**My judgment**: after two rounds, what these three machines will really run into, and what can be solved cheaply, is section one (the watchdog, with the condition changed to "requests are waiting but the scheduling loop isn't moving", leaving
idle and loading alone; probes not going through forwarding; reusing already placed weights on restart). The second driver needs a lot added, and the "whole mini away" it guards against has never happened, while the PC is often away.
The suggestion is to do only section one for now, and come back to the second driver and the key pairs when there is a reason (the whole mini really has been away, or a second person wants to join), starting from the lists of these two rounds of review. This is not settled yet.
