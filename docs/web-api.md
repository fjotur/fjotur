[中文](web-api.zh-TW.md)

# The local web page and its interface

Last updated: 2026-12-23. Status: built as below; port 47315, opened with `fjotur open`. The design draft (private) is "local web page for the personal edition".

## The web page and the local interface

- **The web page itself** (the screens, four languages, all the front-end code): its source is in `frontend/` at the root of the repo (React, TypeScript, Vite, i18next, TanStack Query); `npm run build` writes the output into `src/fjotur/web/` (`index.html` plus `assets/` with hashes in the file names), and the output is committed together with the source, so people installing the app do not need Node. A change to the front end has to be built again before it is committed. In `frontend/`, `npm test` runs the tests of data shaping and of the four languages, and `npm run typecheck` checks types. The later team edition's console and the market website get their own repos; shared components and visual rules are pulled out into a package once they are stable.
- **The local interface behind the web page** (reading state, changing settings, making invites): in the host. The interface is the only point of contact between the web page and the host; the web page does not read the host's files directly, and the host does not know what the web page looks like.
- The chat page calls `POST /v1/chat/completions` on the same port (with the local token); the interface adds the front's key and passes it on, and streaming comes back piece by piece as usual; the web page never gets the key, and needs no cross-origin permission. On a member the interface hands the question to the driver over the meeting point and gives the answer back the same way, streamed piece by piece or whole; what is handed on is `model`, `messages`, `temperature`, `max_tokens`, `seed`, `top_k`, `top_p`, the two penalties and `enable_thinking`, and no other field. A machine whose role may not ask returns 403 `not_allowed`, and one with no pool credential 404 `not_driver`.

## Only for this machine's browser, and guarded against other websites

The interface listens only on 127.0.0.1. That is not enough: **any website** open in the user's browser can send requests to 127.0.0.1, and so can every other account of the same computer. So:

- Every request to `/api/` and `/v1/`, reads as well, must carry the **local token**. (The export's link has it in the address, and the batch API takes the entry's key.) Nothing the host serves holds it: it is in `secrets/page-token.json` next to the settings file, which only the owner can read (permissions 600). `fjotur open`, the icon and the installer write a small page into the same folder, also for the owner only, and have the browser open that file; it goes on to `http://127.0.0.1:47315/#token=…`. A browser sends the part after `#` to no server, the page takes it out of the address at once and keeps it in that browser, and the program that opens the browser is given only the file's name. `fjotur open --no-browser` prints the whole address, to paste.
- The token stays the same while the host, or the computer, starts again. It is made anew at the first start of 1.11.2 or later, and where the page's port was another program's for 30 seconds or more; open the page again then. **What this does not cover:** while Fjotur is not running, another account can listen on its port, and a browser that opens the page's address then hands that program the token.
- The host checks that `Host` is `127.0.0.1:<port>` or `localhost:<port>` (against DNS rebinding), and, for every request that carries the token, also checks that `Origin` is itself.
- Responses do not add headers that allow cross-origin access.
- **The batches' token** (2026-12-15): on the driver, the host also writes a second token at every start, into `secrets/batches-token.json` next to the settings file (`{"token", "port"}`, permissions 600), for a program on this machine that hands in batches for several people. It opens only `/api/batches…` and `/api/plans…`, and reads `/api/models`, `/api/pool` and `/api/status`: not the key, the entry, asks, settings, invites or leaving the pool. Within them it cannot delete a batch (deleting is the owner's). The token changes at every start of the host: a program that is refused with `bad_token` reads the file again. Every request it makes names who it is for in `X-Fjotur-Caller` (1 to 40 letters, digits, `-` or `_`), and the host keeps those batches under `local:<name>`, apart from the owner's own and from every machine of the pool, so the program cannot read the owner's batches or pass for a machine. A download link (`?token=`) still takes the page's token only. Machines that do not drive the pool have no batches' token, and the file is removed there.

## Read

| Interface | Returns | Used on which page |
| --- | --- | --- |
| `GET /api/status` | This machine's `status.json` (as is), including `role` (`owner` or `supplier`, only for display; whether something is blocked is decided by the driver); on the driver there is also `pool_network` (`home network` or `tailnet`, the kind of network the pool's machines connect in over) | Local settings, and this machine's state at the top right of every page |
| `GET /api/pool` | The driver's `pool.json` (including `machines`), plus `driver` (the driver's name). On a member (with role `owner`) it returns the same copy the driver handed over, plus `via` and `age_s`, and adds `"stale": true` if it has not been updated for over 45 seconds; if it never got one, it returns 404 `driver_unreachable`; if the role may not see it, 403 `not_allowed`. | Overview, models, add a device |
| `GET /api/catalog` | `models/catalog.json` (as is) | Models (working out "which ones fit") |
| `GET /api/models` (2026-12-16) | The models the pool serves and how loaded each is, `{"models": [{"id", "state"}]}`; part of the batch contract (below) | A program handing in batches |
| `GET /api/endpoint` (with the token, because it returns the key) | `{"url": "...", "key": "..."}`, the front's way in and its key | API access |

Each machine in `machines` gains `role`: the role the driver gives it from its own list (not what that machine says about itself). A `supplier` machine (one lent in by someone else) is never scheduled for any work that contains the content of a question (a model's main line, helpers, command jobs); its units stay waiting, and `waiting_for` says why; the web page says on that machine's card "lending, but does not handle your content". This is a core privacy rule, and no setting can loosen it.

**Versions (2026-12-09):** each machine in `machines` gains `version` (the fjotur version that machine runs, for example `"1.5.0"`) and `wire_versions` (the protocol versions that machine speaks, `[oldest, newest]`), reported by that machine's host itself; the top level of `pool.json` also has the driver's own `version` and `wire_versions`. The `wire` each machine already had is something else: the one protocol version (a number) that machine's host agreed with the driver to use. The version is taken from the `pyproject.toml` next to the code that is running (a deployed copy may have an old install next to it, whose version is not accurate); only an installed package uses the package's version. The web page compares each machine's with the driver's, and if they differ it says which machine at the top of the overview; old hosts not yet updated do not report these two fields, and also count as different (version unknown). Deployments under development all have the version in `pyproject.toml`, so differences show only between released versions. When two machines' `wire_versions` ranges do not overlap, they cannot connect at all (`wire.py` says which one to update); when they overlap and only the versions differ, they can still be used together.

**How it connects:** `status.json` and each machine in `machines` gain an optional `network`: `{"kind": "wired" | "wifi", "round_trip_ms": 9.4}`. `kind` is whether the network interface this machine uses to reach the pool is wired or Wi-Fi: the host looks at which interface the route to the pool's address takes (macOS uses `route` and `networksetup`, Windows uses `Find-NetRoute` and `Get-NetAdapter`, Linux uses `ip route` and `/sys/class/net`); when it goes through a tunnel such as a VPN, or a local address, it looks at the outward route instead, that is, the interface the tunnel itself uses; it looks every 5 minutes, and if it cannot tell, it gives no `network`. `round_trip_ms` is the round-trip time the driver measured when that machine's devices joined (the shortest of that machine's devices), added into `machines` by the driver; that machine's `status.json` reads the same number from the pool view it keeps, and the driver itself has none. The machine card in the overview says "Wired" or "Wi-Fi · round trip 9 ms"; when the running model is split over two or more machines and one of them is on Wi-Fi, a line under the title adds "pc is on Wi-Fi; a network cable would be faster". When it is on one machine only, this is not mentioned, because then nothing has to cross the network. When the field is missing, the screen says nothing.

**Display names and each unit's hardware (2026-12-09):** each machine in `machines` gains an optional `display_name`: a name someone gave this machine (1 to 40 characters, left out if none was given); the web page shows it when there is one, otherwise the machine's own name. The machine's own name (the key in `machines`, the first half of unit names) does not change, and credentials, membership and records keep using it. In each machine's `units`, each unit gains `kind` (`nvidia`, `mac`, `cpu`) and `model` (the model string the system reports, as is, for example `"NVIDIA GeForce RTX 4070 Ti"`, `"Apple M4"`, or the processor's model); left out if it cannot be told. With two or more cards, each card is its own unit (`card0`, `card1`…), each with its own model; with only one, the unit is still called `card`. The web page shows the model, not the unit name; whether to shorten the model (for example to just RTX 4070 Ti) is up to the web page.

**What a unit is lent for (2026-12-10):** each unit in `units`, and each item in `lent` of the local `status`, gains `does`: `commands` is a unit lent to command jobs (`engine = "program"` in the settings), `model` is a unit lent to model layers. The two kinds of units may use the same processor (for example the PC's `pc.cpu` and `pc.programs` both report `kind: cpu` and the same model); the web page tells them apart by `does`, and does not number them as two processors. `lendable` says how much this machine's hardware can lend, regardless of use, so it has no such field. When the host's version is older than this, there is no `does`. A unit lent only in certain hours (since 2026-12-16) also has `hours` (the window, such as `"22:00-07:00"`), `open` (whether it is lent now), `closes_at` (null while it is not lent) and `opens_at`, both in seconds since the epoch; see [host.md](host.md).

**The driver is in `machines` too, and command jobs are units as well (2026-12-10):** the driver of a pool made before drivers had a credential of their own (`fjotur pool create` gives it one now) does not report through the meeting point the way other machines do, so `pool.machines` used to leave it out. Now the driver's host writes its own report into `status.json`, and the front hands it to the meeting point, so the driver also appears in `machines`, with `os`, `version`, `hardware` and `units`, `role` `owner`, and `display_name` if someone named it, also when other machines lend no units. The driver's `units` hold only the units it lends, not the front, the meeting point or the command job service itself. The `[commands]` in the driver's settings (it runs command jobs itself, lending `threads` and `memory_gib`) is reported as the unit `<driver>.commands`, `does: commands`, with the processor's `kind`/`model`, and `memory_bytes` is the amount lent; `lent` in status has this item too. Its use is the same as other machines' program units, except that the driver's own command job service runs it, so it also has `callers` (who may send command jobs), which is not in the unit. Renaming: on the driver's own page, any machine in the pool can be renamed, the driver included; on other machines' pages, a role that can see the pool can also rename the driver.

**What is lent at most, and what a running model takes (2026-12-22):** `GET /api/pool` gains `lent_most`: `{"bytes": 56908316672, "from": 1798020000.0, "until": 1798041600.0}`, the most the machines lend to models together at any time in the 24 hours ahead, by the hours their units give, and when that first begins and ends (seconds since the epoch). `from` is null where it is so already, `until` where it stays so all day. A unit held only because its owner is using the machine is counted; a machine that has not reported for 45 seconds or is paused, a `supplier`'s, and units for command jobs are not. It is null where nothing is lent, and absent before the front has said which machines there are. It is a sum: whether a model fits is still what the layout says. Each model in `models` has `holds`, by device: `planned_gib`, the weights placed there and what its conversations may remember at the length served, and `loaded_gib`, what is loaded there now (with `room_gib`, the most the device says it can hold now, where it says so); the `planned_gib` of its devices added up is what a running model takes. Neither changes its meaning.

The web page reads again every 2 seconds (TanStack Query); a machine whose `reported_at` is more than 45 seconds old is marked "last known". If it needs to be more immediate later, a `GET /api/events` (Server-Sent Events) is added; it is not needed in the first version.

## Write (all with the local token)

| Interface | Content | Matching command |
| --- | --- | --- |
| `POST /api/pause`, `POST /api/resume` | None | `fjotur pause`, `fjotur resume` |
| `PUT /api/lend` | `{"units": {"<unit>": {"memory_gib": 48, "threads": "8"}}}` | `fjotur lend` |
| `PUT /api/yield` | `{"full_screen": true, "on_battery": true, "input": false, "active_seconds": 60, "away_minutes": 10, "keep_free_gib": 8, "lend_at_most_gib": null, "short_of_memory": "by_busy"}` (send only what changes) | `[yield]` in the settings file |
| `POST /api/invite` | `{"name": "macbook"}` → `{"invite": "fj1.…", "join": "fjotur join fj1.…", "expires_at": <Unix seconds>, "role": "owner", "sees_content": true}`; `invite` is the invite alone, to paste where `fjotur join` asks for it, and `join` the whole command; when `sees_content` is false (`supplier`), the web page points out that machine will not make the pool faster | `fjotur invite` |
| `POST /api/models/<model name>/download`, `DELETE /api/models/<model name>` | None | Models download automatically |
| `POST /api/endpoint/key` | None → a new `{"url", "key"}`; the old one stops working at once | `fjotur endpoint --new-key` |
| `POST /api/leave` | Not built: returns 501 `not_built`; use `fjotur leave` in a terminal | `fjotur leave` |
| `PUT /api/machines/<the machine's own name>` | `{"display_name": "Study Mac"}` → `{"machine": "mbp", "display_name": "Study Mac"}`; sending an empty string removes it, returns `"display_name": null`, and goes back to showing the machine's own name | None |

Writes done only on the driver (invites, models, replacing the key) and `GET /api/endpoint` return 409 `not_driver` on a member, with `"driver": "<driver's name>"` added to the body, and the web page says "this has to be done on <driver>". `POST /api/invite` may carry `"role"` (default `owner`).

Renaming can be done on both the driver and members: on a member, the host asks the pool's meeting point with its own credentials, and on the driver, the host records the name itself. Both end in `names.json` in the pool's member folder, and the change shows up in `pool.json` at once. Every machine can change its own name; a machine with role `owner` can also rename others, while one with role `supplier` can only rename itself. Error codes: `bad_request` (wrong content, over 40 characters, containing control characters such as line breaks), `refused` (403, for example renaming another machine when the role does not allow it, or no such machine in the pool), `unreachable` (502, the driver could not be reached, nothing was changed), `not_member` (409, this machine is not in any pool).

**How much is lent follows the machine's situation (2026-12-11):** `[yield]` has three more items, which take effect at once when changed, with no restart. `keep_free_gib` is how many GiB at least are kept for the owner; `null` means this machine's default, which is one fifth of the total memory, at least 4 GiB. `lend_at_most_gib` is the most that models and command jobs together may borrow; `null` means no limit. `short_of_memory` decides who gives way first when there is not enough room, with three values: `by_busy` (default, depends on whether the model is busy: while the model is answering, command jobs stop first; while it is idle, the model hands over first), `stop_commands` (command jobs stop first), `move_model` (the model hands over first). The wording for these on the web page is in product.md "How much is lent follows the machine's situation".

`yield.memory` in status reports the current situation: `keep_free_gib` (the setting, null if not set), `keep_free_default_gib` (this machine's default), `lend_at_most_gib`, `short_of_memory`, `total_gib`, `available_gib` (the available memory, file cache included; under a limit, no more than the limit leaves), `limit_gib` (Linux: the most the container or the service Fjotur runs in may have; null where nothing limits it), `pressure` (the system pressure on macOS and Linux: `normal`, `warn`, `critical`; null on Windows), `models_gib` (the amount lent to model units; it stays reserved while handed over too, so command jobs do not take its place), `room_gib` (how much more command jobs can use now), `taking_jobs` (whether new command jobs are accepted), `short` (why there is not enough room; null as soon as the room comes back, but `taking_jobs` turns true again only after the room has held for 30 seconds; it is a code plus numbers: `{"code": "pressure", "level": "warn"|"critical"}` the system says pressure is high, `{"code": "commit", "left_gib": 1.5}` the memory that can still be committed to programs is nearly used up (Windows), `{"code": "below_keep", "short_gib": 3.8}` how much less than what is kept for the owner, `{"code": "limit", "short_gib": 0.6, "limit_gib": 6.0}` how much too little is left under that limit), `stepped_aside` (model units handed over because of memory: how many seconds so far, and how many more before they can come back), `last` (what was done most recently, also as codes: `stepped_aside`, `came_back` and `opened` (a unit whose hours have begun, waiting for room) carry `units`, `stopped_jobs` carries `jobs`, `nothing_left`; plus `ago_s`, how many seconds ago). When a model unit has handed over because of memory, while the owner has not made this machine step aside, `yielding` is `{"held": true, "for": "memory"}`, and the web page and the menu bar show it as `heldFor.memory`. When the host cannot read memory, `yield.memory` is null.

Command jobs no longer need a fixed amount: `memory_gib` in `[commands]` and in program units can both be left out; then jobs are taken according to the room at the moment, and the `memory_bytes` reported by the unit in `lent` and pool.json is the current room (in whole GiB). When written, it is their upper limit, and old settings work as before.

A unit with `does: commands` gains `jobs` (2026-12-14): `{"running": 1, "queued": 6, "memory_bytes": 9126805504}`. `running` is the number of command jobs running on this machine now; `queued` is those queued and not started yet (every caller's together); `memory_bytes` is what the running jobs actually hold now, measured as the peaks in a job's record are (the process group's phys_footprint summed on a Mac, RSS summed elsewhere). The command job service says it every 5 seconds; while the service is not running, or before it has said it, the item is not there. The page uses it to tell that a machine is running command jobs, not idle.

**`GET /api/jobs` (2026-12-14): this machine's command jobs.** Only on this machine's own page (127.0.0.1), for its owner. It returns `{"jobs": [...], "room": {...}}`. `jobs` holds every caller's running and queued jobs, the running first and the queued in the order they start in, each with `job`, `caller`, `key`, `state`, the `memory_gib` and `threads` asked, `held_gib` (what a running one held at its last 30-second point), `started`, `waiting` (why a queued one waits), `place` (which a queued one starts as, 1 being next), and `start_by`. `start_by` is when it starts at the latest if nothing but the jobs on this machine keep it waiting and those ahead of it run one after another for their whole `max_minutes`. It is a bound, not a forecast: jobs often end sooner, while memory other programs hold may keep it waiting longer. `room` is how much memory command jobs may have (`now_gib`, `usual_gib`, `most_gib`, explained under `room` in job-contract); null before the job service has said it.

How it works: about once a second the host works out the room as "available − what the owner keeps − the part of the model units not yet used". The available amount on macOS follows Activity Monitor's way of counting: total memory minus the programs' own memory (not counting purgeable), wired and compressed; the system's own available ratio (`kern.memorystatus_level`) was measured and is not accurate: taking 8 GiB away on the 64 GiB mini, it still stayed at 91%. Windows uses Task Manager's "Available", Linux uses MemAvailable. Where Linux limits the memory of the group the host runs in (a container's `--memory`, a systemd service's `MemoryMax` or `MemoryHigh`, on it or on any group above it), the room is also no more than "what the limit leaves − the part of the model units not yet used", file cache counted as left; what the owner keeps is taken from the whole machine only, not from the limit too, and the margin under the limit is a twentieth of the limit. With less than a fortieth of the limit left it counts as not enough whatever is promised, and with less than a hundredth (or a tenth of the limit too little for what is promised) everything steps aside after two looks; so it does where something else fills the limit fast enough to have it full within 5 seconds (command jobs taking the room they were told of are not something else). The host looks every second or two, so something taking a gibibyte a second can still fill the limit first, and the system then ends a program of the group. Model weights are mapped in from files: macOS and Linux count mapped weights as available file cache, so the part of a model not yet used is "the amount lent − this process's own memory"; Windows does not count mapped pages in use as available, so it is "the amount lent − everything the process has in memory". When the model is stopped (handed over, or the owner is using the machine), the whole amount stays reserved. A little more margin is kept (one twentieth of total memory, at least 2 GiB), and only what is left goes to command jobs; before each job starts, the amount the running jobs may still grow is also subtracted. As soon as there is not enough room (or the system says pressure has reached warn, or on Windows less than 2 GiB of committable memory is left), no new jobs are taken; if it lasts 6 seconds or more, then in the order of `short_of_memory`, the job on this machine that started last and is holding memory is stopped (put back in the queue, not counted toward its failures), or the model hands over. After each one stops, it waits until it has really ended, then looks again after 20 seconds, before deciding the next step. When the system says pressure has reached critical, everything steps aside at once. After the model hands over, it comes back after at least 10 minutes, and only when its room has been there for 2 minutes in a row. After room comes back, it has to be enough for 30 seconds in a row before jobs are taken again.

Errors always return `{"error": "<one sentence in English>", "code": "<fixed code>"}`; the web page shows the message in four languages by code, and the English sentence is shown only when there is no matching code.

## Model loading and idling

The design is in [idle.md](idle.md). `models.<model>.warmth` in `pool.json`:

```json
{"state": "warm", "idle_after_s": 900, "cold_at": 1764652000.0}
```

- `state`: `cold` (placed, not loaded), `warming` (loading), `warm` (loaded). When the driver is an old version there is no `warmth`; treat it as `warm`.
- `models.<model>.working` (beside `warmth`, not in it): whether a request is being answered right now (`true`/`false`). The web page marks those devices "computing", with the cells in the accent color, only when it is `true`; loaded but not answering is "loaded". When the host does not give this field, treat it as `false`.
- `idle_after_s`: how long after the last request it is let go; `cold_at`: when `warm`, the time it is expected to be let go (Unix seconds).
- When `warming`, there are also `devices` and `eta_s`: `devices.<unit>` is `{"done": bytes already in memory, "total": all the bytes, "ready": whether it has finished loading}`; when that machine is an old version that does not report progress, `done` and `total` are `null` (showing "loading" without a percentage), also once it is ready, so whether a machine has finished is read from `ready`; where the sizes are known, `done` then equals `total`. `eta_s` is the estimated seconds left (set by the slowest machine), and `null` if one machine does not report. Progress is updated every half second, and `pool.json` is written at every round of the front's look, so what the web page sees lags by a second or two.
- `models.<model>.measuring` (also beside `warmth`): the first time the pool starts, before it opens to requests, the front measures the devices that came (first the time of each layer, then several running at once), which takes several minutes; during that time it is `{"since": Unix seconds when measuring started, "step": "layers" or "together", "eta_s": null}`, the other fields are not the current state, and the front's port is not open yet. The "together" step starts from 4 at once and stops when each one's time per word goes over the budget (50 milliseconds by default), so slow devices are measured quickly. Once measured and serving, it is `null`; devices that come while it is already serving are measured too, but that does not count as `measuring`. `eta_s` is always `null` for now. Each time the host starts the front, it first deletes the `pool.json` the previous front left, so for the few seconds before measuring, `GET /api/pool` has only `age_s: null`.
- The `metrics` of a question's answer gains `load_ms`: the milliseconds this question waited for the model to load (null if it didn't wait); `first_token_ms` starts counting only once the model is ready.

`PUT /api/idle` (with the local token, only on the driver): body `{"minutes": 5}` (0 to 1440; 0 = let go as soon as it has answered), returns `{"idle_minutes": 5, "restarting": true}`. It is written into `[front] idle_minutes` in the settings, and the host restarts so the front uses the new value (for about ten-odd seconds the web page briefly cannot reach the front). Not a number, or out of range, returns 400 `bad_request`; not the driver returns 409 `not_driver`.

`PUT /api/context` (with the local token, only on the driver): body `{"model": "Qwen/Qwen3.5-4B", "tokens": 32768}`, the positions one request to that model may fill, the prompt and the answer together: one of 2048, 4096, 8192, 16384, 32768, 65536, 131072. Returns `{"model": …, "tokens": 32768, "restarting": false}`. It is written into `[front] args` as `--context-of MODEL=TOKENS` and told to the running front, which lays that model out again without restarting and without loading anything again; only when there is no front to tell does the host restart (`"restarting": true`). Whether it took is in the pool's view: each model there has `context`, what it is served for now, and `contexts`, for each of 8192 to 131072 whether it would fit on the devices here now (`{"fits": true, "seats": 2, "kept": 4, "devices": [...]}`, `kept` being how many answered conversations would be remembered, or `{"fits": false, "why": "..."}`, with `missing` where placement works out what would make it fit, and `file_positions` where the model's file is what is too short: the most positions it holds). A context that does not fit is refused by the front, which keeps the one before. Since 2026-12-16 each model also has `context_asked`, the context chosen, and `context_back_at`: where `context` is less than that because a machine lent only in its hours is closed or closes within ten minutes, the time it is served for `context_asked` again (seconds since the epoch), else null; a request longer than `context` meanwhile is refused at once with that time. A model not served returns 404 `unknown_model`; another number returns 400 `bad_request`; not the driver returns 409 `not_driver`.

## Switching the model the pool serves (since 2026-12-20; `code` and `missing` in `serve_change` come after 1.10.1)

`PUT /api/serve` (with the local token, only on the driver): body `{"model": "Qwen/Qwen3.8-27B"}`, a name the catalog of this version has (`GET /api/catalog`). The pool then serves that model only, in place of the one or ones it serves now; serving two at once is not offered here. It is served for the length the owner chose for it, else the one the catalog gives it (its `context`). The host checks first and changes nothing when a check fails, the model served now going on as it was:

| Refused with | Status | When, and what the body adds |
| --- | --- | --- |
| `unknown_model` | 404 | This version's catalog has no such model. `available`: the names it has |
| `busy` | 409 | A request is being answered or a batch is running or queued. `requests`: how many of the models served are answering now; `batches`: the ids of the batches running or queued; try again once they end |
| `not_downloaded` | 409 | The driver lends a unit and has not downloaded the model's file yet. `download`: `POST /api/models/<name>/download`, then try again once it is downloaded; other machines download it themselves after the switch, as they do now |
| `does_not_fit` | 409 | What the pool's machines lend now cannot hold the model. `needs_gib`: the model's weights over the nine tenths of a unit that placement fills, as `/api/catalog` weighs a model for one machine; `lent_gib`: what the units here lend together; `short_gib`: the difference. It is weighed from the catalog's sizes, before the model is loaded, so a model that passes may still not be laid out: see `went_back` below |
| `not_driver` | 409 | This machine is not the driver; `driver`: the driver's name |

Accepted, it returns 202 `{"model": "Qwen/Qwen3.8-27B", "was": "Qwen/Qwen4-35B-A3B", "restarting": true}`. The host writes the model into the settings' `[front]` (`model` and `layers`; a `--context-of` the owner chose for another model stays, for when it is served again) and starts the front again; for the minutes the model takes to load, the chat has no model, as when the host starts. A model already the only one served returns 200 `{"model": …, "was": …, "restarting": false}` and changes nothing.

How it goes is in `GET /api/status`, as `serve_change`, until the next switch:

```json
{"to": "Qwen/Qwen3.8-27B", "from": "Qwen/Qwen4-35B-A3B", "state": "loading", "at": 1766190000.0, "why": null, "code": null, "missing": null}
```

- `state`: `loading` (the front was started for the new model), `served` (it laid the model out and is open to requests), or `went_back` (it could not: the host wrote the model before back and started the front again for it; `why` says what the front said, such as "does not fit however it is cut", in English, as the front writes it; where memory is short, how much more would have to be lent, and on which device, comes first, and `missing` has the same in bytes, as a model in the pool's view has it, else null. `code` is the kind of reason: `no_room`, where `missing` says how much; `cannot`, the front could not serve it, for what `why` says; `timeout`, not laid out within 30 minutes; `starts`, the host started too often). The host goes back when the front has said for 5 minutes that it cannot serve the model with no layout since (a layout tried before every machine has come back may fail and then stand), or has not laid it out within 30 minutes, or the host itself has started three times more while it loads.
- A model the owner chose no context for is served for the catalog's `context` (after 1.10.1); where the devices do not hold that, for the longest shorter one they do (host.md).

## The machine catalog report

`POST /api/catalog/report` (with the local token, body `{}`): runs one standard test on the pool and returns the report to share. The command line `fjotur catalog` does the same thing and prints the same JSON. It takes as long as one question (a few seconds for 1.5B, about a minute for 14B on a processor); the request comes back only when the test has finished, and the web page shows it as in progress while it waits. Nothing is sent anywhere; sharing is done by the user pasting it into GitHub.

The standard test: among the models the pool serves now, it tests `Qwen/Qwen2.5-14B-Instruct` if it is there, otherwise `Qwen/Qwen2.5-1.5B-Instruct`; a fixed English prompt, temperature 0 (the whole-number engine writes the same text on every vendor's hardware, so everyone's answer hash should be the same), writing at most 256 tokens. Devices step aside as usual while it runs.

```json
{
  "format": 1,
  "fjotur": "1.2.0",
  "test": {"model": "Qwen/Qwen2.5-14B-Instruct", "revision": "3680d0ca4103", "temperature": 0, "max_tokens": 256,
           "prompt_sha256": "…"},
  "machines": 2,
  "devices": [
    {"device": 1, "kind": "mac", "model": "Apple M4 Pro", "memory_gb": 64, "threads": 14, "os": "macOS 26", "layers": [1, 30], "helper": false},
    {"device": 2, "kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti", "memory_gb": 12, "os": "Windows 11", "layers": [31, 48], "helper": false},
    {"device": 3, "kind": "cpu", "model": "12th Gen Intel(R) Core(TM) i7-12700K", "memory_gb": 32, "threads": 20, "os": "Windows 11", "layers": null, "helper": true}
  ],
  "speed": {"read_tokens_per_s": 100.0, "write_tokens_per_s": 25.0, "input_tokens": 40, "output_tokens": 256},
  "answer_sha256": "…"
}
```

- `devices`: the devices that took part in this test, numbered in the order of the main line (`layers` is which layer to which layer it computes), with helpers (`helper: true`) after them. **Only numbers, no names**: device and machine names often carry people's names, so they are left out. `kind` is `mac`, `nvidia` or `cpu`; `model`, `memory_gb` and `os` are `null` when that machine's host is older than 1.3.
- `speed`: reading the prompt and writing are counted separately (read = the prompt's tokens ÷ the time before the first word comes out; write = each word after that).
- `answer_sha256`: the sha256 of the answer's text; the text itself is not in the report. With temperature 0, the same whole-number model file and the same engine version, it is the same on Macs, NVIDIA cards, x86 processors and phones (measured), so when the catalog compares hashes it must also compare `test.revision` (the first 12 characters of the whole-number model file's sha256; the tokenizer is pinned together with the model) and `fjotur` (the version, engine included).
- The report is made only from the fields above, with no machine names, IPs, Tailscale, keys, paths, or anything that was asked (guarded by tests).

On failure it returns `{"error", "code", "next"}` in the usual error format:

| `code` | HTTP | Meaning |
| --- | --- | --- |
| `no_standard_model` | 409 | The pool serves neither 14B nor 1.5B; `next` says which to add |
| `yielded` | 409 | A device stepped aside for its owner or left during the test; no half set of numbers is sent, and `next` says to run it again later |
| `timeout` | 504 | Not finished after 15 minutes |
| `failed` | 500 | The test ended failed or did not finish; `next` says to run it again |
| `not_allowed`, `not_driver` | 403, 409 | This machine's role may not ask models |

## Usage statistics

The first time the web page is opened, it asks whether to share usage statistics, and nothing is sent before an answer; when what is collected changes, `version` goes up by one and the web page asks again.

| Interface | Content |
| --- | --- |
| `GET /api/usage` | `{"version": 1, "choice": "unasked" \| "share" \| "no", "chosen_version": 1 \| null, "preview": [<report>], "sent": [{"at": <Unix seconds>, "report": <report>}]}` |
| `PUT /api/usage` (with the token) | `{"choice": "share" \| "no", "version": <the version the web page showed>}` → same as above |

- `<report>` is `{"topic": "pool" | "use" | "models" | "problems", "body": {…}}`, and each of the four tells only one thing: `pool` is how many machines (`"1"` or `"2+"`) and rough machine categories, `use` is the range of how long it has been used and how much this week, `models` is one model from the public list and its speed range, `problems` is the version, the kind of operating system, and the kinds and counts of errors. No machine names, numbers, network addresses or any content. `preview` is made by the host and is what this machine will actually send this week; the web page shows it as is, so what is seen on the web page is what will be sent. `sent` is what was sent recently, newest first.
- The choice is kept on the host (one per install, not one per browser), along with `chosen_version`; if `choice` is not `share`, or `chosen_version` is not the current `version`, nothing is sent.
- If the `version` a `PUT` carries is not the current version, it returns 409 `stale_version`, and the web page reads again and then asks.
- When the host has no receiving service (no `usage_to` was given when the host started, which is the case for all of this version), `GET` and `PUT /api/usage` both return 404 `not_found` like any unknown path, and the web page does not ask; `usage.json` still records the choice and this week's counts. `usage_to` is given only once the receiving service, the privacy notice and the administrator's master switch are done.

## My record

What the pool itself has done: levels, collection, badges, timeline (the rules are in the product document "the first version of the personal edition", which is not public). The record is kept by the driver, in the driver's host state (one per install), and **only grows**: a machine leaving, a model being deleted, the host restarting, none of these makes any item smaller. The first time a version with the record starts, it fills in what is already known from the current pool (machines that have connected; `since` uses the time the state folder was created). The rules for levels and badges are worked out only in the host, and the web page draws them as is.

`GET /api/record`:

```json
{
  "since": 1763424000,
  "level": {"level": 6, "reached": 9, "from": 9, "next": 10},
  "kinds": {"mac": 2, "nvidia": 1, "cpu": 1},
  "badges": [{"id": "combined", "at": 1763600000}, {"id": "mac_nvidia", "at": 1764300000}],
  "events": [
    {"at": 1763424000, "code": "installed"},
    {"at": 1763600000, "code": "machine_joined", "kind": "mac"},
    {"at": 1763600000, "code": "model_first", "model": "Qwen/Qwen2.5-14B-Instruct", "machines": 2},
    {"at": 1764750000, "code": "badge", "badge": "big_model", "model": "Qwen/Qwen3.5-122B-A10B", "machines": 3, "write_per_s": 9.1}
  ],
  "tokens_written": 312000
}
```

- `level`: `reached` is the number of milestones reached, `from` is the number this level needs, `next` is the number the next level needs, `null` at the highest level.
- `kinds`: how many machines of each kind (`mac`, `nvidia`, `cpu`) have connected; a machine with both a card and a processor counts once for each.
- `badges`: only those earned, in the order they were earned; `at` is when it was earned.
- `events`: oldest first, each one a code plus its values, which the web page translates into four languages. `installed`; `machine_joined` (`kind`; for a machine with several kinds, the main one: `nvidia`, then `mac`, then `cpu`; the host records this only once the machine says what devices it has); `model_first` (the first time an answer was finished with this model; `machines` is how many machines worked together); `badge` (the answer that earned the badge; `million` has no `model`).
- `write_per_s`: the average tokens per second of that answer from the first word to the last, not counting the time spent reading the prompt.
- The record has **no machine names, network addresses or content that was asked**, only kinds, model names and numbers; counting "how many machines have connected" needs de-duplication, so the host stores a salted hash of the names; the salt is made at random for each install and is not returned by the interface. It is stored and sent separately from usage statistics (nothing is sent now), and the two share no fields.
- On a member it returns 409 `not_driver`, with `driver` in the body; `supplier` returns 403 `not_allowed`; a host that does not keep the record yet returns 404 `not_found` like any unknown path, and the web page does not show "Record".

## Thinking and prompt reading in chat

Models that think first (for example the Qwen3 series, gpt-oss) write the thinking words first, then the answer. The chat page folds the thinking away, and once the answer starts it collapses into "thought for N seconds"; while the model reads the prompt there are no words on screen, so it shows how far the reading has got.

- **Thinking words are sent separately (done).** In streaming, thinking words go in `choices[0].delta.reasoning_content`, and the answer stays in `content` as before (the OpenAI-compatible interfaces of DeepSeek, vLLM and llama.cpp all send it this way); a non-streaming reply puts it in `message.reasoning_content`, and leaves the field out when there was no thinking. The host recognizes from the model's tokenizer how it marks thinking: the Qwen3 and DeepSeek kind use `<think>` and `</think>` (also when the template itself opened the tag), gpt-oss uses harmony's channels (`analysis` is thinking, `final` is the answer), and Gemma 4 opens a channel with `<|channel>`, names it on that line (`thought`) and closes it with `<channel|>` (the name is part of the marker; no Gemma 4 is in the model list yet). Neither the markers nor the channel tokens are sent out; only the model's own single token is recognized, so a `</think>` written out as text in the answer is still the answer. The answer is sent exactly as the model wrote it, so the blank line after `</think>` is also at the start of `content` (vLLM does the same). `usage.completion_tokens` includes the thinking words; how many of them were thinking (not counting markers) is in `usage.completion_tokens_details.reasoning_tokens`, as with OpenAI, left out when there was no thinking (added 2026-12-06). How many words of the prompt were continued from a beginning the front kept, without being read again, is in `usage.prompt_tokens_details.cached_tokens` (the front keeps answered conversations by default, as many as fit beside the model, up to 4, and `--keep` sets how many; left out when it is 0; added 2026-12-06). An assistant message may carry the `reasoning_content` the entry gave, and when the model's format can read it, it is put back into the conversation as is (accepted from 2026-12-06).
- **Prompt reading progress (done).** Before any word has been written, each time the host finishes reading a section it sends a chunk `{"choices": [], "reading": {"done": 2000, "total": 4022}}` (in positions, carrying `id`, `model` and `object` like other chunks); `choices` is empty, so ordinary OpenAI clients skip it. Once reading is done and writing begins, no more are sent. The opening chunk of the stream with `role` also waits until the first word, so while the prompt is read there is only `reading` (no `choices`); tools that time the first word by "the first piece with choices" (for example vLLM's benchmark) still measure the real first word. A section is 512 positions (the front's `--read-in`), so a prompt of no more than 512 gets no chunk at all; the first chunk comes only when the first section has been read, with no 0 sent first, and once the last section is read it goes straight to writing, without sending a separate chunk where `done` equals `total`. It reads in sections only when the engine of every device on the main line writes exactly the same words reading in sections as reading in one pass (whole-number engines); when there is a floating point engine on the main line (MLX, PyTorch, phones), it reads in one pass and sends no progress. For work that continues the previous conversation, the part already kept counts in `done`. Work handed to helpers to write, or written by guessing ahead, sends no progress.
- **Thinking can be turned off (done).** When a request carries `chat_template_kwargs: {"enable_thinking": false}`, the model does not think first (vLLM and SGLang use the same field); without it, the model's own default is followed. This field accepts only `enable_thinking`, whose value must be true or false; other keys return 400. Asking a model for what it cannot do also returns 400: telling a model that always thinks not to think, or telling a model that does not think to think; telling a model that does not think not to think answers as usual. Models in `/api/pool` are marked `thinking`: `"optional"` means it can be turned off (the template gives the model different words when thinking is off), `"always"` means it cannot be turned off (for example gpt-oss), and no mark means the model does not think. The web page shows the switch only for `"optional"`.
- **How hard to think can be said (done).** A request may carry `reasoning_effort` (OpenAI's field), one of the words the model's own chat template takes; without it, the template's default is followed. Models in `/api/pool` list them in `efforts`, least first (Muse Glimmer 1.5: `low`, `medium`, `high`, `xhigh`); a model with no `efforts` is not asked this way. Any other word, or a model that takes none, returns 400.
- The "first word" in the chat record is counted from the first thinking word, the same way vLLM measures time to first word; so for a model that thinks, the first word comes as fast as without thinking, while the first word of the answer waits until the thinking is written.

## Asks the host keeps (`/api/asks`)

A question asked here goes on in the driver's host after whoever asked has gone, and its answer is kept to be fetched later. The MCP server asks this way ([mcp.md](mcp.md)), and so does the chat page of a member. All five requests carry the local token (`X-Fjotur-Token`); `X-Fjotur-Caller` says who is asking (1 to 64 letters, digits, `.`, `_` or `-`; `owner` when left out), and each caller sees only its own asks. On a member they are handed to the driver over the meeting point and answer the same. Records are kept 7 days, older ones being deleted when the host starts.

| Interface | Content |
| --- | --- |
| `POST /api/asks` | `{"model", "messages"}`, or `prompt` (one question as text) in place of `messages`; optional: `system`, `temperature` (default 0), `max_tokens` (default 1024), `seed`, `thinking` (true or false), `top_k`, `top_p`, `presence_penalty`, `frequency_penalty`, `kind` (`interactive`, the default, or `batch`). Any other key is refused. → `{"job_id": "ask-…", "state": "queued"}`, at once |
| `GET /api/asks` | `{"jobs": [{"job_id", "state", "created_at", "model"}]}`, newest first; `?state=` gives only those in that state |
| `GET /api/asks/<id>` | `{"job_id", "state", "chars", "thinking_chars", "created_at", "error"}`, and `written_tokens` once tokens have been written. `?wait=` waits up to that many seconds (60 at most) for the state to change. `from_char` and `from_thought` add `text` and `thinking`, what was written from that character on, and end the wait as soon as there is more |
| `GET /api/asks/<id>/result` | The answer, in the shape `ask_model` gives (mcp.md) |
| `DELETE /api/asks/<id>` | Cancels it, and gives the same as `GET /api/asks/<id>`; what was written is kept, and `result` still gives it |

- `state`: `queued`, `running`, `done`, `failed`, `cancelled`, or `lost` (the host started again while it ran). `error` is null, or `{"code", "message"}` for one that failed or was lost.
- Errors: 400 `bad_request`; 403 `not_allowed` (this machine's role may not ask); 404 `unknown_model` (on the driver with `available`) and `not_found` (no such ask of this caller's); 409 `not_finished` (`result` before the end) and `not_driver` (this machine has no way to the driver); 503 `driver_unreachable`; 500 `failed`. `result` of an ask that failed returns the reason it failed for; when that was a pool with no room for it, it is 503 `busy`, with `retry_after` in the body and the header `Retry-After` where the front said how many seconds to wait.

## Anthropic's Messages format

The front's LLM entry also accepts Anthropic's format, next to the OpenAI paths, so that tools such as Claude Code can use the pool's models as their own (the code is in `entry_anthropic.py`; how each field is handled is written in the notes at its top).

| Interface | Content |
| --- | --- |
| `POST /v1/messages` | One request; with `stream: true` it answers as an event stream (`message_start`, `content_block_start`/`_delta`/`_stop` for each block, `message_delta`, `message_stop`; on an error it always sends an `error` event), otherwise as a whole |
| `POST /v1/messages/count_tokens` | The same request (no `max_tokens` needed) → `{"input_tokens": N}`, the length the model actually reads |

- Paths: the query string (the `?beta=true` Claude Code sends) is ignored, and `/v1/v1/messages` and `/messages` without `/v1` are accepted too. A request may be at most 32 MB (`/v1/chat/completions` allows 4 MB; `/v1/responses` 32 MB), because coding tools send again every file they have read and every image they have seen on every turn.
- Key: `x-api-key: <key>` or `Authorization: Bearer <key>`.
- `model`: the name of a model the pool serves; when only one model is served, it answers to any name (Claude Code sends a Claude name).
- usage: `input_tokens` is the prompt minus the words continued from a kept beginning without being read again (that part is `cache_read_input_tokens`); `cache_creation_input_tokens` is 0; together they add up to the length of the prompt exactly once.
- Errors are returned in Anthropic's shape, `{"type": "error", "error": {"type", "message"}}`; when the prompt is longer than the context, the message is Anthropic's original wording `prompt is too long: N tokens > M maximum`; when the pool cannot take work right now, it returns 529 `overloaded_error`.
- The reply has an extra field `tools_not_run`: tools in the request that Anthropic's side would run (web search and so on) are not run here, and their names are listed.

When the client leaves partway, the front stops that work, including while it is still reading a long prompt and has not written a word. When a stream has had nothing to send for over 10 seconds, it sends an SSE comment line `: keep-alive`; when an Anthropic-format stream has waited a second without the first piece, it sends the headers and `message_start` first. How to set up the coding tools is printed by `fjotur connect <tool>` (see app.md).

## OpenAI's Responses format

The front also accepts OpenAI's Responses format, which is the only format Codex CLI speaks, and the one n8n's OpenAI Chat Model node uses by default from its version 1.3 ("Use Responses API"; the code is in `entry_responses.py`; how each field is handled is written in the notes at its top).

n8n 2.50.9 was checked against a real pool (Qwen4-35B-A3B) on 2026-12-14: an OpenAI credential with the Base URL `http://<driver>:47312/v1` and the endpoint's key, the model given by ID. A Basic LLM Chain answered through the Responses API, through Chat Completions ("Use Responses API" off) and through the Ollama Chat Model node; an AI Agent with the Calculator tool called it and gave the right product.

| Interface | Content |
| --- | --- |
| `POST /v1/responses` | One request; with `stream: true` it answers as an event stream (`response.created`, `response.in_progress`, `response.output_item.added`/`.done` for each item with `response.output_text.delta`, `response.reasoning_text.delta`, `response.function_call_arguments.delta` in between, and finally `response.completed` or `response.incomplete`; every event has a `sequence_number`), otherwise as a whole |
| `POST /v1/responses/input_tokens` | The same request → `{"object": "response.input_tokens", "input_tokens": N}`, tools included in the count |

- Responses are not stored here: `store` is accepted but changes nothing; `previous_response_id`, `conversation` and `background` need stored responses, so they are refused. The client sends the whole conversation every time (as Codex does).
- `input`: a piece of text (what the user said), or items: messages (`system` and `developer` are both treated as the system prompt, in the place they appear), `function_call`, `function_call_output`, `reasoning` (thinking handed back, put before the next answer). The model cannot read images and files; the text notes that an image or a file was there.
- `tools`: `function`, and `namespace` (a group of functions). Tools in a namespace are listed to the model as `<group>.<name>`, and when the model calls one it is split back into the two fields `name` and `namespace`. OpenAI's own tools such as `web_search` are not given to the model; their names are listed in the reply's `tools_not_run`; `custom` tools (called with free text) are refused for now.
- When `reasoning.effort` is low or above, a model that can think does think; when it is not given, `none` or `minimal`, it does not think. The thinking is returned as a `reasoning` item (`reasoning_text`), not a summary.
- usage: `input_tokens` is the whole prompt, and `input_tokens_details.cached_tokens` is the part not read again (Codex takes input plus output as the conversation length when deciding when to compact, so the prompt must not be under-reported).
- Errors are returned in OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`. When the prompt is longer than the context, `code` is `context_length_exceeded`; when the pool cannot take work right now, or the answer breaks off partway, it is `server_is_overloaded`: a whole reply is a 503, which the client tries again; in a stream it is `response.failed`, which Codex reads as the model being at capacity and stops on. A refusal in a stream that was begun while the model loaded (`: warming` lines first) is a `response.failed` as well, without a `response.created` before it: an `error` event there would be taken by Codex for a stream cut off, tried five times more and then said as only that. With `context_length_exceeded` Codex says the conversation outgrew the window. A conversation no machine had room for, after it was waited for (the OpenAI format's `no_room`), is said here as `context_length_exceeded` (400 for a whole reply), the machine's words in the message: asked again it would fail again, and starting anew or clearing earlier history is what helps; Codex shows its own sentence for it, not the message.

## Ollama's format

The same entry also accepts Ollama's format, so that tools such as Open WebUI and n8n, which normally connect to a local Ollama, can use the pool's models directly (the code is in `entry_ollama.py`; how each field is handled is written in the notes at its top). In the tool, enter the entry's own address (for example `http://127.0.0.1:47312`, without `/v1`).

| Interface | Content |
| --- | --- |
| `POST /api/chat` | A conversation; by default streamed back one JSON per line (`application/x-ndjson`), the last line `done: true` with the word counts and time taken; `stream: false` answers as a whole |
| `POST /api/generate` | A prompt (plus `system`), answered as above, with the text in `response` |
| `GET /api/tags`, `GET /api/ps` | The models the pool serves, named `<model>:latest`; `/api/ps` also carries `context_length` |
| `POST /api/show` | One model: whether it can use tools, whether it thinks, how long its context is |
| `GET /api/version` | The Ollama API version these answers follow |

- Key: `Authorization: Bearer <key>` must always be sent, as with the other formats; the real Ollama needs no key, so tools with nowhere to enter a key cannot connect. Open WebUI's Ollama connection has a "Key" field, and n8n's Ollama credentials have an "API Key" field; both send Bearer.
- `model`: accepted with or without `:latest`; when only one model is served, it answers to any name.
- Not done: pulling, creating, copying, deleting models, and embeddings (`/api/pull`, `/api/create`, `/api/embed` and so on) return 501; `format` (asking for the answer as JSON or in a format), `raw`, `suffix`, `context` from an old answer, and sampling methods not available here (`mirostat`, `min_p`, `repeat_penalty` other than 1) return 400, rather than being silently ignored.
- Options that do not affect the answer are accepted and ignored: `keep_alive`, `num_ctx`, `num_gpu`, `num_thread` and other options about how Ollama itself runs models. How long a model's context can be is set by the pool, and a prompt that is too long is refused (Ollama would silently cut off the beginning).
- When `temperature` is not given it is Ollama's 0.8; when `num_predict` is not given or is below 0, it writes until the context is used up. `think: true` asks a model that thinks to think first, and the thinking is in `message.thinking`.
- The model cannot see images; the message says "there is an image here". Tool calls are returned in Ollama's shape (`arguments` is an object).
- An empty request that only asks for the model to be loaded returns `done_reason: "load"` at once.
- Errors are returned in Ollama's shape, `{"error": "…"}`. When an answer breaks off partway (a machine left), a whole reply returns 503; in a stream the last line is `{"error": …}`, with no `done` line, and the connection is closed directly without sending the end of the chunks. Open WebUI treats a line without `message` as the end of the answer, so with only this line the user would take half an answer as complete; when the connection does not end normally, it shows an error after the half answer (confirmed on 2026-12-09 by actually breaking one off with Open WebUI 0.14.0).

## Batches

A batch is many pieces of the same work: the same instruction, the same model, each piece one document or one row of data. It exists only on the machine that does the placement (the driver); hosts on other machines return 409 `not_driver`, with `driver` in the body. The design on the host's side is in batch.md (not public).

**Hand in a batch: `POST /api/batches`** (needs the local token; at most 256 MB at a time)

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct",
 "instruction": "Extract the party, amount and due date",
 "shape": {"kind": "fields", "names": ["party", "amount", "due date"]},
 "files": [{"name": "contract.pdf", "data": "<base64>"}],
 "trial": true, "chosen": [0, 5, 9], "start_at": 1765000000, "settings": {"max_tokens": 512, "temperature": 0}}
```

- `shape`: `{"kind": "text"}` (a piece of text for each piece) or `{"kind": "fields", "names": [...]}` (fixed fields).
- `files`: files are handed to the host as they are, and the host reads the text out. `.txt`, `.md`, `.pdf` and `.docx` are one piece per file; `.csv` and `.xlsx` (the first sheet) are one piece per row, with the first row as the field names. What cannot be read (a scanned PDF, an unsupported format, a wrong encoding) makes the whole file one `unreadable` piece, with the reason in `reason`; so does a file over 50 MB, which is not opened. A batch has at most 10,000 pieces; one with more is refused.
- `trial: true`: only 3 pieces are done; the progress returned has an extra `trial_of`: how many pieces those files have in all (`counts.total` is 3). `chosen` is the numbers of the pieces to try (counted from 0 among all the pieces, at most 3, and they must be readable); if not given, it picks the first piece, one in the middle and the last one. When the whole batch is handed in later, the pieces whose instruction, fields, model and settings have not changed reuse the trial's results directly (the results page counts them, so the start button can say "Start the other N").
- `start_at`: the earliest time to start (seconds since 1970, UTC); if not given, now. Before then the state is `scheduled`.
- `destination`: may be left out; if left out it is `{"scope": "own"}`: the machines in the pool at the moment it is handed in (the pool only gives content to the owner's machines; machines lent in by others never get it anyway). `{"scope": "named", "machines": ["mini", "pc"]}`: only the machines named, each of which must be in the pool. The machines it may go to are recorded when it is handed in, and machines that join the pool later do not get this batch; when a line (or a helper) passes through a machine not on the list, that piece waits, and it is not loosened. Other scopes (strangers, remote attestation) are not open yet, and always return 400.
- `intent`: may be left out. A string (1 to 128 characters) made when the card (or the confirmation screen) is drawn; when the same caller hands it in again with the same `intent` (pressed twice, resent after a dropped connection), it gets back the batch built the first time, and no extra batch is built. To "run it again", use a new one.
- `settings`: may be left out. `max_tokens` defaults to 1,024 for text and 512 for fields; for models that always think (`thinking: "always"`) the default is 4,096. Field work turns thinking off automatically when the model allows it to be turned off. `temperature` defaults to 0, and `seed` may be given too; any other key is refused.
- Each piece's length is counted with the front when it is handed in: if the prompt plus the words kept for the answer is longer than the model's context, the piece is `too_long`, with the two numbers in `reason`. If the front happens to be away, it is not marked in advance; the front will still refuse it when its turn comes.
- It returns this batch's progress (see below). Errors: 400 `bad_request` (the reason in `error`), 404 `unknown_model` (with `available`).

**See:**

- `GET /api/batches`: each of this caller's batches, newest first, each item the same as the progress below.
- `GET /api/batches/{id}`: progress.

```json
{"id": "batch_…", "model": "…", "instruction": "…", "shape": {…}, "settings": {…}, "source": "web" | "openai",
 "trial": false, "created_at": 1765000000.0, "start_at": …, "expires_at": null, "ended_at": null,
 "state": "scheduled" | "running" | "waiting_for" | "done" | "cancelled" | "expired",
 "counts": {"total": 476, "done": 120, "failed": 2, "waiting": 350, "running": 4, "unreadable": 0, "too_long": 0},
 "held": {"pc": "taken back by its owner"},
 "waiting_for": {"pc": "taken back by its owner"},
 "machines": ["pc.card", "mbp.cpu"],
 "yielded": 3, "rate_per_minute": 42.5, "eta_s": 494}
```

- `plan`, `approval`: the plan this batch follows and the approval that started it (see work-ledger.md, not public); null for batches built before 2026-12-04.
- `weights` (2026-12-15): which weights this batch runs, as this version pins them: `whole:` and the SHA-256 of the model's whole-number file, or, for a model without one, `files:` and a SHA-256 over its original weight files; the plan's `spec.method` names it too, so a model whose files changed under the same name is a different plan, and a trial's results are not taken over for it. null where the weights are not known (a model this version does not pin or that pins no weight files, or a batch built before this was added); such a plan's spec is what it was before.
- `missing` (2026-12-16): only while the state is `waiting_for` with the key `pool`, what would make the model fit, as the pool's model view says it: `{"lend_more": {"pc.card": bytes}, "units": {"pc.card": {"machine": "pc", "display_name": "PC" | null, "kind": "nvidia" | "mac" | "cpu" | null}}, "another_machine": bytes | null}`, the bytes more each unit would have to lend, or the bytes a machine not in the pool would have to bring. `units` (2026-12-17) names each unit in `lend_more`, and only those, for a screen to say in its own words: its machine, the name the machine's owner gave it to be shown by (as the host takes one: 1 to 40 characters, no control characters; null if none was given or it is not such a name), and what the unit is (null where it cannot be told); nothing else of the machine. Until the machines' hosts have reported to the front (about a minute after it starts), the display name and the kind are null; they come with the next progress. The display name is seen by every member of the team that reads the batch: an owner who puts a person's name in it (Alex's PC) shows that name to them. It is text an owner chose, so a screen shows it as plain text, never as markup or inside a link or an attribute. It has no content of any batch. Absent when the front did not work it out.
- `state`: `waiting_for` means "no machine can do it"; then there is `waiting_for` (which machines and why; when no placement can be made the key is `pool`; when the front cannot be reached, for example while the host or the front is restarting, the key is `front`; when a line or helper passes through a machine this batch may not go to, and it has to wait for the machines it may go to to form a line, the key is `destination`), and no `eta_s`. When some machines are still working and only one is missing, it is `running`, and `held` lists the machines taken back by their owners ("PC stepped aside, mini carries on"), following the pool's current state, without waiting until a piece has been interrupted.
- `machines`: the devices that really finished something in the last minute; machines taken back by their owners are not counted. A slow machine gets work only when "giving it the batch would finish sooner", so not every machine appears, and the screen does not say "every machine is working".
- `yielded`: the number of times pieces were rescheduled because a machine stepped aside or the front was redeployed (those pieces are done again from the start, and this does not count as failure).
- `rate_per_minute`, `eta_s`: only from what the current set of machines finished in the last few minutes; when machines are added or lost, counting starts again, and until enough has been counted they are null or missing.
- `GET /api/batches/{id}/results`: `{"pieces": [{"n", "place", "state", "value", "code", "reason", "machines", "usage"}]}`, each piece in order. `usage` (2026-12-15) is what computing a piece took: `{"prompt_tokens", "completion_tokens", "seconds"}`, the tokens read and written as the entry counted them (null where it did not say) and the seconds from sending the piece to the entry to its answer (time it waited at the front for a seat is counted: it is not the computing alone), measured on a clock that setting the system's time does not move. It is null for a piece the entry refused, for one taken over from the trial (it was computed once, and counted there) and for results kept before this was added; work spent on an attempt that was cut short (a machine taken back, the front starting again) is not counted. A batch's progress carries the sum, without any content: `usage: {prompt_tokens, completion_tokens, seconds, pieces}`, over the pieces computed in this batch that have a `usage` (`pieces` says how many): each batch counts what it computed itself, whichever answer stands for a piece in the end, so a piece done again in a later batch is counted in each batch for its own try, and never twice. `place` is the source ("list.csv, row 3", "contract.pdf"; when some pages have no text, that is noted here too); `state` is `waiting`, `done`, `failed`, `unreadable` or `too_long`; `value` is the text or an object of fields (a field not found is null). A piece that did not succeed has `code`, a fixed code the web page puts in its own words; `reason` is the original English sentence, for the record, and never quotes the model's answer. Codes:
  - `no_field`: all the fields are null (not one field was found)
  - `not_json`, `not_object`: the answer is not a JSON object
  - `wrong_fields`: the fields are not the ones asked for (missing or extra)
  - `not_one_value`: a field is a list or an object, not a single value
  - `empty`: the answer is empty (text)
  - `cut_off`: it reached the limit before it finished writing
  - `thought_out` (2026-12-16): the limit was spent on the model's thinking before the answer began; `reason` says to raise `max_tokens`, to 4,096 or more for a model that thinks (what a batch gives such a model when `max_tokens` is not set)
  - `refused`: the front refused this piece (for example a prompt that was too long and not counted beforehand)
  - `unreadable`: no text could be read from the file; `too_long`: the prompt plus the words kept for the answer is longer than the context
  - `pool_error`: the pool itself failed three times; `bad_request`: this piece's request could not be sent
- `GET /api/batches/{id}/export`: a file download. A download through an ordinary link cannot carry headers, so this one can put the local token in the address: `/api/batches/{id}/export?token=<token>`; other paths still need the header. Fields are CSV (UTF-8 with BOM, which Excel opens directly; the columns are source, state, each field, why), and text is JSON Lines (each line `{source, state, text, why, plan}`).

**Change:**

- `POST /api/batches/{id}/retry`: the failed pieces (`{"pieces": [3, 7]}` may be left out; if left out, all the failed ones).
  - **Redo as before** (without `instruction`): the same approach, a new attempt, kept in this batch. Returns the progress. Without `pieces` only failed pieces are redone this way. Naming a finished one in `pieces` (2026-12-16) redoes it when its settings draw the answer anew (`temperature` above 0 and no `seed`); otherwise it returns 400 `same_answer`, since the same instruction, settings and weights give the same answer, and to look again for a field a finished piece did not find, try another approach.
  - **Try another approach** (`{"instruction": "…", "draft": true}`): not redone right away; it returns a draft plan `{plan, replaces, spec_hash, items: [{n, place, code}], diff: {instruction: [old, new]}}`. A changed instruction is a different plan, and has to be started separately: `POST /api/plans/{plan}/start`, body `{"intent": "…"}` (may be left out; pressing again with the same intent gets back the same batch). Starting builds a new batch with only those pieces, and `plan.replaces` points back to the original plan. A draft follows the answers that stood when it was made: when another plan has done those pieces again since, starting it returns 400 `bad_request` (draft it again from what stands now), so two drafts never branch off the same answer. Without `pieces` it takes the failed pieces; with `pieces` it also takes a finished piece named there that has a field not found (null), for fields (2026-12-16).
  - Carrying `instruction` without `draft` returns 400 (a changed instruction is a different plan, and needs a draft).
- `GET /api/plans/{plan}`: one plan: `{id, spec_hash, spec, labels, proposed_by, replaces, state, at}` (`state`: proposed, approved, superseded).
- **Follow-up batches merge back into the original batch**: the original batch's `results` and `export` give each piece its "final state" (following it into the batch that redid it with another approach), and each piece gains `plan` (which plan did it) and `batch` (which batch it was done in); the exported CSV gains a last column `plan`, and each JSON Lines line a `plan`. `counts` is also worked out after joining them up (a piece that failed at first and was done later counts as done). The original batch gains `continued_by: [batches…]`. Which answer stands for a piece (2026-12-16): a later answer takes the place of the one before when it found as many fields or more (a failure finds none; a text found counts as one), so doing a piece again never loses what was found; while the redo has not come back, a finished answer stays. Each piece says how many answers there are, `tries`, and which of them it is, `used` (counted from 1), so a screen can say "the answer from before the retry"; every answer stays in the record.
- `POST /api/batches/{id}/cancel`: no new pieces are sent, and those in progress are stopped; finished ones are kept and can be exported. Returns the progress.
- `DELETE /api/batches/{id}`: deletes it together with its content and results.

**Rules for fields**: a single null field is stored as is, exported as an empty cell, and does not count as failure; only a piece where every field is null counts as failed, with the reason `none of the fields was found`. An answer that is not a JSON object, wrong fields, and reaching the limit before finishing all count as failures, with the reason stated.

**Keeping:** a batch is kept for 30 days from when it ends, a trial for 7 days, and then deleted.

### Command batches (`kind: "command"`)

A batch of command jobs handed in with `fjotur run` is also in the list of `GET /api/batches` (listed together with model batches, newest first). Every batch has `kind`: `"ask"` for asking a model, `"command"` for commands. A command batch's id is `run-<12 characters>`. It exists only on the machine that runs command jobs (the driver).

- `GET /api/batches/run-…`:

```json
{"id": "run-b801ad3580d1", "kind": "command", "state": "waiting" | "running" | "done" | "cancelled",
 "counts": {"total": 4, "waiting": 0, "running": 0, "done": 4, "failed": 0, "cancelled": 0},
 "created_at": 1765000000.0, "ended_at": 1765000002.0, "machines": ["mini"], "waiting_for": ["waiting for 6 GiB …"],
 "plan": {"command": ["study-count", "{each}", "{out:result}"], "workdir": "in/code/experiments/e1",
          "code_sha256": "…", "python": "3.12", "project": "in/code", "lock_sha256": "…",
          "resources": {"threads": 1, "memory_gib": 1, "max_minutes": 60},
          "platforms": ["macos-arm64", "linux-x86_64"], "same_conditions": false, "outputs": {"result": true}}}
```

  - `plan` is the approved approach: what each piece does is a **command template** (`{each}` is that piece's file, `{out:name}` is its output), not an instruction to a model. When `platforms` is null it runs only on the driver; `same_conditions` is a comparison in one round (each piece follows the first piece's platform, processor, threads and environment). `outputs` maps names to "whether it is a folder".
  - `machines`: the machines with a piece running now. `waiting_for`: why the waiting pieces have not started yet (original English sentences, for the record).
- `GET /api/batches/run-…/results`: `{"pieces": [...]}`, each piece:

```json
{"n": 1, "key": "run-b801ad3580d1-0001", "label": "data/s1.txt", "state": "waiting" | "running" | "done" | "failed" | "cancelled",
 "code": null, "reason": null, "machines": ["mini"],
 "attempts": [{"machine": "mini", "started": 1765000000.1, "ended": 1765000002.0, "end": "done"}],
 "peak_memory_gib": 0.1,
 "outputs": [{"name": "result", "bytes": 24, "sha256": "…", "directory": true, "where": "mini", "keep_until": null}]}
```

  - `label`: where the piece came from (the file `--each` matched, counted from the folder handed in); `"1"` for a batch with only one piece.
  - `code` (only when `failed`): `exit` (the command's exit code was not 0), `timeout`, `memory` (over the memory given and stopped when the machine needed it back, or stopped four times for memory), `output_too_large`, `input_mismatch` (the input's hash does not match, for example the file was changed after it was handed in), `environment` (the environment could not be built), `cannot_meet` (the conditions cannot be met), `device_lost` (the machine lost contact again and again), `runner`, `refused` (this caller may not hand in command jobs, or the job was not one that is taken), `unknown` (a job with `effects: external` interrupted after its command had begun: what it did is not known, so it is not run again by itself). `reason` is the original English sentence.
  - `attempts`: for each attempt, on which machine, when, and how it ended (`done`, `failed`, `yielded` (the owner took the machine back; not counted), `device lost`, `cancelled`, `busy`, `memory` (the machine needed its memory back), `runner stopped` (the job service was stopped or started again)).
  - `outputs`: which machine the output is on (`where`) and how big it is. `keep_until` is always null for now: there is no keeping period yet, and it is kept until deleted. Get it back with `fjotur get <batch>` in the terminal.
- `POST /api/batches/run-…/cancel`: cancels everything not finished yet; returns the progress.
- Redoing, exporting and deleting do not accept command batches yet: they return 400 `bad_request`.

### OpenAI batch API

Scripts hand work in following OpenAI's batch API; the address is the entry (`/v1`), and the key is the entry's key: `POST /v1/files` (`purpose=batch`), `POST /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel`, `GET /v1/batches`, `GET /v1/files`, `GET /v1/files/{id}`, `GET /v1/files/{id}/content`, `DELETE /v1/files/{id}`. A file may be at most 200 MB, and a batch at most 50,000 requests. Uploading, creating, checking, cancelling, and downloading the result file and the error file have been tested with OpenAI's own Python package (3.63). Where it differs from OpenAI: when a line of the file is wrong, creating returns 400 and says which line (OpenAI accepts it first and then fails in `validating`); all of a batch's requests must be for the same model; `completion_window` accepts only `24h`, and expiry really expires it (finished ones are kept). Batches it hands in can also be seen in `/api/batches` (`source: "openai"`), with the same progress and results; each piece is a complete request, sent as is and stored as is.

### The batch contract

What a program on this machine that holds the batches' token may count on, from one version of fjotur to the next (2026-12-15). Every answer under `/api/batches`, `/api/plans` and `/api/models` carries the header `X-Fjotur-Batch-API`, as major and minor version: `2.0` now. The major number goes up only when something promised here changes or goes away; a program that finds a major number it was not built for stops and says so, instead of guessing. The minor number goes up when something is added (1.1, 2026-12-16: `GET /api/models`; 1.2, the same day: `missing` in progress, `tries` and `used` in results, and `same_answer`; 1.3, the same day: the code `thought_out`; 1.4, 2026-12-17: `units` in `missing`; 2.0, 2026-12-25: `GET /api/models` takes a token, as every read does); a program built for an older one goes on as it was.

- **Paths and methods:** `POST /api/batches`, `GET /api/batches`, `GET /api/batches/{id}`, `GET /api/batches/{id}/results`, `GET /api/batches/{id}/export` (with the token in the header, not by link), `POST /api/batches/{id}/cancel`, `POST /api/batches/{id}/retry`, `GET /api/plans/{plan}`, `POST /api/plans/{plan}/start`; the bodies are as described above. And, since 1.1, `GET /api/models`: the models the pool serves, the same names an `unknown_model` refusal lists in `available`, each with how loaded it is: `{"models": [{"id": "Qwen/Qwen2.5-1.5B-Instruct", "state": "cold" | "warming" | "warm" | null}]}` (null before the front has said). It says nothing of the machines; off the driver it is 409 `not_driver`.
- **Token and name:** the token in `X-Fjotur-Token`, read from `secrets/batches-token.json`; who the request is for in `X-Fjotur-Caller` (1 to 40 letters, digits, `-` or `_`). Each name sees only its own batches and plans, and the host records the plans it proposes and the approvals it gives under `local:<name>`. The names are the program's to keep apart: whoever holds the token can use any name, so it can see and cancel every batch handed in under any name; telling people apart is the program's job.
- **Fields promised:** progress has `id`, `model`, `instruction`, `shape`, `settings`, `state`, `counts`, `created_at`, `plan`, `weights` and `usage`; each piece of `results` has `n`, `place`, `state`, `value`, `code`, `reason`, `machines`, `usage`, `tries` and `used`; progress has `missing` while it waits for the pool, where the front worked it out; a plan has `id`, `spec_hash`, `spec` and `state`. A field may be null where the text above says so.
- **States:** a batch is `scheduled`, `running`, `waiting_for`, `done`, `cancelled` or `expired`; a piece is `waiting`, `done`, `failed`, `unreadable` or `too_long`. Codes are those listed above.
- **Intent:** the same name handing in the same `intent` again gets back the batch built the first time; a new run needs a new `intent`.
- **Refusals:** a request without a name, or with a name outside the rule, is 400 `bad_caller`; another name's batch, or the owner's, is 404 `not_found`, as if it were not there; deleting, writing to `/api/models`, and every path that needs the page's token (all writes elsewhere, the key, asks) is 403 `bad_token`. Of the reads elsewhere, the batches' token opens `GET /api/models`, `/api/pool` and `/api/status`; only `/api/models` is promised here. A wrong token is 403 `bad_token` too: the host started again and the token changed, so the program reads the file again and tries once more. An error's body is `{"error", "code"}`; the program goes by `code`, and `error` is an English sentence for the record.
- **What may be added without a new version:** a field, a state, a piece state or a code. A program takes a field it does not know as absent, and a state or code it does not know as "not finished" or "failed", without stopping.
- **What the token does not protect against:** it keeps a program that uses the wrong permission, or calls an interface it was not meant to, away from the rest of the host. It does not keep a program that has been taken over away: every program running as the same user on this machine can read the page's token from its file, and the batches' database, and with the page's token it can invite machines or change the key. Real separation takes another user of the system for that program: another account can read neither file, and nothing the host serves holds a token (from 2026-12-25).

## When there is no pool yet: creating a pool from the web page (2026-12-13, the host's half done; not yet walked through from the start on a brand new machine)

This is step 3 of "installing should go more smoothly than exo or Strata" in product.md. Once installed, the host opens the web page first, and at that point there is no pool yet; the web page draws the "create a pool" screen from the two interfaces below. It does the same as `fjotur pool create`, only without a terminal. Field names, once set, do not change; fields are only added later.

### `GET /api/setup` (read)

```json
{
  "stage": "no_pool",
  "machine": {"name": "mbp", "system": "Darwin", "memory_total_gib": 16.0, "available_gib": 7.2},
  "memory": {"keep_free_default_gib": 4.0, "keep_free_gib": null, "lend_at_most_gib": null, "lendable_now_gib": 3.2, "cards_gib": 0.0},
  "network": {"ready": true, "problems": []},
  "models": [
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "short": "Qwen2.5-1.5B", "size_gib": 1.6, "needs_gib": 2.1,
     "fits_here": true, "downloaded": false, "default": true}
  ],
  "creating": null
}
```

- `stage`: `no_pool` (no pool yet; draw the create screen), `creating` (after create was pressed; look at `creating`), `ready` (the pool is ready and can be asked; the web page moves to the overview), `member` (this machine has already joined someone else's pool; don't draw create), `driver` (this machine is already the driver, but the model has not been placed yet; for example after a restart; the web page draws the usual overview).
- `machine`: this machine's name (the name used in the pool; a display name can be given separately on the web page later), system, total memory, and the memory available now.
- `memory`: the same set of settings as `PUT /api/yield`. `keep_free_default_gib` is this machine's default amount kept; `keep_free_gib` and `lend_at_most_gib` are null when not set; `lendable_now_gib` is how much can be lent given the current free memory, after taking out what is kept for the owner (it keeps changing; the web page reads it again every 2 seconds); at creation, the processor (or Apple silicon) unit lends this amount as it is at that moment, but at most the chosen model's `needs_gib` (from 2026-12-13), and after 1.10.1 1 GiB more for its requests: the rest is left for the front, the meeting point and the owner, so that a small machine does not run short, and step aside at once, as soon as the front and the meeting point start running right after it is created. `cards_gib` is the amount the graphics cards lend, unrelated to what is kept for the owner (a graphics card's memory is its own); it is null while the host is still taking stock of this machine, and appears after a few seconds to a few minutes. Whether a model fits is found by comparing `needs_gib` with "`lendable_now_gib` + `cards_gib`".
- When `network.ready` is false, `problems` is `[{"code": "...", "message": "..."}]`; the web page shows it in four languages by code, and the create button cannot be pressed yet. Codes: `no_address` (this machine has no address on the network yet, for example Wi-Fi is not connected yet), `port_taken` (the port the meeting point needs is taken by another program; `message` says what kind of program it might be). Creating does not check the macOS local network permission: other machines connect in to the driver, so it does not itself need to find devices on the local network (docs/connect-design.md), and checking would make macOS pop up a prompt as soon as the web page opens. This permission is needed only when joining someone else's pool.
- `models`: the models that come with this version. `size_gib` is the download size; `needs_gib` is how much this machine must lend for the model to fit when only this machine is used, and the web page compares it directly with the amount that can be lent. It is an estimate: the size of the weights divided by 0.9 (when placing models, each machine is filled only to nine tenths of what it lends). The memory each piece of work needs is known only after the first start has measured it, so something estimated to fit may still be short once measured; creation then stops at `not_enough_memory`. `fits_here` is whether it fits on this machine alone, by "`lendable_now_gib` + `cards_gib`" (when it does not fit, the web page says "add more machines", and it can still be chosen); `downloaded` is that this machine already has the file; `default` is the one used when none is chosen.
- `creating`: present only when `stage` is `creating`; see below.
- When this machine is already in a pool (`stage` is `creating`, `ready`, `driver` or `member`), it returns only `stage`, `machine.name`, `models` (an empty list) and `creating`, without the other fields.
- When there is no pool yet, apart from these two interfaces and `GET /api/status` (which returns `{"machine", "system", "stage", "processes": {}}`), every interface returns 409 `no_pool` (except `/api/usage`, 404 `not_found`, and `POST /v1/…`, 404 `not_driver`).

### `POST /api/pool/create` (write, needs the local token)

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": null, "lend_at_most_gib": null}
```

- Only `model` must be given; the other two are null (the defaults) when not given. `keep_free_gib` and `lend_at_most_gib` are written into `[yield]` at creation, with the same effect as `PUT /api/yield`, so the web page does not need to send them again.
- On success it returns 202 `{"stage": "creating"}`. The host then restarts itself as the driver, and **the web page cannot reach the local interface for a few seconds**; treat this as "still creating" and keep retrying every second, without showing an error; say something went wrong only if it cannot connect for 30 seconds.
- Errors (in the usual `{"error", "code"}` format):
  - 409 `pool_exists`: this machine already has a pool or has already joined someone else's (with `stage` added). It does not count when `stage` is `creating` and `creating.error` is not null; sending again then is a retry; it returns 409 only while `creating` is still in progress without an error.
  - 404 `unknown_model`: this version has no such model (with `available` added, a list of model names).
  - 400 `bad_request`: a wrong field, for example an amount kept that is negative or more than the total memory (`error` says which field).
  - 409 `network_not_ready`: with `problems` added, as in `GET /api/setup`.
- Only after the 202 does the host open the firewall and write the settings; when this step goes wrong, `stage` is still `creating`, `creating.step` is `starting`, and the `error` code is `firewall` (the Windows firewall opens only when an administrator presses "Yes"; `error` is what the system said) or `failed` (other reasons). Sending `POST /api/pool/create` again then is a retry.

### While creating: `creating`

```json
{"model": "Qwen/Qwen2.5-1.5B-Instruct", "step": "downloading", "done_bytes": 734003200, "total_bytes": 1717986918,
 "error": null, "started_at": 1765612800}
```

- `step` goes in order: `starting` (the host restarts as the driver, about 5 to 20 seconds) → `downloading` (with `done_bytes` and `total_bytes`; skipped if already downloaded) → `measuring` (measuring this machine's speed at the first start, about 1 to 2 minutes, with no percentage; the web page shows "First start, measuring speed") → then `stage` becomes `ready` and `creating` becomes null.
- On an error, `step` stays at the step that went wrong, and `error` is `{"code": "...", "error": "..."}`; pressing "Retry" sends `POST /api/pool/create` again (with the same content). Codes: `download_failed` (the download failed; `error` says why, for example Hugging Face could not be reached), `disk_full` (not enough disk space; how much is needed and how much is left are in `error`), `gave_up` (the host gave up on the meeting point or the front; `error` says which and why, for example the port is taken), `cannot_join` (from 2026-12-13: the meeting point turned this machine's unit away, so it never gets into the pool; `error` is `<unit>: <why it was turned away>`, for example a name too long. Only a refusal counts: one that cannot reach it yet keeps trying and is no error), `held` (from 2026-12-13: this machine's unit stepped aside during measuring; `for` is the reason's code, the same as `status`'s `yielding.for` (`pause`, `full_screen`, `on_battery`, `input`, `memory`; a host older than this has none), and `error` is the reason it stepped aside in English, the same as the `fjotur` command prints; when it stepped aside for memory, it also says where to lower "keep for myself". Once the reason goes away it carries on measuring by itself, with no need to try again). `not_enough_memory` (after measuring, the amount this machine lends cannot hold this model) does not stay in `creating`: the pool has already been created, and trying again would change nothing; more machines or lending more is needed, so `stage` goes straight to `driver`, the web page jumps to the overview, and the overview says how much is still missing (`pool.models[...].missing`).
- When it is known before the 202 that this machine has nothing to lend (no engine can run on this machine), it returns 409 `nothing_to_lend`; when stock-taking has not finished and this is known only later, the code of `creating.error` is `nothing_to_lend`. In neither case is a pool created.
- Where the machine would hold the model with its memory free, and not enough is free now, no pool is made: 409 `does_not_fit` with `short_gib`, how much more has to be free (what the owner keeps and Fjotur's own programs counted). When it is only found out after the 202, `stage` is `no_pool` again and the code of `creating.error` is `does_not_fit`, with the same `short_gib`: the owner chooses again. A model the machine never holds by itself is made for as before: other machines lend the rest.
- There is no field estimating how many seconds are left, because it cannot be worked out accurately yet.
- Older hosts have no `GET /api/setup` and return 404; the web page draws the usual overview.

### Cases the web page can first build with fake data

`no_pool` (one with the network fine and one with the network not fine), one for each of the four `step`s of `creating`, an error during `downloading`, `ready`, `member`.

## Where the web page is opened

At startup the host opens this interface and the web page, and prints the address (for example `http://127.0.0.1:47315/`), without the token. `fjotur open`, the icon and the installer open the page with it; the address alone, in a browser that was never let in, shows only how to open it.

## Not decided yet

- Whether to keep chat records: the first version does not keep them; once closed, they are gone.
