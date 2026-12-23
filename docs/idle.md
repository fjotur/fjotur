[中文](idle.zh-TW.md)

# Idle and cold start

Last updated: 2026-12-23. Status: built; giving all the memory back (point 5 of "How") is the part still open.

## In one sentence

**When no one is using it, a lent machine keeps only a very small resident program, and the model doesn't stay in memory or on the graphics card; it loads only when a request comes, and the web page and API show how far loading has got.** The machine is lent by its owner, so the base cost of lending must be kept as low as possible: when idle, a machine's memory goes back to the resident program's floor (the target is within 100 MiB per machine, with the graphics card back to the desktop's own usage), and the processor below 0.1% of one core.

## Where things stand (measured 2026-12-02)

| Item | Measured |
| --- | --- |
| Mac member idle (host + one unit) | 1.5% of one core; the unit holds the whole 1.5B, footprint 2.2 GB (ps's RSS shows only 22 MiB; on macOS look at footprint) |
| PC graphics card idle | 4.2 GB used of 12 GB, 0% utilization |
| Driver (mini, lends no compute) | About 160 MiB, 3% of one core (host, meeting point, front, command jobs) |
| Processor loading (mini, files in the cache) | 1.5B 1.9 s, 14B 14.6 s; truly cold (not in the cache) not measured yet |
| Processor after unload | 2234 MB → 1064 MB, and still 1064 MB with the whole engine closed: about 1 GB not given back (still being looked into) |

Most of the processor overhead was starting an outside program every second to ask about input and battery; this was changed to asking IOKit inside the process (after v1.3). This document is about memory and the graphics card.

## States

Each model in the pool has a state:

| State | Meaning |
| --- | --- |
| `cold` | The layout is set (which machine computes which layers), but not loaded |
| `warming` | Loading; each machine reports layer n of m, and the front estimates the seconds left |
| `warm` | Loaded, taking requests; after `idle_after` without work it is let go and goes back to `cold` |

## How

1. **Let go when idle.** Only callers' requests count as work (the HTTP entry point, questions from the local web page and MCP, batch jobs); the front's health checks, spot checks and measuring don't count, or the pool would never go cold. When there has been no work for more than `idle_after` seconds, the front gives every machine in the layout empty slots, and the units unload by the existing rules. The owner can set `idle_after` (`[front] idle_minutes` in the host settings, or `PUT /api/idle`; default 15 minutes, since a coding tool often waits a few minutes between turns; 0 = let go as soon as done).
2. **Load only when used.** When a request comes in and the model is `cold`, the front first gives each machine its slots from the layout (all machines load at the same time), the state is `warming`, and the request is placed only once ready. A request waiting doesn't count as failed: HTTP streaming first sends SSE comment lines (`: warming 63%`) to keep the connection; in `/api/asks` and MCP the question is simply `running` while the model loads.
3. **Relayout while cold without loading.** When devices come and go and the layout is redone, only the layout and the queue are updated, and no slots are given; the next request loads the new layout.
4. **Measurements aren't redone because of a restart.** The front used to throw away a unit's measurements and measure again whenever the unit changed process, and measuring needs the model loaded; the host stops and restarts units when stepping aside, so every time the owner walked away and came back, the model loaded once. Now, when connecting, a unit also states a `build` (a hash of hardware, engine and package versions), and when the `build` is the same, the measurements are reused; continuing the same job still needs the same process (`instance`), which doesn't change. Older units don't state `build`, and work as before.
5. **Really give memory back.** Unloading on the processor must really give it back (today about 1 GB stays); on the graphics card, PyTorch's CUDA context and cache may need `empty_cache`, or may only be given back when the process ends. Still being looked into and measured. For devices where this can't be done, the host stops the whole worker process when idle and starts it again when needed (cold start adds the time to start the process).

## Progress

- When loading, the engine calls back once for each block put in place (`load(ref, progress)`, counted in bytes).
- The unit records the progress of the load under way; one more optional request, `loading`, asks it (it still answers while loading). When an older unit doesn't recognize this request, the progress shows "unknown", without affecting the load itself; the wire version is not raised (a different version refuses the connection outright).
- While `warming`, the front asks every machine every half second, estimates the seconds left from the speed so far this time, and the slowest machine decides.

## Interface (for the web page and agents)

`pool.json`'s `models.<model>` gets one more field, `warmth`:

```json
{"state": "warming", "idle_after_s": 900,
 "devices": {"pc.card": {"done": 1288490188, "total": 2147483648, "ready": false}, "mbp.cpu": {"done": null, "total": null, "ready": false}},
 "eta_s": 4.2}
```

- `state`: `cold`, `warming`, `warm`.
- `devices.<device>.done/total`: bytes already in memory / all; `null` means that machine doesn't report progress (older version). `ready`: whether that machine has finished loading.
- `eta_s`: the estimated seconds left; `null` when it can't be estimated.
- When `warm`, there is also `cold_at`: the expected time it will be let go.

`/api/asks/<id>` and MCP's `job_status` have no state of their own for loading: the question is `running`, and how far loading has got is in `warmth` in `pool.json`. A question's answer `metrics` gets `load_ms` (the time this question waited for loading), and `first_token_ms` counts from when the model is ready: so the machine catalog's report doesn't take loading time for slow prompt reading.

## Where each part lives

| Part | Where |
| --- | --- |
| States, letting go when idle, loading only when used, relayout without loading, reusing measurements | Front |
| `build`, the progress request, stopping the worker process (if needed) | Unit and host |
| Unload really giving memory back, the load progress callback | Engine |
| Each machine's state, the whole model's progress, "getting ready" while chatting | Web page, by the interface above |

## Acceptance

- After `idle_after` idle: each machine's worker process footprint back within 100 MiB; the graphics card back to the desktop's own usage; the processor below 0.1% of one core. Measured on all three machines, with the load at the time.
- Cold start: with the files not in the system cache, the time from request to first token for 1.5B and 14B, measured separately for the processor and the graphics card.
- The owner walking away and coming back (the unit restarting) doesn't load the model.
