[中文](wire.zh-TW.md)

# Wire format: how devices and the coordinator talk

This page is for people who write a device of their own without this project's Python code: Swift on a phone, or another language on Windows. A device written from this page should be able to join an existing meeting point and be used by an existing front.

How it is written: **what the current Python implementation does is what this page says**. Where the code sets no rule and things just happen to be that way, the text says "the implementation does this; it is not a rule". What is not decided yet is listed at the end under "Not decided yet". Field names and operation names are always as they appear on the wire (in English). Every example frame on this page is taken out of this document by `tests/test_wire_doc.py` and checked against the current code.

The matching code: `src/fjotur/wire.py` (frames and values), `transport.py` (connections, the meeting point, requests and answers), `contract.py` (what each value means), `agent.py` (what each operation does).

## 1. Who connects to whom

Three roles:

- **Device**: holds the model and does the computing. It **connects out** to the meeting point and opens no port.
- **Meeting point**: one listening port. Devices connect here, give their name and wait for requests.
- **Coordinator** (the front): sends requests to devices over the connections the devices opened. In a pool made with `fjotur pool create` it is a program of its own that connects to the meeting point; otherwise it runs in the meeting point's process.

Devices do not connect to each other directly. When one device has to hand something to another (a split model passing the hidden state down, moving a job's state), it connects to the meeting point and says "I want so-and-so", and the meeting point joins the two connections (section 4.4).

The person asking (sending text, getting the answer) does not use this format. They use the HTTP endpoint (section 8).

## 2. The encrypted channel

This layer can be replaced as a whole. The layers above ask only three things of it: both ends prove they hold the same secret; the content is encrypted; it is a reliable, ordered byte stream.

What is done now:

- TCP, with `TCP_NODELAY` set on both ends (each word is sent as soon as it is written).
- TLS, **version 1.2 at most**, with a pre-shared key and no certificates.
- Cipher suites are limited to the kind that "negotiates a new key for every connection (ECDHE) and authenticates with the shared key" (OpenSSL's `kECDHEPSK`). When both ends are this project's Python 3.13 with OpenSSL 3, the suite actually agreed is `ECDHE-PSK-CHACHA20-POLY1305` (RFC 7905's `TLS_ECDHE_PSK_WITH_CHACHA20_POLY1305_SHA256`, code `0xCCAC`), read on a real connection on 2026-11-27. Other implementations must support at least this one.
- **Key** = the SHA-256 of the secret string encoded as UTF-8, 32 bytes in all. The secret comes from the environment variable `FJOTUR_SECRET` and has no default.
- **Identity string** (PSK identity): the side that connects out says which key it uses. When only the pool's shared secret is used, the accepting side **does not look at it** and returns the same key for any identity (devices send the device name). When the pool uses each machine's own credential (a pool made with `fjotur pool create`), the meeting point picks the key by identity: `m:<number>` is a machine's credential, `j:<number>` is an invite (it can only be exchanged for a credential), and `c:front` and `c:jobs` are the front and the jobs service on the driver (they share one key, made fresh at every start). An identity it does not know gets a key nobody holds, and the handshake fails just as with a wrong secret.
- When the handshake fails (wrong secret, not this protocol), the accepting side just closes the connection and sends nothing back.

A device that connects in is the TLS client; the meeting point is the server.

### 2.1 The trust model of version 1

- **The meeting point is trusted.** Every TLS connection ends at the meeting point; the relay in section 4.4 carries plain text between two connections that each did their own handshake with the meeting point. So the meeting point sees everything that passes through it (questions, answers, hidden states, moved job state), and it also holds every key in the pool (the shared secret, each machine's credential, the coordinator's keys). The meeting point runs on the pool's driver, so trusting the driver is trusting the meeting point.
- **Whoever holds a key is trusted.** The name a device gives (with credentials it must be a unit of that machine), and the engine and precision it says it uses, are all taken as given. With credentials, the role decides what a machine may do: units of a role that may not see content (`supplier`) may not bring a model in.
- **Version 1 offers no content kept secret from the meeting point.** A relay that cannot see content (for example a meeting point hosted by someone else) would be a mode in a new version of the protocol: once connected, the two ends do a second handshake inside the joined connection, and the meeting point carries only ciphertext. A version 1 implementation does not need to leave room for it; the version negotiation (section 9.5) is where it gets added.

## 3. Frames

Each message on a connection is one frame:

```
offset 0     4 bytes   length D of the description (unsigned integer, big-endian)
offset 4     8 bytes   length P of the raw data (unsigned integer, big-endian)
offset 12    D bytes   description: a UTF-8 JSON document
offset 12+D  P bytes   raw data: the bytes of each array the description mentions, one after another
```

- The description is compact JSON (no extra whitespace; it must still be readable if there is some). Non-ASCII characters are currently written as `\uXXXX`; the receiving side must be able to read both forms.
- **Check the size before allocating memory**: a D over 4 MiB (4 × 2^20) is refused; a P over the limit the receiving side sets (8 GiB by default) is refused. Refusing means closing the connection.
- Arrays are not turned into text. They sit only in the raw data, and the description records where.
- JSON numbers: whole numbers are integers, floating point numbers are JSON numbers. **`NaN` and `Infinity` must not appear**: the sending side refuses to send them, and the reading side treats them as a bad frame. All integers are within 2^53 (`seed` ranges from 0 to 2^53 − 1; anything outside is a bad frame), so languages that read JSON with double-precision floats read them exactly.

### 3.1 Lengths received are not trusted

This is where other implementations most often go wrong: for example, sending a huge length before anything is checked, so that multiplying two lengths overflows and the receiving side crashes. The rules of this protocol are below, and `tests/test_before_trust.py` checks them one by one:

- **Not one byte of the protocol is read before the handshake completes.** The handshake is the check (section 2); before it the receiving side lets only TLS read bytes. The whole handshake is limited to the connection timeout (30 seconds by default): CPython sets one deadline for the whole handshake, so even sending one byte at a time cannot outlast it. Bytes that are not TLS, a wrong secret, and sending nothing at all: in all three cases the connection is closed with nothing sent back.
- **Lengths are range-checked first, and only then used to allocate or multiply.** D and P are unsigned, so there are no negative values; a `-1` read in becomes 2^64 − 1, which is over the limit and refused. An array's `shape`, `at` and `n` must be integers of 0 or more (`true` is not an integer), and `n` must equal exactly the product of the dimensions times the bytes per element. This comparison must be done with integers that cannot overflow: an implementation that computes in 64 bits overflows `[2^62, 4]` to 0, which looks like an empty array. Last, the array's range must fall inside this frame's raw data.
- **The first message the meeting point receives (hello, an invite request, a coordinator's question) carries no raw data**: a P over 64 KiB closes the connection at once, without waiting for those bytes to come in. From accepting the connection to finishing reading the first message there are only 20 seconds in all (`greeting_within`), not counting the timeout of each read. Whoever holds an invite already counts as holding a key, so these two limits guard against a party whose key is not trustworthy enough, or one that behaves badly.
- **A first message that is not a hello is not carried out**: a request, a question from something that is not the coordinator, or an invalid name (section 4.1) gets only a `refused`, or the connection is just closed.
- **Error replies are limited**: a device's `message` is at most 8000 characters (at most about 48 KB written out), because an error message may copy the other side's request. The refusal reasons the meeting point records and prints are at most 200 characters each and at most 100 kinds; anything past that is merged into one kind.
- A frame sent only halfway before the connection drops, or one that stops halfway, only closes that one connection; other connections keep answering as usual.

- **Connections not yet verified are limited** (2026-12-06): each connection takes a thread until the handshake completes (for the meeting point, until the first message is read), at most until the timeout. So at most 32 connections from one source address and at most 256 in all can be unverified at the same time; any beyond that are closed as soon as they come in, with no thread started, and the meeting point records it as `too many waiting from <address>`. The front opens one connection through the meeting point for each job, so when busy one machine can have dozens of handshakes at once; that is why each address gets 32. Someone who keeps opening new connections can hold at most 256 threads, and members coming from other addresses still get in. When someone on the same address (for example another program on the same machine) fills all 32, members on that machine have to wait for those connections to time out. When the meeting point runs with `--home-network`, it first blocks addresses that do not come from the home network.

### Example

A device's greeting (section 4.1):

<!-- frame: hello -->
```json
{"hello":"phone","id":"0123456789abcdef","wire":1}
```
```hex
0000003200000000000000007b2268656c6c6f223a2270686f6e65222c226964
223a2230313233343536373839616263646566222c2277697265223a317d
```

## 4. The conversation on a connection

### 4.1 A device joins

After a device connects to the meeting point and the handshake completes, the **first frame** is a greeting:

```json
{"hello": "<name>", "id": "<this process's id>", "wire": 1, "wire_oldest": 1, "ops": ["generate", "run", "assign"]}
```

- The name must match `[A-Za-z0-9][A-Za-z0-9._-]{0,63}` (starts with a letter or digit, then letters, digits, dots, hyphens and underscores, 64 characters at most).
- `id` is a string the process picks at random when it starts (now 16 hexadecimal characters), and every connection opened by the same process sends the same one. It lets the meeting point tell "the same device opened one more connection" apart from "another process gave the same name", and lets the coordinator see that "a different process is now behind this name" (if so, it measures again).
- `wire` and `wire_oldest`: the newest and oldest versions of this protocol the device speaks (both 1 now). A greeting with only `wire` is taken as speaking only that version; one with neither is taken as speaking version 1 (devices written earlier). With no version in common with the meeting point, the device is refused and told which side should update (section 9.5).
- `ops`: the list of request names this device answers (the example lists only three; this implementation's full list is in `transport.DEVICE_OPS`), plus things it can do: `allowed` means its `run` accepts `allowed` and chooses only among the allowed tokens (added 2026-12-05, listed by devices with the whole-number engine, and since 2026-12-20 by those with the transformers one); `narrowed` means it chooses tokens following `sampling`'s `top_k`, `top_p` and the two penalties (added 2026-12-06, listed only when the engine says it can); `draft` means its `run` accepts `draft` and `sure_above` and hands tokens down along with the hidden state (added 2026-12-08, listed by every device from this version on). The coordinator checks it before sending a request and does not send requests that are not on the list. Without this key (devices written earlier), it is inferred from the version (section 9.5).
- `build` (optional): a short fingerprint (64 characters at most) of what this device process is: the program content that affects compute speed, how it was started (engine, threads, which card, memory), and this machine. When the coordinator has measured a process with the same fingerprint, it reuses what it measured (time per layer, the curve for writing several copies at once) and does not measure again; with no key, or a different fingerprint, it measures again. The implementation is in `build.py`. Other implementations can use their own method, as long as the fingerprint changes whenever the program or the machine changes.
- `whole_model_only` (optional, added 2026-12-20): `true` from a device that runs a model whole and never a part of it. The coordinator then times nothing there: it asks `told_of`, lays the whole model on it with one seat, and takes no other device into that pool (whichever comes second is refused, with the reason). Without this key a device is timed as before.
- `machine` (optional): which machine this device is a unit on (worker processes started by the host agent carry the machine's name; same rules as for names). The meeting point records it,
  so the coordinator can tell which devices are on the same machine. Without this key, or if it is not a valid name, the machine is taken as unknown. See [host.md](host.md).
- `direct` (optional): the list of names of devices on the same machine that this device hands work to directly, not through the meeting point (the host agent includes it when it connects the worker processes of one machine to each other).
  When two devices each list the other in `direct`, the coordinator counts the handoffs between them at local cost.
- `kind` (optional): `model` (the default, also for a value not known) or `program`, a unit that takes command jobs only.
- Any other keys in the greeting are ignored.

After the greeting the meeting point **sends nothing back**. The connection just stays open and waits until a request comes over it (section 4.3), which the device answers.

When refused, the meeting point sends one frame and then closes the connection:

```json
{"refused": "<reason>"}
```

The current reasons are: `not a plain name`, `that name is not given out` (a reserved name, for example `front`), `another device holds that name`, `<name> speaks versions … of the protocol and the pool's driver …: update the app on …` (no version in common; says which side should update), and `… which is not a range` (the versions are written wrong). Where machines come in with their own credentials there are also `<name> is not a unit of <machine>, whose credential this is`, `<machine> is lent in by someone else: …` (its role may not be given what is asked), `an invite only asks for its credential`, and `with the pool's shared secret a device may only say the name it came in by`. On receiving one, the device waits 3 seconds and tries again.

**A name belongs to only one process at a time.** While the process holding a name still shows signs of life (it has a connection waiting, or a connection was taken within 3 seconds), another `id` giving the same name is refused. To know whether the holder is still there, the meeting point does not look at whether its connections are still open (after a power cut, a connection can look open for a long time); it **asks** (section 4.2).

### 4.2 How many connections to keep, and being asked "are you there"

- A device should always keep several connections (3 now) that **have not yet received a request** waiting at the meeting point. Once a connection receives its first request, it belongs to the side that sent the request (which decides whether to use it again) and no longer counts as "waiting"; the device should open another one at once to replace it.
- If it cannot connect or the handshake fails: wait 1 second and try again, forever.
- Waiting connections carry no keepalive messages; neither side sends any.
- The meeting point sends `{"op":"table","args":{}}` on one of the waiting connections to check that the device is still there, and **allows 2 seconds**; if twice there is no `{"ok": …}` within the limit, the device is taken as gone and all connections under its name are closed, unless it has sent something over a relayed connection in the last 10 seconds: then it counts as busy. So **`table` must always be answerable within 2 seconds, including while a model is loading**. The connection used to ask is kept just for asking again; that is the meeting point's business, and the device does not need to care, just answer as usual.
- The coordinator checks each name this way every few seconds (5 seconds by default).

### 4.3 Requests and answers

Requests on one connection go one at a time: send a request, read the whole answer, and only then send the next. To do several things at once, use several connections.

A request:

```json
{"op": "<operation name>", "args": { … }}
```

The answer is one of these two (except for `generate`, see 4.5):

```json
{"ok": <result>}
{"error": "<kind>", "message": "<explanation for people to read>"}
```

Kinds of `error`:

| Kind | Meaning | The connection afterwards |
|---|---|---|
| `AgentError` | The device cannot do what was asked right now (not loaded, position does not match, wrong arguments, weights not on the allowed list, some other error while doing it) | Usable as usual |
| `EngineError` | The engine refused (for example, this job has nothing remembered) | Usable as usual |
| `NoSeat` | Every seat of the slot this work would take is held by other work. Nothing is wrong with the job, and it can go on once that work ends | Usable as usual |
| `NoRoom` | The device has no memory left for this job now. Nothing is wrong with the job, and it can go on when there is room, or on another device | Usable as usual |
| `NotOffered` | The engine never does what was asked (for example, a device that only takes the highest-scoring token is asked to sample: the whole-number engine samples by temperature and seed since 2026-12-01, but a phone App not yet rebuilt still does not); any other device with the same engine would answer the same, so it is the request that must change (added 2026-11-28; older code receiving it treats it as a connection error) | Usable as usual |
| `CannotTakeBack` | This job cannot be taken back only partway: it has a layer that keeps a matrix (see `matrix` in section 5), and can only be taken back whole (read again from the start) or not at all. Or it cannot be taken back that far: it has a layer that looks at its last positions only, on a device that keeps just those, or brought from such a device to one that keeps every position (see `layer` in section 5), and can be taken back only as far as what is kept, or what came, reaches, or whole. The asking side decides what to do (added 2026-12-03; older code receiving it treats it as `TransportError`) | Usable as usual |
| `NotImplementedError` | This device's engine cannot do this | Usable as usual |
| `TransportError` | This device had to hand something to another device but could not reach it | Usable as usual |

A kind it does not know is handled as `TransportError`.

Other rules:

- **An unknown operation** gets `NotImplementedError` (`unknown request: …`; before 2026-12-02 it was `AgentError`).
- **Extra arguments**: `run` refuses them (`AgentError`); other operations ignore them. (The implementation does this; it is not a rule. New implementations should always ignore unknown arguments, unless they change the meaning.)
- **A broken frame** (not shaped like a request, a description that is not a valid value, an unknown `$` kind): the device does not answer and just closes the connection.
- When the device's answer contains something that cannot be sent (for example a non-finite number), it answers `AgentError`, and the connection stays usable.
- **Weights must be on the allowed list**: every weights name mentioned in a request (whatever value it appears in) must be on the list given when the device started; otherwise the answer is `AgentError` (`weights not allowed on this device: …`). A request never carries an address; a device never downloads or opens anything off the list because of a request.
- **No request is ever sent again automatically.** If an answer is lost on the way, the side that sent the request does not know whether the thing was done. What protects it is that every pass carries a position (`at`, section 6): a repeated or skipped pass is refused instead of quietly being counted at the wrong place.
- **Time limits**: a device sets no limit while waiting for the next request. The 30-second limit covers only "reading a frame that has started to arrive" and "sending a frame": stuck on either for 30 seconds, it gives up on that connection. The time a device spends computing or waiting (`assign` loading a model, `idle` waiting for work to stop) does not count; no bytes are moving then anyway. The requesting side waits 30 seconds by default; `assign`, `give_state`, `numerics`, `time_layers`, `time_concurrency` `told_of` and the training operations wait 1800 seconds (a very large model may have to load); `loading` waits 5 seconds; `run`, and `generate` up to its first token, wait 30 seconds plus 0.1 seconds for each position to read, and `run_in_order` adds its `wait_for` once for each device it goes through; `idle` waits "its own `wait` plus 30 seconds".
- When a connection's state is unclear (a timeout, something bad read), the requesting side closes it and does not use it again.

### 4.4 One device reaching another

Device A wants to hand something to device B: A opens a new connection to the meeting point, and after the handshake the first frame is

```json
{"to": "<B's name>"}
```

The meeting point takes one of B's waiting connections (waiting at most 5 seconds) and answers

```json
{"ok": true}
```

After that it carries the contents of the two connections across to each other unchanged, until either side ends (when one side ends, the other is closed too). From then on A and B act as if directly connected: A sends request frames and B answers. If B cannot be found, the meeting point answers `{"error":"TransportError","message":"…"}` and closes the connection.

The meeting point sees plain text while relaying (see section 2).

### 4.5 `generate`: a stream of answers

The answer to `generate` is zero or more

```json
{"token": <integer>}
```

and it ends with one of these two:

```json
{"end": true}
{"error": "<kind>", "message": "…"}
```

- An error can come **after** some tokens have already been sent.
- **While it runs, the requesting side must send nothing.** Each time the device sends a token it checks whether the other side has done anything: if the other side closed the connection or sent any bytes at all, it is taken as "nobody is listening", and the device stops at once without sending `end`. The part already written is still remembered on the device.
- So to stop early, **close this connection**. To find out how far that job read afterwards, wait for it to stop with `idle`, then ask with `tokens_read`.
- After a normal end (`end` received) or an end with `error`, the connection can be used again.
- When the work is stopped by `stop`, `cancel`, a `drop` with `stop`, or a new `generate` with `at` for the same job, the stream **ends with `{"end": true}`**, just as when it finished writing; to know how far it wrote, count the tokens received, or ask `tokens_read`.
- After stopping because the other side did something, the device should close this connection (the bytes the other side sent have already put the frames out of alignment). Between the other side closing and the device noticing, a few more tokens may have been written; there is no guaranteed limit.

## 5. Values

The description is JSON; an object with a `"$"` key is one of the kinds of value in the table below, and everything else is plain JSON. `v` is a list with fixed positions, in the order given in the table.

| `$` | Other keys | Meaning |
|---|---|---|
| `array` | `shape` (list of integers), `dtype`, `at`, `n` | An array: its bytes start at byte `at` of the raw data, `n` bytes in all |
| `bytes` | `at`, `n` | Bytes as they are (a file, or a folder packed as tar): starting at byte `at` of the raw data, `n` bytes in all. Used for the inputs and outputs of jobs that program units take and return; an old end never receives it |
| `part` | `v` = [`first_layer`, `last_layer`, `reads_tokens`, `gives_scores`] | Which part of the model |
| `ref` | `weights`, `part`, `v` = [`quantization`, `compute_dtype`, `version`] | The name of a model chunk |
| `sampling` | `v` = [`temperature`, `seed`], followed by [`top_k`, `top_p`, `presence`, `frequency`, `counted_from`] when a way of choosing other than temperature is asked for | How tokens are chosen |
| `output` | `hidden` (array or null), `tokens` (list of integers), `scores` (array or null), `read`; the pass that carries `allowed` has one more, `unmasked`: for each of the last positions, null or [the best token without the mask, its score, the chosen token's score] (scores are integers in units of 2^-12); when the last chunk produced a draft, one more, `drafts`: [the draft tokens, the confidence of each slot, the position the draft follows] | The result of one pass |
| `allowed` | `masks` (a list of uint8 arrays, one bit per "token the unit scores" in each, token t being bit t mod 8 of byte t÷8, lowest bit first; bits past the number of tokens are 0), `at` (one per last position: which entry of `masks` it points to, or null = no limit) | `run`'s `allowed`: which tokens each of the last positions may choose |
| `layer` | `k`, `v` (both arrays) | What one layer remembers for one job |
| `matrix` | `v` = [`matrix`, `share`, `coarseness`, `last`] (all arrays), `layout` (string) | What a layer that keeps a matrix remembers for one job (added 2026-12-03) |
| `state` | `read`, `layers` (a list of [layer number, `layer` or `matrix`]), `v` = [`weights`, `quantization`, `compute_dtype`, `version`]; a model with a token table has one more, `tables` (a list of [layer number, {`tail`, `last`}]); a model with attention layers that pick positions has one more, `chosen` (a list of [layer number, {`keys`, `filling`}]: the keys of each full group, int16; the sum of the group not yet full, int64; added 2026-12-05, such a job can only be taken back whole); a job with penalties has, in the chunk that chooses tokens, one more, `written` = [`counted_from`, the tokens from there on in position order] (added 2026-12-06, the tokens the penalties count; left out when there are none) | What one model chunk remembers for one job |
| `slot` | `v` = [`name`, `max_concurrency`, `memory_bytes`, `batch`], `chunks` (list of `ref`), `writable` (list of `ref`, may be left out), `room` (integer, may be left out) | One row of the assignment table |
| `settled` | `v` = [`chunk_id`, `job`, `kind`, `started`, `finished`, `outcome`, `tokens`, `read`, `first_token`, `seq`] | What one piece of work used |
| `update` | `v` = [`weights`, `base`, `positions`, `loss`, `quantization`, `compute_dtype`], `part`, `arrays` (a list of [name, array]) | A training update (training is on hold for now) |
| `map` | `items` (a list of [key, value]) | A mapping whose keys are not plain strings (see below) |

Rules:

- **An unknown `$`** is a bad frame; close the connection.
- **Mappings**: when every key is a string and no key is named `$`, the mapping is written as a plain JSON object; otherwise (for example when the keys are `ref`s) it is written as a `map`. So a plain object's keys cannot be named `$`.
- **Lists, pairs and sets** are always written as JSON lists. The order of a set has no meaning (the `chunks` of a `slot` are sorted before sending now, only so that they are written the same way every time).
- **Array bytes**: **little-endian**, row-major (the last dimension changes fastest), with no alignment or padding. `at` and `n` are relative to this frame's raw data. `n` must equal the product of the dimensions times the bytes per number, and `at + n` must not go past the raw data; otherwise it is a bad frame. Dimensions can be 0.
- **`dtype` accepts only the kinds in the table below**; anything else is a bad frame:

| `dtype` | Bytes per number | Notes |
|---|---|---|
| `float16` | 2 | IEEE 754 half precision |
| `bfloat16` | 2 | The 16-bit brain float, sent as its own 16 bits (the high 16 bits of a single-precision float) |
| `float32` | 4 | IEEE 754 single precision |
| `int16` | 2 | The keys and values each layer remembers in a whole-number model (added 2026-11-28; older code meeting it refuses it as a bad frame rather than reading it wrong) |
| `int32` | 4 | |
| `int64` | 8 | |
| `uint32` | 4 | |
| `uint8` | 1 | The masks of allowed tokens (`allowed`'s `masks`) |
| `bool` | 1 | 0 or 1 |

### What each value means

**`part`**: the layers from `first_layer` (included) to `last_layer` (not included); a `last_layer` of null means up to the last layer. `reads_tokens`: whether this chunk has the table that "turns token ids into the first hidden state"; `gives_scores`: whether it has the layer that "turns the last hidden state into scores". The whole model is `[0, null, true, true]`.

**`ref`**: it is the same model chunk only when all five are the same: `weights` (the name of the weights, which is the name on Hugging Face), `part`, `quantization`, `compute_dtype`, `version`. The defaults of the last three are `""`, `""`, `"base"`, and the front currently always sends the defaults (how the weights are quantized is decided by the weights' name).

**The last five items of `sampling`** (added 2026-12-06): written only when a way of choosing other than temperature is asked for, so a frame that uses only temperature is the same as before, with just two items. Python devices from earlier versions refuse seven items as a bad frame rather than ignoring the last five and sampling anyway; by its code the Swift device refuses them too (not tried). The front sends the seven-item form only to devices whose `ops` list `narrowed`. With penalties, a pass that does not give `counted_from`, or a pass where the chunk that gives scores got only hidden and no tokens (an earlier-version device on the way did not hand them down), is refused by the device before reading, instead of sampling as if nothing had been written. `top_k` is an integer ≥ 1 or null (no limit); `top_p` is an integer in units of 2^-16, from 1 to 65536, or null (keep all); `presence` and `frequency` are integers in units of 2^-12 (the unit of scores), within plus or minus 32768; `counted_from` is a position or null: penalties count only the tokens read from position `counted_from` on, that is, those this answer wrote, not the prompt. With penalties it must have a value. The rules and their order (take off the penalties first, then mask out what is not allowed, then keep the top few, then compute the weights, then take the cumulative probability) follow "choosing a token by chance" in `reference/integer_spec.py`. Sent only to devices whose `ops` list `narrowed`.

**`sampling`**: with a `temperature` of 0 the highest-scoring token is taken, and `seed` is null. Above 0, `seed` must be an integer, and the token chosen **depends only on the seed and the position**, not on what other jobs are in the same computation. The position is decided by how many tokens this job has already read (the prompt included). Whole-number engines all follow "choosing a token by chance" in `reference/integer_spec.py` (the random number is Philox4x32-10, keyed by the seed and counting the position) and draw the same token. The floating point engines (MLX, PyTorch) each use `(seed × 1000003 + position) mod 2^63` as the seed of their random numbers, but after that each uses its own random number generator (MLX's `mx.random.categorical`, PyTorch's `torch.multinomial`), **so there the result of sampling belongs to the engine, and different implementations will not sample the same token**. Which one is taken when scores tie also belongs to the engine there; the whole-number engines take the one with the lowest number.

**`output`**: the model chunk that gives scores returns `tokens` (the token chosen at each of the last `last` positions) and `scores` (when asked for); the others return `hidden` (the hidden state for the next chunk). `read` is how many tokens of this job this chunk has read after this pass; the requesting side sends it back as `at` next time.

**`tables`** (since 2026-12-05): in a model with a token table (one that reads rows from a large table by token id and adds them into the stream; the Qwen4 kind), the layer before the token table (`table_before`, layer 1 in the real model) keeps two things besides its own `layer` or `matrix`: `tail` is the last few positions the token table step read (shape [(taps − 1) × size, stream width], int16, earliest first; the number of positions is fixed and does not change with how many tokens were read), and `last` is the last tokens read (shape [size − 1], int64; when the start of the text is too short, it is filled with the end-of-sentence token). Both are in `tables`, keyed by that layer's number; a model with no token table does not send this field. When the receiving side's model has a token table but the state has no `tables`, it refuses rather than treating the job as starting there. Such a job, like `matrix`, can only be taken back whole or not at all.

**`state`, `layer` and `matrix`**: `read` is how many tokens were read; the layer numbers in `layers` are layer numbers in the whole model. A layer that looks back at every position (ordinary attention) is a `layer`: `k` and `v` are that layer's keys and values, which grow with the tokens read and can be cut back to any length. A layer that looks at its last positions only (the sliding-window layers of Gemma 4) may come with fewer: a device that keeps only those positions and a few more sends the last ones it still has, the earliest first, so the second dimension of `k` and `v` is at most `read` and at least what the next position looks at (the window less one, or `read` if that is less); a job that came so, or that stands on such a device, is cut back only as far as those positions reach (`CannotTakeBack` past that). Code that knows only "every position is there" refuses such a `layer` by its shape. A layer that does not look back but keeps a matrix instead (linear attention of the Qwen3.5 kind, where three layers in four are of this kind) is a `matrix`: each head's matrix, the scale the matrix's numbers are counted in, its current coarseness, and the values of the last few positions that came into this layer (this layer's short convolution reads them); in the whole-number engine the types are, in order, int32, int64, int64, int16. `layout` says in words how the matrix's numbers are laid out: in the whole-number engine it is now `"heads, values, keys"` (shape [heads, value width, key width], one head's matrix one value column after another). When keys and values have the same width, the two layouts have the same shape but different bytes, so the receiving side refuses a different layout and does not rely on the shape to tell. A `matrix` is the same size however many tokens were read, and does not keep what it looked like at each token, so a job with such layers can only be taken back whole or not at all (`CannotTakeBack`). Older code receiving a `matrix` treats it as a bad frame; it also cannot load a model with such layers, so it is only sent when both sides hold such a model, and so both run new code. **Their shapes and number types belong to the engine** (in the MLX engine it is mlx-lm's key-value cache, cut to the length actually read), so moving state only makes sense between instances of the same implementation; the four strings in `v` are there to refuse state that is "not the same model", and are not enough to tell two implementations apart.

**`hidden` and `scores`**: `hidden` has the shape [1, number of tokens, hidden width], and its type is the type that model chunk computes in; `scores` is `float32` of shape [number of positions, vocabulary size] (the number of positions is the request's `last`). (Read from the current MLX engine; the implementation does this.) When the model is split between two devices, the first one's `hidden` is handed to the second as it is, so the two must use the same type, and under the current rules the two must first pass the tolerance test.

**`slot`**: `name` is this row's name (it cannot repeat on one device); `max_concurrency` is how many pieces of work run at once; `memory_bytes` can be null; `batch` must be true or false: when true, the jobs writing on the same row share every pass. `chunks` are the model chunks this row may use. A row does not say how much memory each model chunk needs: several chunks of the same model share layers and their sizes cannot be added up, so the device works it out itself (`size_of`). `room` (added 2026-12-04) is the most positions a job started on this row takes, the prompt plus the tokens written, including what later rounds read on top; the coordinator plans each seat's memory by it and also refuses longer prompts, so what goes in is the front's context. Without this key, the device follows its own default (for the whole-number engine, the unit's `--context` at start). It is a hint old devices can ignore: a device that ignores it runs on its own default, just as before this key was added, so no version bump is needed; a device that receives it must return it unchanged in `table`. It must be an integer greater than 0.

**`settled`**: `kind` is `generate` or `run`; `outcome` is `done`, `cancelled` or `failed`; times are on the device's own clock (seconds, floating point), and can only be compared with each other, not with another device's clock; `first_token` can be null; `seq` is this device's running number.

### More examples

<!-- frame: probe -->
```json
{"op":"table","args":{}}
```
```hex
0000001800000000000000007b226f70223a227461626c65222c226172677322
3a7b7d7d
```

<!-- frame: generate -->
```json
{"op":"generate","args":{"chunk_id":"job-0#1","ref":{"$":"ref","weights":"mlx-community/Qwen2.5-0.5B-Instruct-4bit","part":{"$":"part","v":[0,null,true,true]},"v":["","","base"]},"job":"job-0","tokens":[151644,872,198],"max_tokens":4,"sampling":{"$":"sampling","v":[0.0,null]},"stop":[151645],"at":null}}
```
```hex
0000013000000000000000007b226f70223a2267656e6572617465222c226172
6773223a7b226368756e6b5f6964223a226a6f622d302331222c22726566223a
7b2224223a22726566222c2277656967687473223a226d6c782d636f6d6d756e
6974792f5177656e322e352d302e35422d496e7374727563742d34626974222c
2270617274223a7b2224223a2270617274222c2276223a5b302c6e756c6c2c74
7275652c747275655d7d2c2276223a5b22222c22222c2262617365225d7d2c22
6a6f62223a226a6f622d30222c22746f6b656e73223a5b3135313634342c3837
322c3139385d2c226d61785f746f6b656e73223a342c2273616d706c696e6722
3a7b2224223a2273616d706c696e67222c2276223a5b302e302c6e756c6c5d7d
2c2273746f70223a5b3135313634355d2c226174223a6e756c6c7d7d
```

<!-- frame: token -->
```json
{"token":40}
```
```hex
0000000c00000000000000007b22746f6b656e223a34307d
```

<!-- frame: end -->
```json
{"end":true}
```
```hex
0000000c00000000000000007b22656e64223a747275657d
```

<!-- frame: error -->
```json
{"error":"AgentError","message":"out of step on job-0: expected position 3, this chunk is at 5"}
```
```hex
0000006000000000000000007b226572726f72223a224167656e744572726f72
222c226d657373616765223a226f7574206f662073746570206f6e206a6f622d
303a20657870656374656420706f736974696f6e20332c207468697320636875
6e6b2069732061742035227d
```

An answer with an array (`run` on a model chunk that gives no scores; the hidden state is a 1×1×4 `float16` with the values 1.0, 2.0, -1.0, 0.5):

<!-- frame: hidden -->
```json
{"ok":{"$":"output","hidden":{"$":"array","shape":[1,1,4],"dtype":"float16","at":0,"n":8},"tokens":[],"scores":null,"read":3}}
```
```hex
0000007e00000000000000087b226f6b223a7b2224223a226f7574707574222c
2268696464656e223a7b2224223a226172726179222c227368617065223a5b31
2c312c345d2c226474797065223a22666c6f61743136222c226174223a302c22
6e223a387d2c22746f6b656e73223a5b5d2c2273636f726573223a6e756c6c2c
2272656164223a337d7d003c004000bc0038
```

An assignment table (`assign`):

<!-- frame: assign -->
```json
{"op":"assign","args":{"slots":[{"$":"slot","v":["small (guesses)",1,null,false],"chunks":[{"$":"ref","weights":"small","part":{"$":"part","v":[0,null,true,true]},"v":["","","base"]}],"writable":[]}]}}
```
```hex
000000c900000000000000007b226f70223a2261737369676e222c2261726773
223a7b22736c6f7473223a5b7b2224223a22736c6f74222c2276223a5b22736d
616c6c20286775657373657329222c312c6e756c6c2c66616c73655d2c226368
756e6b73223a5b7b2224223a22726566222c2277656967687473223a22736d61
6c6c222c2270617274223a7b2224223a2270617274222c2276223a5b302c6e75
6c6c2c747275652c747275655d7d2c2276223a5b22222c22222c226261736522
5d7d5d2c227772697461626c65223a5b5d7d5d7d7d
```

## 6. Operations

`ref` is a model chunk, `job` is the name of a job (a string, chosen by the coordinator), and `chunk_id` is the name of this piece of work (a string, which cannot repeat on one device at the same time). Where no result is written, the result is null.

### What every device must do

| Operation | Arguments | Result and rules |
|---|---|---|
| `table` | none | This device's current assignment table (a list of `slot`). **Must always be answerable within 2 seconds** (section 4.2) |
| `assign` | `slots` | Replace this device's whole assignment table with this one, then move toward it: model chunks no longer on the table take no new work, and leave memory once the work in hand is done (what they remember for each job goes with them); chunks newly on the table are loaded in the table's order when there is enough memory; chunks listed again before they left are not loaded again. **It answers only after everything that can be loaded now is loaded**, so it may take a long time. When it answers, some chunks may still be waiting for memory (old chunks still have work in hand and have not left): they load by themselves when the old work ends; asking them to do anything before that is refused (`chunk is still waiting for memory`), and `live`'s `waiting_for_memory` shows them. Cases where `assign` itself is refused: repeated row names, or the whole new table does not fit this device's limit (in these two the table stays the same); a load failed (`could not load …`; the table has been replaced by then) |
| `loading` | none | How far the chunk being loaded has got: `{"done": bytes already in memory, "total": all the bytes}`; null when nothing is loading, or when the engine does not say. It does not wait for `assign`: it answers as usual while loading, and the front uses it to work out progress while a model warms up. Earlier versions do not know this request (they answer `NotImplementedError`), and then the front takes the progress as unknown |
| `size_of` | `refs` | How many bytes these model chunks need on this device when loaded together (an integer). Loads nothing |
| `told_of` | `ref` | Only from a device that says `whole_model_only` (added 2026-12-20): {`bytes`, `positions`, `scored`}: what the whole model takes here, the most positions a job may fill (null: nothing fixes it), and how many tokens it scores (null: it does not choose among allowed tokens). Loads nothing. Other devices answer `AgentError` |
| `numerics` | `ref` | Two strings, [`implementation`, `precision`]: what this chunk is computed with here, and at what precision. May need to read the weights file. **See the note below** |
| `live` | none | The device's current state (table below) |
| `drop` | `job`, `ref` (may be null: every chunk), `stop` | Forget a job. Refused while the job still has work running, unless `stop` is true: then that work is cancelled and the job is forgotten once it ends, without making the requesting side wait |
| `stop` | `job`, `ref` (may be null) | Make a job's work stop after the current token, but **keep remembering** the job |
| `idle` | `job`, `ref` (may be null), `wait` (seconds) | Wait until this job has no work running here and answer true; answer false if that does not happen within `wait` seconds |
| `tokens_read` | `ref`, `job` | How many tokens of this job this chunk has read (an integer) |
| `cancel` | `chunk_id` | Make one piece of work stop after the current token. Work that has already ended or does not exist is not an error |
| `settled_since` | `seq`, `limit` | `{"records": [settled…], "next": integer, "total": integer, "missed": integer}`: up to `limit` settlement records starting at number `seq`, oldest first. Reading deletes nothing |
| `time_layers` | `weights`, `total_layers`, `options` | The device measures itself (explained below) |

**`numerics` decides who can stand in for whom.** When two devices report the same two strings, the coordinator treats them as "computing the same", so they can stand in for each other, continue each other's work, and be split on the same line without further testing. So **the first string must name the implementation**, not just the library: the current values are `mlx/metal` (Python's MLX on Metal) and `torch/cpu`, `torch/mps`, `torch/cuda`, `transformers/<device>` (such as `transformers/cuda`), and `whole numbers` (every whole-number core, the phone's too, since they all compute the same numbers). Another implementation, even one also built on MLX underneath (for example Swift's mlx-swift), **must report a different string** (for example `mlx-swift/metal`) until how far it differs from the existing implementation has been measured. The second string is the precision the weights are stored in, for example `float16`, `bfloat16`, `float32`; quantized MLX weights report the type of their tensors that are not quantized, and for `whole numbers` it is made from what the model file holds.

**The result of `live`** is an object:

| Key | Value |
|---|---|
| `device` | The device name |
| `loaded` | `map`: loaded `ref` → number of bytes |
| `draining` | List of `ref`: no longer on the table, not yet out of memory |
| `waiting_for_memory` | List of `ref`: on the table, not yet loaded |
| `failed_to_load` | `map`: `ref` → reason |
| `owner` | `{"checked": false}`, or `{"checked": true, "available": number}` (how much the machine's owner leaves us) |
| `running` | A list, each item `{"chunk_id", "job", "chunk": ref, "kind", "tokens_so_far"}` |
| `free_memory_bytes` | The memory limit given to this system minus what the engine has already used |
| `device_room_bytes` | The most weights plus job memory this device itself can hold, regardless of how much the owner lends: on a graphics card, the card's total minus what other programs use (the desktop, this process's CUDA runtime) minus the 256 MiB it never takes. Recorded passes that are replayed are not subtracted, because they step aside for weights and jobs. `null` when it cannot say (processors, MLX); units from before 2026-12-04 do not send it |
| `device_room_by_context` | `map`: weights' name → { positions of text → bytes }: `device_room_bytes` where jobs are to read texts that long, for each model the unit has had open. Reading a long text takes room on a graphics card beside weights and job memory (the largest pass the read makes), more as the text is longer, so the figure falls with the length and can be 0. The lengths are 2,048, each twice the last, and last the most the model reads; a length between two goes by the longer one, and a length past the last does not fit. A model the unit has not had open is not in the map: `device_room_bytes` is then all there is to go by. `null` when the engine says no such thing (processors, MLX); units from before 2026-12-16 do not send it |
| `job_memory_bytes` | `map`: `ref` → { job name → number of bytes } |
| `measured_at` | The device's clock |

When placing work, the coordinator uses `free_memory_bytes` plus the sum of the entries in `loaded` ("how much this device could give if the table were replaced as a whole"), but no more than `device_room_bytes`. This is because on a 12 GB card that also runs a desktop, when the owner lends 11 GiB, only about 10 GiB is actually left on the card. Placement uses only 90% of what is lent, keeping the rest for things it did not count; `device_room_bytes` can be used whole, because when the device gives this number it has already taken off what it needs while computing (what the card keeps aside for each pass) and what it never takes, and taking another 10% off would subtract twice. So what a device can hold is the smaller of "90% of what is lent" and "`device_room_bytes`" (since 2026-12-07; before that it was the smaller of the two, then 90% of that, so a 12 GiB card reporting 7.3 GiB could hold only 6.6 GiB).

**The result of `time_layers`**:

| Key | Meaning |
|---|---|
| `ms_per_layer` | How many milliseconds one more layer takes |
| `ms_per_pass` | The fixed cost every pass pays |
| `ms_to_score` | How much more, beyond the cost of one pass, it takes to choose a token from the last hidden state |
| `state_bytes` | How many bytes one layer remembers per job for each token read (counting only layers that look back and keep every position, averaged over each layer of the probe) |
| `job_bytes` | How many bytes one layer remembers per job however many tokens it reads (layers that keep a matrix, and layers that keep only their last positions, counted as the most they come to hold; averaged over each layer of the probe); not sent when there are no such layers, and then taken as 0 (added 2026-12-03) |
| `positions` | For this model on this device, the most positions one job can take (an integer: how many entries the position table of the whole-number model file has); not sent when there is no fixed limit (added 2026-12-04; since 12-04 Python devices really send it too, before that only the phone did). When laying out, the coordinator leaves out devices with fewer positions than its context and says why: if one were placed, every job of that model would be refused (`slot`'s `room`) |
| `pieces` | Sent as true when reading a prompt in several passes gives exactly the same written tokens as reading it in one pass (the whole-number engine); floating point engines do not send it, and it is taken as false (added 2026-12-04). Only when every device on the main line says true does the coordinator read long prompts in pieces and report progress after each piece |
| `scored` | Sent only by devices that choose among allowed tokens: the number of tokens this model scores (the number of rows of the scores table, not the tokenizer's count); each mask in `allowed` has that length, and ids the tokenizer does not have are set to 0 (added 2026-12-05) |
| `table_before` | Sent only for models with a token table: the number of the layer before the token table is added into the stream (1 for the real Qwen4). Placement puts layers 0 through this one (included) on the same device, in the chunk that reads tokens, and only on devices that compute the token table (added 2026-12-05) |
| `computes_table` | Sent as true when this device's engine computes the token table step (the processor's whole-number cores); graphics card cores and floating point engines do not send it, and it is taken as false (added 2026-12-05) |
| `takes_back` | Whether a job can be taken back only partway, any number of tokens at any time; false when there are layers that keep a matrix, or layers that look at their last positions only and keep just those, and then the coordinator does not have this model guess for another, and keeps each of its jobs as it stood when its prompt was read (how far such a job is taken back is `goes_back`). Not sent when true (added 2026-12-03) |
| `given_back` | Sent only where it is not any number: how many of the last positions of a pass a job gives back to the next pass (the guesses that did not hold); the coordinator guesses no more than this in a pass. 64 on the processor's whole-number cores for a model with layers that keep a matrix or only the last positions they look at; 256 on the graphics-card core for a model whose layers keep only the last positions they look at (as many as a pass reads there; said since 2026-12-16, any number before) |
| `goes_back` | Sent only where it is some (not any number, and not none): how many tokens a job at rest can be taken back, counted from the furthest it has read (`rewind`, `fork` with `upto`). 64 on the processor's whole-number cores for a model whose layers look at their last positions only and keep just those, 256 on the graphics-card core (since 2026-12-16; it kept every position before, and said any number). A model with layers that keep a matrix goes back none, which is what not sending it reads as when `takes_back` is false. The coordinator starts a later job from a kept one only where the new prompt shares all of it but so many tokens, and still meets `CannotTakeBack` where the kept job had been taken back before, or had been moved from a device that keeps fewer of those positions to one that keeps more (the graphics-card core, which holds of such a job no more than came). A coordinator that does not know this key uses a kept job only where all of it is shared (added 2026-12-14) |
| `after_wait` | Sent where it was measured: a list of [milliseconds idle before a pass, how many times slower that pass is], for a device that slows down while it waits |
| `read_ms_per_position`, `read_ms_per_pass` | Sent where it was measured: reading a prompt 512 positions a pass, how many milliseconds one position takes in one layer, and what such a pass costs whatever the layers |
| `read_not_timed` | Sent where reading could not be measured: what the device said when it turned the reading away (after 1.10.1) |
| `drafts` | Sent as true when the chunk that gives scores has a guessing layer of its own |
| `draft_state_bytes`, `draft_job_bytes` | Sent with `drafts`: how many bytes that layer remembers per job for each position read, and per job however long its text |
| `hidden_bytes` | How many bytes the hidden state of one token is |
| `samples` | An object: every raw time of every kind of measurement (milliseconds) |

The coordinator uses it to estimate "this device writing one token alone" = `ms_per_pass + number of layers × ms_per_layer + ms_to_score`. The Python way is to add probe rows to the assignment table for a while (three chunks: layer 0 only, the first few layers, and scores only), run each a few times and take the fastest, then put the table back when done. **What is fixed is the meaning of these numbers, not the method**: an implementation that cannot run only a few layers can measure "the whole model writing one token" and divide it in proportion, as long as the sum above is the time it really takes to write one token. `options` may now carry `layers` (how many layers the deep probe has); ignore it if not known. `state_bytes` and `job_bytes` are averages over the probe's layers, so both kinds of layer in the model must fall inside the probe: for a model of the Qwen3.5 kind, with three matrix layers to one layer that looks back, the probe needs at least 4 layers (the default is half the model, which is enough); if it is too shallow, what the looking-back layer remembers is counted as 0. The device's table can change for a while during measuring, and must be the same as before once measuring is done.

### Devices that write (holding the whole model, or as the one that guesses ahead)

**`generate`**: arguments `chunk_id`, `ref`, `job`, `tokens` (list of integers), `max_tokens`, `sampling`, `stop` (list of integers), `at` (integer or null). For the answer, see 4.5.

- Read `tokens`, then write at most `max_tokens` tokens; after writing one of the tokens in `stop`, end early (that token is still sent).
- The device remembers this job: when `generate` comes again for the same `job`, `tokens` only needs to carry **the tokens it has not read yet** (see "How positions are counted" below).
- While writing, it takes one seat of that row, until the last token is taken, the other side stops listening, or the work is cancelled. The part written is remembered however it ends. With no free seat it refuses (`has no free seat`).
- **With `at`, the job is set straight first**: the work running on this chunk for this job is stopped first, and the device waits for it to end (at most 30 seconds); then the job is taken back to "read `at` tokens", and `tokens` is read from there. In one request this says "you went wrong after token `at`; the text goes on like this". If the job has not read as far as `at` yet, it refuses. This is mostly what a device that guesses ahead receives.

**How positions are counted (`at`, `tokens_read` and `output`'s `read` are all this number)**: a job's position is how many tokens this chunk has **read in**. A written token counts as read only once it is "read in to write the next token", so **the last token written has not been read yet**. Measured on a real engine: after reading a prompt of 3 tokens and writing 4 tokens, `tokens_read` is 6 (not 7); when the same job then does `generate` again, the first of `tokens` must be the last token just written, and only after it come the new tokens. The same goes with `at`: `at` means "you read the first `at` tokens of the text right", and `tokens` starts from token `at` of the text (counting from 0).

### Devices that compute a section (holding some layers of the model, checking guesses, being read again to check)

**`run`**: one pass. Arguments `chunk_id`, `ref`, `job`, and:

| Argument | Default | Meaning |
|---|---|---|
| `tokens` | null | The tokens to read (for a model chunk that reads tokens) |
| `hidden` | null | The hidden state to read (for a model chunk that does not read tokens). Give one of `tokens` and `hidden` |
| `rewind` | 0 | Take this job back this many tokens first |
| `last` | 1 | Return the tokens chosen at the last this many positions |
| `sampling` | temperature 0 | How to choose |
| `with_scores` | false | Whether to return the scores as well |
| `then` | [] | A list of [device name, `ref`]: the hidden state this chunk computes is handed straight to that chunk on the next device, and so on down, and only the last device's answer comes back. A device name can only be a name, never an address; the device finds the other one the way 4.4 describes |
| `at` | null | If given, after taking back `rewind`, this chunk must have read exactly `at` tokens of this job, or it refuses (`out of step on …`) |

The result is an `output`. Checking guesses is this operation: `rewind` the ones guessed wrong, `tokens` carries "the settled tokens plus a few guesses", and `last` asks for the token each of those positions would choose.

**`run`'s `allowed`** (added 2026-12-05): which tokens each of the last `last` positions may choose (the `allowed` above). It is sent only to devices whose `ops` list `allowed`, and only the chunk that gives scores (when handing down with `then`, the last device) chooses by it; if the number of masks or their length is wrong, a bit past the number of tokens is not 0, or a mask allows no token at all, the pass is refused before the job's memory is touched. When the last device cannot choose this way, the coordinator does not send it, and does not quietly change it to no limit either. When reading again to check, each pass has at most 64 masked positions (on a card unit, each such position has to move a row of scores back to the host).

**`run` with both `tokens` and `hidden`** (added 2026-12-06): when `sampling` has penalties, a pass handed down with `then` hands down, besides hidden, the tokens of the positions this pass read, because the penalties count written tokens, and the last device, which chooses the token, receives only hidden. Devices in the middle only hand them down and do not give them to their own engine; the chunk that gives scores computes from hidden and uses the tokens only for counting. Passes without penalties do not carry them.

**`run`'s `draft` and `sure_above`** (added 2026-12-08): for models whose last chunk on the line carries the model's own guessing layer (MTP). `draft` is an integer: the most draft slots this pass asks for; 0 means this pass wants none (the guessing layer still reads this pass). Whenever `draft` is given, a hand-down with `then` also carries this pass's tokens, because the guessing layer reads the token ids on every pass; devices in the middle only hand them down and do not give them to their own engine. `sure_above` is an integer from 0 to 65536: when the confidence in the best token (its probability within the top ten) is below this, guessing stops and goes no further; 0 means never stop. The `drafts` in the answer's `output` are [the draft tokens, the confidence of each slot, a position]: once the job has read the token this pass chose, plus the guessed tokens as far as they are right, it will stand at this position, and the first draft is the token for the next position. If the position the coordinator works out differs from it, the drafts are thrown away. If a device on the way does not list `draft` in `ops`, the coordinator does not send it (earlier devices refuse the pass when they see an extra argument), and the pass reads as before, with no draft. When the chunk that gives scores receives only hidden and no tokens, the engine produces no more drafts for that job from then on, rather than refusing the pass.

**`run_in_order`** (added 2026-12-04): the same as `run`, with one more argument, `wait_for` (seconds). When a pass with `at` arrives and this chunk has not yet read up to `at` (the sections before it are still on this device or have not arrived), it waits for those ahead to be read before computing, for at most `wait_for` seconds; if this job is `stop`ped or `drop`ped while it waits, it gives up at once (answering with an error). One that has read past it is still refused, and so is one that still has not read up to it when time runs out. When handing to the next device with `then`, the next device also uses `run_in_order` with the same `wait_for`. When the coordinator reads a long prompt, it uses this to let the devices read overlapping: the first device reads section k+1 as soon as it has handed section k on, and at most "the number of devices plus one" sections are on the way at the same time. A device receives it only when it lists `run_in_order` in hello's `ops`; when one device on a line does not list it, the coordinator goes on as before, sending the next section only after one section has gone through the whole line.

Others:

| Operation | Arguments | Result and rules |
|---|---|---|
| `rewind` | `ref`, `job`, `tokens` | Take the job back some tokens |
| `export_state` | `ref`, `job` | `state` |
| `import_state` | `ref`, `job`, `state` | This chunk takes over this job from this state |
| `fork` | `ref`, `job`, `as_job`, `upto` (may be left out) | On this device, copy one job's memory into another (`as_job`); after that each goes its own way, without going over the network. `upto` is how many tokens the new one has read. Models that keep a matrix or have a token table accept only an `upto` equal to the length already read (or none), and a model whose layers keep their last positions only accepts one no further back than those reach; otherwise they answer `CannotTakeBack` and leave no new job. An `as_job` that already exists is replaced. For "keeping the start that has been read" (added 2026-12-05; sent only when `hello`'s `ops` has it) |
| `give_state` | `ref`, `job`, `to` = [device name, `ref`], `as_job` (may be null) | Hand what this chunk remembers for this job straight to that chunk on another device (the name can be itself). The result is the number of bytes handed over. This device still remembers the job |
| `time_concurrency` | `ref`, `prompts`, `batch`, `counts`, `tokens`, `repeats`, `budget_ms` (may be left out) | `{"ms_per_token": {how many at once → milliseconds}, "samples": …}`: how long each token takes when writing several at once, measured by the device itself. `budget_ms`: from 4 at once on, stop trying more once each one's token takes longer than this many milliseconds; a device that does not know it only measures longer |
| `job_holds_by_layer` | `ref` | An object: a length in positions (as text) → a list of the most bytes a job that may read that many holds in each layer of the model; null where the engine cannot say. Loads nothing (added 2026-12-21; sent only when `hello`'s `ops` has it) |

### Training (on hold for now)

`train_step`, `evaluate` and `apply_update` exist, but the training line is stopped for now, and the version name (`version`) is computed by hashing how Python writes floating point numbers as text, which other languages cannot reproduce to get the same name. New implementations should answer `NotImplementedError` for now.

## 7. The least each role must do

Below is what was recorded during real runs on 2026-11-27: which requests the front sent to the device in each role.

| Role | Requests received |
|---|---|
| **Only guesses ahead** (holds only the small model) | `time_layers`, `size_of`, `numerics`, `table`, `live`, `assign`, `generate` (mostly with `at`), `stop`, `drop`, `idle` |
| **Whole model, does the writing** | Same as above, but `generate` without `at`; no `stop` |
| **Whole model, as a helper** | `time_layers`, `size_of`, `numerics`, `table`, `live`, `assign` (it was not its turn to write in that run; when it is, `generate`) |
| **Whole model, with another device guessing for it** | Adds `run` (with `tokens`, `last`, `rewind`, `at`) |
| **The first layers of the model** | `time_layers`, `size_of`, `numerics`, `table`, `live`, `assign`, `run` (with `tokens`, `then`, `at`), `drop`, `idle` |
| **The last layers of the model** | Same as above, but `run` carries `hidden` |

Not seen in these runs, but sent by the front in other situations: `tokens_read` (asking how far a job has read before taking it over), `settled_since` (reconciling), `cancel`, `give_state` and `import_state` (changing the cut point), `time_concurrency` (measuring the number of seats), and `run` with `with_scores` (the tolerance test).

So **a device that only guesses ahead** (the first compute role the phone has to fill) needs at least: the connection of sections 2 to 4; from section 5, `ref`, `part`, `sampling` and `slot` (reading), and `slot`, `ref`, `part`, `map` and `settled` (writing, for `table`, `live` and `settled_since`); the ten operations in the first row of the table above, plus `tokens_read`, `cancel` and `settled_since`, which those runs did not send but other situations do. The other operations on this page answer `NotImplementedError`. It does not need `array`, does not need to run only some layers, and does not need to pass the tolerance test (every token it writes is checked by another device), but `numerics` must still report its own implementation.

## 8. The person asking: the HTTP endpoint

The person asking uses none of the above. The front opens a separate HTTP port, in a subset of the OpenAI-compatible chat completions format:

- `POST /v1/chat/completions`, with the header `Authorization: Bearer <key>` (the key is `FJOTUR_KEY`, a different thing from the secret devices use), and a JSON body.
- Required fields: `model`, `messages`. Optional: `max_tokens` (or `max_completion_tokens`, but not both; when not given or given as null, the answer can keep writing until the context is used up, as in vLLM, and the front can set a default limit with `--max-tokens`; before 2026-12-09 the default was 512, and models with thinking turned on were often cut off halfway through thinking), `temperature` (default 0: the best-scoring token), `seed` (when the temperature is above 0), `top_k`, `top_p`, `presence_penalty`, `frequency_penalty`, `stop` (up to 4), `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning_effort`, `stream`, `stream_options`, `chat_template_kwargs`. Added by this project: `kind` (`interactive` or `batch`; only `batch` uses a separate guessing device, while a model with its own guessing layer uses it for both, except for an answer kept to a form), `equivalence`, `behind` (how many more of its batch the caller will send after this one), `machines` (the machines the request may go to, by name). Unknown fields are refused (400).
- When `stream` is true, the answer comes back in parts as `data: {…}\n\n`, ending with `data: [DONE]\n\n`.
- A wrong key gets 401; a wrong request gets 400; no device able to serve right now gets 503. When every seat is taken, the 503 has the code `busy` and a `Retry-After` header with the seconds to wait; when nothing serves the model, it has the code `not_served` (after 1.10.1).
- **By default it is unencrypted HTTP, listening only on the local address.** Given a certificate (`--http-cert`, `--http-key`), it is HTTPS; to listen on an address other than the local one a certificate must be given, or it does not start. Where the certificate comes from (a self-signed one has to be installed on the phone, or it can sit behind something that encrypts for you) is up to whoever deploys it.

## 9. Details: what people writing a device from this page alone have asked

On 2026-11-27 a reader who had never seen the code was asked to write a device from this page alone (section 11). Below are the places where it had to guess, each with the answer after checking the code.

**Channel**
- TLS is at least 1.2 too. Agreeing on another "ECDHE plus shared key" suite is also fine; no curve is specified. The server sends no identity hint, and if there is one it is ignored.
- It must accept the other side closing the connection with or without a TLS close notification first: reaching the end or an error is always taken as closed. Use 30 seconds as the limit for connecting and for the handshake.

**Frames**
- **The reading side must not depend on the order of keys, on whitespace, or on how numbers are written.** The examples on this page are what Python writes; other implementations need not match byte for byte. Floating point fields must accept both `0` and `0.0`; integer fields must be integers.
- The outermost level of a request must be an object. The bytes of arrays are placed in the order they appear in the description; the reading side looks only at `at` and `n`, and extra bytes nothing points to are not an error.
- A role that does not use arrays can set its own limit for raw data very small.

**Joining**
- `refused` is only ever the first frame on a connection. Whatever the reason, keep retrying (each connection waits its own 3 seconds).
- Names are case-sensitive. `id` is any string.
- When the meeting point closes a waiting connection (without any frame received), wait 1 second before opening another; do not reopen at once, or it turns into spinning.
- "Waiting" includes connections being opened and handshakes in progress. 3 is the current number; at least 2 are needed (one may be kept by the meeting point just for asking "are you there").
- When asked "are you there", only `{"ok": …}` counts as there; answering `error` does not.
- Before any `assign`, `table` answers an empty list. The first request a new device receives is usually an `assign` that clears it (replacing its table with the one on the coordinator's books, which is mostly empty); next come `time_layers`, `size_of` and `numerics`, which must be answerable before anything is loaded.

**Requests**
- Missing `args` is taken as empty; `args` that is not an object, a missing required argument, or an argument of the wrong type all get `AgentError` (`request is not well formed…`), without closing the connection. Only a broken `$` value itself (a `v` of the wrong length, for example) is a bad frame. The length of `v` is fixed; trailing items cannot be left out.
- First check whether the weights are on the list, then whether the operation is known. The list covers every weights name that appears in a request, including the `weights` written directly as a string in `time_layers`, and including ones that are only asked about (`size_of`, `numerics`).
- `message` is always there; it is for people to read, and the requesting side does not decide anything by its text.
- An operation this device does not know, whether it is on this page or not, answers `NotImplementedError`.

**Values**
- An empty mapping is written as `{}`; the reading side must accept both `{}` and `map` as mappings.
- A `slot`'s `memory_bytes` is this row's memory limit, and null means no separate limit; `writable` is for training (which chunks may be updated on this device), and a device that does not train still accepts it and returns it in `table`. A device that does not share passes can refuse rows whose `batch` is true.
- Two `part`s are compared field by field: `[0, null, true, true]` and `[0, number of layers, true, true]` are not the same chunk.
- `sampling`: with temperature 0, a `seed` given is ignored; a temperature above 0 with no `seed` is a bad frame (close the connection).
- `settled`: `tokens` is how many tokens this work wrote (or returned); `read` is how many tokens this work was told to read (for `generate`, the length of `tokens`); times are seconds from any starting point; `seq` starts at 0; when the other side hung up or the work was stopped, `outcome` is `cancelled`.

**Operations**
- `stop`, `drop`, `idle` and `cancel` meeting an unknown job is not an error (`idle` answers true); `tokens_read` answers 0 for an unknown job.
- In `generate`, `sampling` defaults to temperature 0, `stop` to empty and `at` to null; the rest must be given. The `stop` list only applies to written tokens.
- A `generate` with `at` first waits for the old work to end before starting, so one seat is enough.
- Whether `assign` fits is judged on the whole new table; the details are in that row in section 6.
- `size_of` answers 0 for an empty list. `numerics` does not need the chunk to be loaded.
- `time_layers`'s `total_layers` is given by the coordinator (it was told how many layers this model has); the keys of `samples` are not fixed.
- `live`: `tokens_so_far` is the number of tokens written; `running`'s `kind` is `generate` or `run`; a chunk on its way out is listed in both `loaded` and `draining`; `owner`'s `available` is an amount the device defines itself, and the coordinator does not use it now.
- `settled_since`: `next` is the number to ask from next time; `total` is how many records this device has settled so far in all; `missed` is how many records in the range you asked for are no longer kept (the device keeps only the most recent some). Ask until `next` equals `total`.

## 9.5 Versions and compatibility

Following the approach of Kafka's ApiVersions and TLS 1.3's `supported_versions`: each side says the range of versions it speaks, and the two use the newest version both speak.

- **Where it is said**: the first message on **every path into the meeting point** carries `wire` (newest) and `wire_oldest` (oldest): the greeting of devices and program units (section 4.1), every question from a machine's host agent (exchanging a credential, asking which models the pool serves, leaving, questions passed on to the driver), every question from the coordinator (`who`, `came`, `here`…), and the `to` for reaching a device (section 4.4); a device's greeting also carries `ops`. With no version in common, greetings and host agent questions get `refused`, coordinator questions and `to` get `{"error": "NoCommonVersion", "message": …}`, and all of them say which side should update. Anything that carries none is taken as version 1 (written before versions were stated). The meeting point checks only whether **its own leg** has a version in common, and records the range and the `ops` the device gave **unchanged**, reporting them in `who` (`wire` = [oldest, newest], `ops`); the version a host agent agreed is recorded in that machine's report (`wire`), so which versions are running out there can be seen.
- **The coordinator agrees with each device itself**: it uses the newest version both sides speak (coordinator and device are another pair, not meeting point and device). With no version in common, that device is not used, and the front shows "COULD NOT TAKE <name>: … update the app on …". When the process changes (a different `id`), it agrees again.
- **Every request** carries `v`: the agreed version, and the device answers according to that version. Devices that do not know `v` (written before version 1) ignore it.
- **What a device can do is said by the device** (`ops`, done the same way as LSP's capabilities and SSH's ext-info): requests not on the list are not sent by the coordinator, and are taken as not supported (`NotImplementedError`). Only old devices with no list are inferred from `wire.SINCE` (the version each request starts from; anything not listed is from version 1). A device receiving a request it does not know answers `NotImplementedError` (`unknown request: …`), not `AgentError`.
- **Rules**:
  - Only hints that "do no harm if the old side ignores them" can be added directly as new fields; things that break if the old side ignores them (for example time limits, budgets) are sent by the coordinator only when the device says in `ops` or its capabilities that it understands them (like JOSE's `crit`).
  - Adding a request: put it in `DEVICE_OPS`. Adding an argument to a request or changing its meaning: use a new request name, or bump the version and record it in `wire.SINCE`.
  - Machines that join as volunteers rarely update, so old versions are supported **until the reports no longer show any machine using them**, not just the one version before; to stop supporting a version, say so in the release notes.
  - When refusing, always say which side should update (by name, not "here").

## 10. Not decided yet

- **The whole protocol has only one version range.** A review (2026-12-02, three families in The Crucible) suggested splitting the requests between the meeting point and devices, the commands to jobs, and the host's questions into ranges of their own, so that a version change on one side does not drag the others along; there is still only one now, to be split when one of them really has to change.
- **The HTTP endpoint and the host's web API have no versions**, except the batches' part of the web API, which says its version in the header `X-Fjotur-Batch-API` ([web-api.md](web-api.md)). The OpenAI-compatible endpoint follows that specification; `/api/*` is our own, and if it has to change after going public, a version must be added first.

- **Sampling cannot be reproduced across floating point engines** (section 5). Whole-number engines have a common random number generator and sampling method, in `reference/integer_spec.py`; for two floating point engines to sample the same token at temperatures above 0, one would have to be specified for them too, and there is none now. Effect: different floating point engines cannot take over from each other halfway through a sampled answer, and cannot read each other's sampled answers again to check them.
- **The layout of state, hidden states and scores is written only as the current engine does it.** It must be settled before two implementations can move state to each other.
- **Waiting connections have no keepalive.** When something in between drops idle connections (mobile networks, some routers), waiting connections may die quietly; what is relied on now is the meeting point asking `table` every few seconds, but it asks on only one connection.
- **`time_layers` for implementations that cannot run only some layers**: section 6 gives a reading, and no implementation has followed it yet.
- **The encrypted channel on the iPhone**: on 2026-11-29 a handshake succeeded on a phone (section 11), with no TLS library of its own needed. The first time a phone connects to an address on the local network, the system asks the user whether to allow it; in that run the first attempt failed (Network is down) and succeeded three seconds later, presumably while waiting for this permission, so the device just retries as usual. A browser page cannot reach this layer and would need another kind of channel.
- **The meeting point sees plain text** (section 2.1). Before handing the meeting point to a party not fully trusted (for example a hosted one), the new protocol version's mode must exist first.

## 11. How far this document has been checked

- Frame examples: each is taken out of this document by a test, and encoded and decoded against the current `wire.py`.
- The requests each role receives: recorded on the device side during real runs on 2026-11-27 (section 7).
- The cipher suite agreed: read on a real connection the same day.
- **Apple's Network.framework can do the handshake** (the same day, this Mac, macOS; **not iOS**): `apple_handshake.swift` (an unpublished experiment script) puts the same key (the 32 bytes after SHA-256) in with `sec_protocol_options_add_pre_shared_key` and sets the highest version to TLS 1.2; against `apple_handshake_server.py` (an unpublished experiment script) (set up like the meeting point: 1.2 at most, only the ECDHE plus shared key kind of suite) the handshake succeeded, agreeing on exactly `ECDHE-PSK-CHACHA20-POLY1305`, and sending the greeting frame and reading back the refusal frame both worked. Suites the system knows but could not agree on: `0xD001`, `0xC037` (the server's OpenSSL does not offer them); `0xC035` (ECDHE-PSK-AES128-CBC-SHA) can also be agreed. So on Apple's systems no TLS library of one's own is needed, at least on macOS. **The client must add `0xCCAC` to the suite list itself**: the time only `0xD001` was added, the handshake against a server that accepts only this kind of suite failed, which shows the system's default list does not have the suite the meeting point accepts.
- **A device written from this page alone joined the real front** (the same day): a reader who had never seen the code was asked to write a device that "only guesses ahead" from this page alone, using only Python's standard library (the model was fake, and the tokens it wrote meant nothing). It connected to the real meeting point, was measured and taken in by the front, and placed as the one that guesses ahead; it answered 64 `generate` requests (every request had the `at` key; a few of them were null and not recorded) and nine other kinds of request; asking the same question once without guessing and once with, the 14B answered with the same text (the fake model's guesses all missed, and the main line wrote as usual). Its encoder reproduced all 8 example frames on this page byte for byte. It listed 72 places where it had to guess; the ones that were really wrong or would go wrong were: the position off by one (section 6, "How positions are counted"), how the 30-second limit was written, and three operations missing from the least that must be supported. All of these have been fixed on this page, and the answers to the rest are in section 9. That device is kept in `device_from_the_document.py` (an unpublished experiment script) and can be the starting point of a second implementation.
- **The second implementation: the Swift device** (2026-11-29, `phone/device/`, for phones): following this page, it joins the meeting point, answered every operation section 6 had that day except `time_concurrency` and training (it does not answer `loading`, `told_of`, `fork`, `run_in_order` or `job_holds_by_layer`, added since, and its `run` refuses `allowed`, `draft` and `sure_above`), and reports the same `numerics` as Python's whole-number device. On the Mac it was compared item by item with Python's whole-number device (the same answers and the same refusals), they split models with each other and moved state to each other, and it also joined the real front as a helper serving alone, as one read again to check, and as the one that only guesses; the details are in the "Phone" section of [joining.md](joining.md). The same day it also ran on a phone (connecting to the meeting point over the local network): as a helper reading answers again, serving alone, and only guessing, the answers were word for word the same as Python's device. The comparison found one place where this page and the code differed: section 9 says `generate`'s `sampling` may be left out, but the Python device then treated it as a missing argument; the code has been changed to follow this page.
- Combinations not tried: a device holding only the small model together with serving several models at once (`--also`) or spot checks (`--check-share`).
- Found and fixed along the way: a device holding only the small model used to be refused whole by the front (and the phone is exactly that kind of device).

