[中文](privacy.zh-TW.md)

# Computing your own data in the pool: how safe it can be

Last updated: 2026-11-30. This document answers one thing: whether the machine doing the computing can see the caller's inputs and outputs. Whether the result is correct (checking) and whether the process followed the rules are two other matters; this one covers only the third, privacy.

Labels: [Checked] means the original was read; [Summary] means only a summary or search results were read; [Computed] is my own arithmetic, not measured.

## Conclusion

The answer depends on which stage the pool has reached:

| Whose machines | What can be guaranteed | What can't be guaranteed | How |
| --- | --- | --- | --- |
| Your own | The data doesn't leave your own things; connections are encrypted (one certificate per machine, TLS pre-shared keys, `members.py`) | Your own machine being broken into | Already exists |
| People you know | Encrypted connections, revocable identity, work lands only on the machines `requires` names | The machine's owner can see what is computed on their machine (stated in app.md, "Who can see what") | Already exists; sensitive work is placed only on your own machines with `requires` |
| Strangers | The result is correct (hashes, spot checks) | Not seeing the input: **there is no cheap way today** | See the three paths below |
| Rented confidential-computing GPUs in data centers as pool members | Not even the machine's owner can see it (trusting the chip vendor and remote attestation) | Consumer Macs, GeForce cards and phones have no such environment | Must be built: attestation checks, sending sensitive work only to members that pass attestation |

So the honest answer to "how to compute your own data safely in the pool" is: **put sensitive data only on your own machines, machines of people you know, or data-center machines that pass remote attestation; a pool of strangers takes only work that isn't sensitive.**
The cryptographic path (the third one below) exists, but on a home network one token takes several seconds, so it only suits batch work that isn't urgent, and one of its premises is still unsolved.

## Paths that don't work (don't build them)

- **Permuting the order of the hidden dimensions, shuffling**: the vocabulary-matching attack of ICML 2025 recovers 97.6% to 99.9% of the input tokens from permuted intermediate values (Gemma-2-2B, Llama-3.1-8B);
  PermLLM, STIP and Centaur were all broken; compressing to 8 bits or 4 bits doesn't stop it either. [Checked, original read by a research agent] <https://arxiv.org/html/2505.18332v1>
- **Keeping the first and last few layers on your own device and giving the middle to others**: arXiv 2503.09022 (IEEE S&P 2025), on Llama-65B, whether 16 or 64 layers were computed first, inverts with 87% to 93% accuracy;
  with noise added up to σ=1 it is still 79.5%, and the model has already become clearly worse. [Checked, as above] So "keep the first and last few layers on your own device", written in row 28 of the wall table, doesn't lower the risk much.
- **Finding a confidential-computing environment on consumer hardware**: NVIDIA's confidential computing is only on Hopper and Blackwell data-center cards; Intel SGX was removed from desktop processors after the 11th generation; SEV-SNP and TDX are only on server processors;
  Apple's Private Cloud Compute has no interface for third-party programs. [Summary]
- **Full secure multi-party computation (MPC) or homomorphic encryption**: a 7B model takes 27 seconds to 13 minutes per token, and that was measured on fast links inside a data center (SIGMA, PUMA, BumbleBee). [Summary]

## Three paths that work

### One: remote attestation, sending sensitive work only to confidential-computing members

Rent a data-center GPU with confidential computing (H100 or later) and let it join the pool. The driver first checks its attestation (a report signed by the chip, running the version of the engine we published), and only then sends it work marked as sensitive.
Bittensor's Chutes already does this: it only accepts miners with Intel TDX plus NVIDIA attestation, and the disk key is given only after attestation passes. [Checked, original read by a research agent] <https://chutes.ai/docs/core-concepts/security-architecture>

- Cost: speed is almost unchanged, but there is rent to pay, and the trust is in the chip vendor.
- For us: this is the closest path to "sensitive work in a pool of strangers too", except that the machine isn't an ordinary person's.
- First experiment: on a cloud H100 confidential-computing machine, go through NVIDIA's attestation check once.

### Two: masking the input, giving out only the linear layers

The weights are public. The caller adds a random mask used only once to each layer's input before sending it out, the stranger does the matrix multiplication, and when it comes back the caller subtracts the masked part themselves:
W·(x + r) − W·r = W·x. All the nonlinear steps (attention, normalization, activation functions) are done on the caller's own device.

**Our whole-number engine happens to suit this path**: a mask is a true "one-time pad" only over a ring of integers or a finite field, and our multiplication in every layer is already exact integer arithmetic, bit-for-bit identical across vendors.
Floating point engines can't do this, so approaches like MOSAIC can only add noise, which also changes the result. Maverick (2026-11) uses a 31-bit finite field (BabyBear). [Checked, an agent read the first part of the original and sections 7.3 and 8] <https://arxiv.org/html/2609.10264>

**Where it gets stuck is who computes W·r.**

- The same stranger computes it: no privacy.
- The caller computes it: the same as running the model yourself; nothing was given out.
- Another party that won't collude with the stranger computes it (the cloud, or another idle device of your own computing it ahead of time): privacy holds, but on the premise that the two don't collude. Whether strangers collude can't be detected.
- Using assumptions like LPN to make the mask a combination of public matrices (Maverick's privacy mode): no second party is needed, but the caller must first store a precomputed result that depends on the weights. The original says the Q used for verification
  is 8 bytes per weight (256 GB for Qwen3-32B); how big the one for privacy is, the sections read don't say. If what must be stored is bigger than the model, it doesn't help with "my device can't hold the model".

**How fast on a home network.** [Computed] Using the actual sizes of our two models (Qwen2.5 1.5B: 28 layers, width 1536, feed-forward 8960; 14B: 48 layers, width 5120, feed-forward 13824), four round trips per layer
(QKV, output projection, gate plus up, down), 4 bytes per value:

| | 1.5B | 14B |
| --- | --- | --- |
| Upload per token | 1.5 MB | 5.6 MB |
| Download per token | 2.6 MB | 8.7 MB |
| Round trips per token | 112 | 192 |
| 30 ms, 20 Mbps upload, single request | about 4 seconds per token | about 9 seconds per token |
| At 20 Mbps upload, the ceiling batching can't exceed | 1.6 tokens per second | 0.45 tokens per second |
| Ceiling at 500 Mbps upload | 41 tokens per second | 11 tokens per second |
| Upload to read a 1000-token prompt | 1.5 GB | 5.6 GB (about 37 minutes at 20 Mbps) |

Masked values are uniform random numbers and don't compress. So the speed ceiling is "upload bandwidth ÷ upload per token", and batching can't raise it. What to compare against:

- 1.5B is fine to run yourself (7.66 ms per token on the mini's processor); giving it out makes no sense.
- 14B, quantized, fits on a 16 GB laptop, and running it yourself is much faster than one token every 9 seconds.
- So this path pays off only when **the model is so big you can't hold it at all, the work isn't urgent, the upload is fast enough, and someone computes W·r**.

One more thing to measure: on the stranger's side the values multiplied are 31-bit, not 8-bit, so our 8-bit fast path can't be used (it can be split into 4 bytes, each done as one 8-bit multiplication and then combined, about 4 times the computation).

### Three: letting strangers do only work that doesn't need the content understood

The work itself is public: public evaluation questions, embeddings of public corpora, synthetic data. This doesn't solve privacy, it avoids it. Ding, in the review, also mentioned that when buyers use only public data, the market gets smaller but still holds.

### Measured: two random strangers each holding half (2026-11-30)

One answer to "who computes W·r" above: **give it to another stranger picked at random**. A sees only x + r, B sees only r, and both are uniform random numbers; to see x, the two machines must be in the same group.
When an attacker controls a share f of the machines in the pool and the caller picks the two at random, the chance that both are his is about f² (0.25% when controlling 5%), and a new pair is picked for each job. This is not a cryptographic proof;
it is a risk that can be computed, like Tor's; the premise is that fake devices cost something to set up (a deposit, institutional verification, a chain of invites).

**Two points raised by the 2026-11-30 review (I checked the arithmetic):** One, only one pair can be picked per request, not one pair per layer: with a pair per layer, controlling 10% of the machines and 48 layers, the chance that at least one layer goes to the same group is about 38%. Two, counting the downloads on both sides, the total transfer per token is about 23 MB (upload 5.6, A's result 8.65, B's mask 8.65), not just the 5.6 MB of upload. Also, a batch of machines in one big operator's hands breaks "the two machines are independent", so machines of the same owner must be excluded when picking.

What was measured:

- With the 1.5B and 14B models' own whole-number weights, subtracting the mask back is **bit-for-bit correct**.
- A's computation costs only 1.4 to 1.7 times more, not the 4 times I guessed above; B's mask can be computed ahead of time, about 32 ms per token for 14B.
- The time per token is bound by round trips and the caller's upload: on a home network 14B takes 2 to 9 seconds per token for one request; on a company line, the ceiling for batch work is about 22 tokens per second per Gbps (14B).

So this path **works for companies' batch work**, and not yet for ordinary people's live chat. The "How fast on a home network" table above was computed by me first; the round trips and transfer sizes match what was built, and the stranger's computation is faster than I guessed.

## Classification (in the manner of the architecture document's "walls hit")

The two assumptions in row 28 of the wall table, and what was found this time:

- "Consumer devices have no confidential-computing environment that can run models": **still holds** [Summary]. Since 2026-10 Android has a way to put on-device AI data into protected virtual machines, but those virtual machines can't use the graphics chip, and there is no attestation flow for third-party computation [Summary].
- "Computing while encrypted is several orders of magnitude slower": **half holds**. Full MPC is; but with the approach that gives out only the linear layers, the stranger's side spends almost nothing extra, and the cost moves to the number of round trips and upload bandwidth.
  On a home network, a single request is slow because of round trips (the physical speed of light plus routing, not software), and batching is slow because of upload bandwidth.

## Next

Ordered by "cheapest, most likely to change the conclusion":

1. ~~One whole-number layer, a one-time mask: how much more the stranger's side spends~~ (measured 2026-11-30: 1.4 to 1.7 times).
2. How much time and memory the caller's side needs: running 14B on a laptop, the parts other than multiplication.
3. ~~Letting the caller's small model guess first~~ (computed 2026-11-30: 14B is 1.9 to 3.9 times faster on fiber and company lines, but still 1.6 to 3.5 seconds per token; the floor for live chat is 192 round trips per pass.).
4. Really run it once across the network (mini, PC and MacBook each playing one role).
5. How much Maverick's privacy mode must store (read its section 3.3 and appendix); decide whether to build the version that "needs no second stranger".
6. Confidential-computing GPUs as members: go through the attestation check flow once. This needs a rented machine, and the maintainer's agreement to spend money.

## Sources

- Vocabulary-matching attack: <https://arxiv.org/html/2505.18332v1>
- Inverting inputs from intermediate values: <https://arxiv.org/html/2503.09022v3>
- Maverick: <https://arxiv.org/html/2609.10264>
- Chutes' security architecture: <https://chutes.ai/docs/core-concepts/security-architecture>
- NVIDIA confidential computing: <https://docs.nvidia.com/confidential-computing/>
- SIGMA: <https://eprint.iacr.org/2023/1269>; PUMA: <https://arxiv.org/abs/2307.12533>
- Private inference with two non-colluding parties and public weights (Gupta, Katz, Miers 2026, only the abstract was read): <https://eprint.iacr.org/2026/1849>
