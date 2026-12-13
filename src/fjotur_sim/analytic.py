"""Closed-form and numerically exact results used to check the simulator."""

from __future__ import annotations

import math


def mm1_sojourn(lam: float, mu: float) -> float:
    return 1.0 / (mu - lam)


def mmc_sojourn(lam: float, mu: float, c: int) -> float:
    """Mean time in system for M/M/c (Erlang C)."""
    a = lam / mu
    rho = a / c
    tail = a**c / (math.factorial(c) * (1 - rho))
    p_wait = tail / (sum(a**k / math.factorial(k) for k in range(c)) + tail)
    return p_wait / (c * mu - lam) + 1.0 / mu


def two_server_threshold(
    lam: float,
    mu_fast: float,
    mu_slow: float,
    threshold: int | None = None,
    n_max: int = 120,
    tol: float = 1e-10,
    max_iter: int = 400_000,
) -> tuple[float, float]:
    """Two exponential servers of different speed sharing one queue.

    The fast server is used whenever there is work. An idle slow server takes
    a job when at least ``threshold`` jobs are waiting; ``threshold=None``
    solves for the policy that minimises the mean number in system (the
    setting of Lin and Kumar, 1984).

    Returns (mean time in system, threshold used); the threshold is ``inf``
    when the optimal policy never uses the slow server. Computed by relative
    value iteration on the uniformised chain, with the queue truncated at
    ``n_max``.
    """
    total = lam + mu_fast + mu_slow
    # State (x, y): x jobs waiting or on the fast server, y = slow server busy.
    v = [[0.0] * (n_max + 1) for _ in range(2)]

    def dispatch(x: int) -> bool:
        if x < 2:
            return False
        if threshold is None:
            return v[1][x - 1] < v[0][x]
        return x - 1 >= threshold

    gain = 0.0
    for _ in range(max_iter):
        send = [dispatch(x) for x in range(n_max + 1)]
        w0 = [v[1][x - 1] if send[x] else v[0][x] for x in range(n_max + 1)]
        w = (w0, v[1])
        new = [[0.0] * (n_max + 1) for _ in range(2)]
        for y in (0, 1):
            for x in range(n_max + 1):
                up = w[y][min(x + 1, n_max)]
                down = w[y][x - 1] if x >= 1 else w[y][0]
                slow_done = w0[x] if y == 1 else w[y][x]
                new[y][x] = (x + y + lam * up + mu_fast * down + mu_slow * slow_done) / total
        diffs = [new[y][x] - v[y][x] for y in (0, 1) for x in range(n_max + 1)]
        gain = new[0][0] - v[0][0]
        offset = new[0][0]
        v = [[val - offset for val in row] for row in new]
        if max(diffs) - min(diffs) < tol:
            break
    else:
        raise RuntimeError("value iteration did not converge; lower the load or raise max_iter")

    if threshold is None:
        used = next((x - 1 for x in range(2, n_max + 1) if v[1][x - 1] < v[0][x]), math.inf)
    else:
        used = threshold
    # gain is the mean number in system per uniformised step of length 1/total.
    return gain * total / lam, used
