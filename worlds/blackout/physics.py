"""Reduced structural dynamics. One vertical degree of freedom per joint."""

import numpy as np

DT = 0.002
T = 750
SLOTS = 12
GAP = 50
N = 14
TYPES = ("span", "ring", "fork")
EDGES = {
    "span": [(i, i + 1) for i in range(10)],
    "ring": [(i, i + 1) for i in range(10)] + [(0, 11), (11, 12), (12, 13), (13, 10)],
    "fork": [(i, i + 1) for i in range(10)] + [(3, 11), (11, 12), (6, 13)],
}
PULSE = np.sin(np.pi * np.arange(22) / 22) ** 2


def matrices(kind, seeds, first_link=1.0):
    # Positive masses and independent spring and damping elements.
    edges = EDGES[kind]
    incidence = np.zeros((len(edges), N))
    for i, (a, b) in enumerate(edges):
        incidence[i, a] = 1
        incidence[i, b] = -1
    params = []
    for seed in seeds:
        r = np.random.default_rng(int(seed))
        m = r.uniform(0.55, 0.95, N)
        k = r.uniform(3200.0, 5600.0, len(edges))
        k[0] *= first_link
        if kind == "fork":
            m[11:] *= 2.8
        if kind == "ring":
            k[10:] *= 0.62
        c = r.uniform(3.0, 7.0, len(edges))
        K = incidence.T @ (k[:, None] * incidence) + np.diag(r.uniform(65.0, 175.0, N))
        C = incidence.T @ (c[:, None] * incidence) + np.diag(r.uniform(0.5, 1.2, N))
        params.append((m, K, C))
    m, K, C = map(np.array, zip(*params))
    return m, K, C, incidence


def simulate(kind, seeds, drive, first_link=1.0):
    """Semi-implicit Euler, rest start. Drive is force at node 0. Read node 10."""
    m, K, C, D = matrices(kind, seeds, first_link)
    n = len(seeds)
    x = np.zeros((n, N))
    v = x.copy()
    X = np.zeros((n, T, N))
    A = np.zeros((n, T))
    for i in range(T):
        force = -np.einsum("bij,bj->bi", K, x) - np.einsum("bij,bj->bi", C, v)
        force[:, 0] += drive[:, i]
        a = force / m
        v += DT * a
        x += DT * v
        X[:, i] = x
        A[:, i] = a[:, 10]
    return X, A, (X @ D.T) * 1000


def pulses(patterns):
    drive = np.zeros((len(patterns), T))
    for j in range(SLOTS):
        drive[:, j * GAP : j * GAP + len(PULSE)] = patterns[:, j, None] * PULSE
    return drive


def shift(a):
    return np.stack([np.roll(a, i * GAP, axis=1) for i in range(SLOTS)], -1)


def basis(kind, seeds, thin=1, first_link=1.0):
    # Linear until first budget crossing, which ends eligibility. A basis
    # response lets us try many signals without repeating integration.
    x, a, e = simulate(kind, seeds, pulses(np.eye(SLOTS)[:1]), first_link)

    def delayed(v):
        z = shift(v)
        for i in range(1, SLOTS):
            z[:, : i * GAP, ..., i] = 0
        return z

    acc = delayed(a).reshape(len(seeds), T // 10, 10, SLOTS).mean(2)
    strain = delayed(e)[:, ::thin].reshape(len(seeds), -1, SLOTS)
    return acc, strain.astype("f")
