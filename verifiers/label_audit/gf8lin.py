"""GF(8) linear algebra shared by the review scripts.
Field: GF(2)[w]/(w^3 + w + 1), digit = c0 + 2*c1 + 4*c2, as in the Tier-2 README.
"""
import numpy as np


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    if r & 16:
        r ^= 22
    if r & 8:
        r ^= 11
    return r


M = np.array([[mul(a, b) for b in range(8)] for a in range(8)], dtype=np.uint8)
INV = np.zeros(8, dtype=np.uint8)
for _a in range(1, 8):
    for _b in range(1, 8):
        if M[_a, _b] == 1:
            INV[_a] = _b
ID = np.arange(8, dtype=np.uint8)
SQ = M[ID, ID]
POW = [ID, SQ, SQ[SQ]]          # x, x^2, x^4


def rref(G):
    G = np.array(G, dtype=np.uint8).copy()
    pivs = []
    r = 0
    if G.size == 0:
        return G[:0], pivs
    for c in range(G.shape[1]):
        nz = np.nonzero(G[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        G[[r, p]] = G[[p, r]]
        G[r] = M[INV[G[r, c]]][G[r]]
        for i in range(G.shape[0]):
            if i != r and G[i, c]:
                G[i] ^= M[G[i, c]][G[r]]
        pivs.append(c)
        r += 1
        if r == G.shape[0]:
            break
    return G[:r], pivs


def in_span(E, pivs, v):
    v = v.copy()
    for row, c in zip(E, pivs):
        if v[c]:
            v ^= M[v[c]][row]
    return not v.any()


def closed(E, pivs, G, f):
    return all(in_span(E, pivs, f(row)) for row in G)


def same_space(A, B):
    EA, pa = rref(A)
    EB, pb = rref(B)
    return EA.shape == EB.shape and pa == pb and np.array_equal(EA, EB)


def weight(v):
    return int(np.count_nonzero(v))
