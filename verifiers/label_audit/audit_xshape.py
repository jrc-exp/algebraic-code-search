"""Audit of the Tier-2 GF(8) records labelled '<...> Construction X code NAME itself': does the stored
matrix have a Construction X shape, i.e. some b trailing (or leading) columns such that the words
vanishing there form a code closed under a rotation (twisted by Frobenius, plain, or by the index for
quasi-cyclic parents) and so does the code with those columns deleted?

usage: audit_xshape.py <repo_root>
"""
import json
import re
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import audit_labels as A  # noqa: E402


def sym(F, C, steps):
    if len(C) == 0:
        return None
    E, pivs = F.rref(C)
    for s in steps:
        for e in range(3):
            if all(F.in_span(E, pivs, F.frob(np.roll(row, s), e)) for row in C):
                return (s, 2 ** e)
    return None


def main():
    root = sys.argv[1]
    F = A.Field(8)
    recs = json.load(open(root + '/submissions/tier2_custom_verified/tier2_gf8_777.json', encoding='utf-8'))
    rx = re.compile(r'^The [Cc]onstruction X code (\S+) \[(\d+),(\d+),(\d+)\]_8 itself')
    ok = bad = 0
    bads = []
    for r in recs:
        m = rx.match(r['provenance'])
        if not m:
            continue
        G = np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8)
        k, n = G.shape
        hit = None
        for b in range(1, 9):
            for lead in (False, True):
                tail = list(range(b)) if lead else list(range(n - b, n))
                core = [j for j in range(n) if j not in tail]
                short = A.shorten(F, G, tail)
                if len(short) == 0 or len(short) == k:
                    continue
                s2 = sym(F, short, (1, 2, 3, 4, 5, 6))
                if not s2:
                    continue
                s1 = sym(F, G[:, core], (s2[0],))
                if s1:
                    hit = (b, 'leading' if lead else 'trailing', len(short), s2, s1)
                    break
            if hit:
                break
        if hit:
            ok += 1
        else:
            bad += 1
            bads.append((r['n'], r['k'], r['d'], m.group(1), r['source_file'], r['subtier'][:7]))
    print(f'Construction X "itself" records: {ok + bad} checked, {ok} have a core-plus-tail shape with a rotation-closed pair, {bad} do not')
    for t in bads:
        print('   NO X SHAPE', t)


main()
