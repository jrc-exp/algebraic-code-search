"""Tier-1 labels that state a structure a program can test: does the stored matrix have it?

Two kinds of label are read:
  * '... m=M l=L ... [lam=C] ... [tail=T]': after removing T tail columns the code must be closed
    under the shift of a quasi-twisted code with L blocks of length M and wrap constant C;
  * 'Puncture([n,k,d], col=c)': the matrix must be the named record of the same file with
    column c deleted.
Other labels are free text and are not tested.  The minimum distance of every Tier-1 record was
computed by Magma on the stored matrix whatever its label says; this script is about the labels.

usage: check_tier1_labels.py <repo_root>
"""
import json
import re
import sys

root = sys.argv[1]


def load(p):
    return json.loads(open(p, 'rb').read().replace(b'\r\n', b'\n').decode('utf-8'))


def tables(q):
    if q in (2, 3, 5, 7):
        add = [[(a + b) % q for b in range(q)] for a in range(q)]
        mul = [[(a * b) % q for b in range(q)] for a in range(q)]
    else:  # GF(4): 0,1,w,w^2 as 0,1,2,3
        add = [[a ^ b for b in range(4)] for a in range(4)]
        ex = {1: 0, 2: 1, 3: 2}
        lg = {0: 1, 1: 2, 2: 3}
        mul = [[0 if a == 0 or b == 0 else lg[(ex[a] + ex[b]) % 3] for b in range(4)] for a in range(4)]
    inv = [0] + [next(b for b in range(1, q) if mul[a][b] == 1) for a in range(1, q)]
    neg = [next(b for b in range(q) if add[a][b] == 0) for a in range(q)]
    return add, mul, inv, neg


def rref(q, rows):
    add, mul, inv, neg = tables(q)
    M = [list(r) for r in rows]
    piv, r = [], 0
    n = len(M[0])
    for c in range(n):
        p = next((i for i in range(r, len(M)) if M[i][c]), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        s = inv[M[r][c]]
        M[r] = [mul[s][x] for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = neg[M[i][c]]
                M[i] = [add[x][mul[f][y]] for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    return M[:r], piv


def in_span(q, E, piv, v):
    add, mul, inv, neg = tables(q)
    v = list(v)
    for row, c in zip(E, piv):
        if v[c]:
            f = neg[v[c]]
            v = [add[x][mul[f][y]] for x, y in zip(v, row)]
    return not any(v)


def closed(q, G, perm_src, scale):
    """every row moved by: new[j] = scale[j] * old[perm_src[j]] stays in the row space"""
    add, mul, inv, neg = tables(q)
    E, piv = rref(q, G)
    for row in G:
        v = [mul[scale[j]][row[perm_src[j]]] for j in range(len(row))]
        if not in_span(q, E, piv, v):
            return False
    return True


def qc_closed(q, G, m, l, lam):
    n = len(G[0])
    if n != m * l:
        return None
    # blocks side by side
    src = [(j // m) * m + ((j % m) - 1) % m for j in range(n)]
    sc = [lam if j % m == 0 else 1 for j in range(n)]
    if closed(q, G, src, sc):
        return 'blocks side by side'
    # blocks interleaved
    src = [(j - l) % n for j in range(n)]
    sc = [lam if j < l else 1 for j in range(n)]
    if closed(q, G, src, sc):
        return 'blocks interleaved'
    return False


bad = 0
for q in (2, 3, 4, 5, 7):
    recs = load(root + f'/submissions/tier1_magma_verified/tier1_gf{q}.json')
    c = {}
    for rec in recs:
        lab = rec['provenance']
        G = [[int(ch) for ch in row] for row in rec['rows']]
        n = rec['n']
        m = re.search(r'\bm=(\d+) (?:lam=(\d+) )?l=(\d+)', lab)
        mp = re.match(r'Puncture\d?\(\[(\d+), (\d+), (\d+)\](?:_\d)?, col=(\d+)\)', lab)
        if m and '(' in lab[:m.start()] and re.match(r'[A-Z][a-z]+\d?\(', lab):
            m = None                         # a code derived from the quasi-twisted one, not that code itself
        if m:
            bm, l = int(m.group(1)), int(m.group(3))
            ml = re.search(r'\blam=(\d+)', lab)
            lam = int(ml.group(1)) if ml else 1
            t = re.search(r'\btail=(\d+)', lab)
            t = int(t.group(1)) if t else 0
            ok = False
            if n == bm * l + t:
                for core in ([row[:n - t] for row in G], [row[t:] for row in G]):
                    if len(rref(q, core)[1]) == rec['k'] and qc_closed(q, core, bm, l, lam):
                        ok = True
                        break
            key = 'quasi-twisted structure as stated' if ok else 'STRUCTURE NOT FOUND'
        elif mp:
            pn, pk, pd, col = map(int, mp.groups())
            par = next((x for x in recs if (x['n'], x['k'], x['d']) == (pn, pk, pd)), None)
            ok = False
            if par is not None:
                E, piv = rref(q, G)
                ok = all(in_span(q, E, piv, [int(ch) for ch in (row[:col] + row[col + 1:])]) for row in par['rows'])
            key = 'puncturing as stated' if ok else 'NOT THE STATED PUNCTURING'
        else:
            key = 'free text, not tested'
        c[key] = c.get(key, 0) + 1
        if key.isupper() or 'NOT' in key:
            bad += 1
            print(f"   GF({q}) [{rec['n']},{rec['k']},{rec['d']}] {key} | {lab[:100]}")
    print(f'tier1_gf{q}.json: {len(recs)} records; {c}')
print('LABELS THAT DO NOT FIT THEIR MATRIX:', bad)
sys.exit(1 if bad else 0)
