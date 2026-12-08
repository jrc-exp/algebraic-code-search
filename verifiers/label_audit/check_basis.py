"""Check the 'basis' field of every Tier-2 record against its stored matrix.

Each Tier-2 record says, in 'basis', what its stored matrix IS and what its stated d rests on:

  symmetric       the row space is closed under a rotation by `step` places followed by the
                  Frobenius map applied `frobenius_power` times, the wrapped symbols multiplied by
                  `wrap` (1, or 2 = -1 over GF(9)).  step 1 is a (skew-)cyclic or (skew-)negacyclic
                  code, step l > 1 a (skew) quasi-cyclic or quasi-negacyclic code of index l.
                  The stated d is the result of the prover run(s) on this code ('subtier').
  construction_x  a tail of `tail` columns at one end: the words vanishing on the tail (dimension
                  `inner_dimension`) and the code with the tail deleted are both closed under a
                  rotation as above ('inner', 'outer').  This is the shape Construction X or XX on
                  two such codes gives.  The stated d is the result of the prover run(s) on the
                  components; this script does not recompute it.
  derived         the record `parent` ([n,k]; 'from': 'this file' or 'tier1') shortened on the
                  coordinates `shorten`, then with the coordinates `delete` removed, then with
                  `append` zero columns added.  All coordinates are zero-based positions in the
                  PARENT.  The stated d must be at most d(parent) - len(delete).
  edge            follows from the record `from` ([n,k]) of this file, after raising every entry of
                  this matrix to the power p^`frobenius_power` (which changes no weight):
                    sub    this code is a subcode of that one                       d <= d'
                    short  this code, with zeros inserted at `coordinates` (positions in that
                           code), lies in that code                                 d <= d'
                    punct  that code with its `coordinates` deleted is this code    d <= d' - t
                    pad    this code with its `coordinates` deleted is that code    d <= d'

Checks, per record:
  * rows, rank and matrix_sha256;
  * the basis holds for the stored matrix, and the stated d is allowed by the rule;
  * every chain of derived/edge records ends at a symmetric or construction_x record of this file,
    or at a Tier-1 record, and the record carries the sub-tier of the record its chain ends at;
  * 'attaining_word' is null or a codeword of weight exactly d; 'distance_exact' is true exactly
    when such a word is stored;
  * where the label names a code ('The ... code NAME ... itself', 'From the ... code NAME ...',
    'From the record ...', 'Stored matrix: ...') it agrees with the basis.

No minimum distance is computed here.  A pass means the file is consistent and every derivation
is sound; the distance of each symmetric / construction_x record still rests on our own provers.

usage: check_basis.py <repo_root>
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_labels as A  # noqa: E402

FILES = (('tier2_gf8_777.json', 8), ('tier2_gf9_137.json', 9))
RX_REC = re.compile(r'^From the record \[(\d+),(\d+),(\d+)\]_\d of this file: (.+)$')
RX_STORED = re.compile(r'^Stored matrix: (?:.*? )?the record \[(\d+),(\d+),(\d+)\]_\d of this file')
RX_OPS = re.compile(r'shorten on coordinates (\d+)\.\.(\d+)|delete coordinates (\d+)\.\.(\d+)|append (\d+) zero columns?')
SYM_KINDS = ('skew-cyclic', 'skew-negacyclic', 'skew quasi-cyclic', 'skew quasi-negacyclic',
             'cyclic', 'negacyclic', 'quasi-cyclic', 'quasi-negacyclic')
X_KINDS = ('Construction X', 'construction X')


def load(path):
    return json.loads(open(path, 'rb').read().replace(b'\r\n', b'\n').decode('utf-8'))


def dump(path, recs):
    """Same layout as the files have always had: indent 2, ASCII escapes, LF, no final newline."""
    open(path, 'wb').write(json.dumps(recs, indent=2, ensure_ascii=True).encode('utf-8'))


def mat(r):
    return np.array([[int(ch) for ch in row] for row in r['rows']], dtype=np.uint8)


def sha(q, n, k, rows):
    return hashlib.sha256((f"{q}|{n}|{k}|\n" + '\n'.join(s.strip() for s in rows)).encode('utf-8')).hexdigest()


def rows_of(M):
    return [''.join(str(int(v)) for v in row) for row in M]


def closed_under(F, G, E, piv, s, e, lam):
    for row in G:
        v = F.frob(np.roll(row, s), e).copy()
        if lam != 1:
            v[:s] = F.M[lam][v[:s]]
        if not F.in_span(E, piv, v):
            return False
    return True


def closures(F, q, G, steps):
    """Every (step, frobenius power, wrap constant) under which the row space of G is closed."""
    out = []
    if len(G) == 0:
        return out
    E, piv = F.rref(G)
    for s in steps:
        if s >= G.shape[1]:
            continue
        for e in range(3 if q == 8 else 2):
            for lam in ((1,) if q == 8 else (1, 2)):
                if closed_under(F, G, E, piv, s, e, lam):
                    out.append((s, e, lam))
    return out


def kind_of(s, e, lam):
    tail = 'negacyclic' if lam != 1 else 'cyclic'
    if s == 1:
        return ('skew-' if e else '') + tail
    return ('skew ' if e else '') + 'quasi-' + tail


def find_x(F, q, G, max_tail=14):
    k, n = G.shape
    for b in range(1, max_tail + 1):
        for lead in (False, True):
            tail = list(range(b)) if lead else list(range(n - b, n))
            core = [j for j in range(n) if j not in tail]
            inner = A.shorten(F, G, tail)
            if len(inner) == 0 or len(inner) == k:
                continue
            ci = closures(F, q, inner, range(1, 7))
            if not ci:
                continue
            outer = G[:, core]
            Eo, po = F.rref(outer)
            if len(po) != k:
                continue
            for c in ci:
                co = [t for t in closures(F, q, outer, (c[0],))]
                if co:
                    o = c if c in co else co[0]
                    return {'type': 'construction_x', 'tail': b, 'side': 'leading' if lead else 'trailing',
                            'inner_dimension': int(len(inner)), 'inner': list(c), 'outer': list(o)}
    return None


def x_holds(F, q, G, b):
    k, n = G.shape
    tail = list(range(b['tail'])) if b['side'] == 'leading' else list(range(n - b['tail'], n))
    core = [j for j in range(n) if j not in tail]
    inner = A.shorten(F, G, tail)
    outer = G[:, core]
    if len(inner) != b['inner_dimension'] or not 0 < len(inner) < k:
        return False
    Ei, pi = F.rref(inner)
    Eo, po = F.rref(outer)
    return len(po) == k and closed_under(F, inner, Ei, pi, *b['inner']) and closed_under(F, outer, Eo, po, *b['outer'])


def derive(F, P, S, D, pad):
    """Shorten P on S, remove the coordinates D, append pad zero columns (S, D: positions in P)."""
    n = P.shape[1]
    if set(S) & set(D) or any(j < 0 or j >= n for j in list(S) + list(D)) or len(set(S)) != len(S) or len(set(D)) != len(D):
        return None
    Y = A.shorten(F, P, sorted(S)) if S else P.copy()
    rest = [j for j in range(n) if j not in set(S)]
    Y = np.delete(Y, [rest.index(j) for j in D], axis=1)
    return np.hstack([Y, np.zeros((len(Y), pad), dtype=np.uint8)])


def label_ops(recipe):
    """The recipe of a label read with every coordinate a position in the parent: (S, D, pad)."""
    S, D, pad = [], [], 0
    for m in RX_OPS.finditer(recipe):
        if m.group(1) is not None:
            S += list(range(int(m.group(1)), int(m.group(2)) + 1))
        elif m.group(3) is not None:
            D += list(range(int(m.group(3)), int(m.group(4)) + 1))
        else:
            pad += int(m.group(5))
    return S, D, pad


def edge_holds(F, G, P, rule, e, coords):
    H = G if e == 0 else np.array([F.frob(row, e) for row in G])
    k, n = H.shape
    t = len(coords)
    if rule == 'sub':
        EP, pp = F.rref(P)
        return P.shape[1] == n and len(P) > k and all(F.in_span(EP, pp, v) for v in H)
    if rule == 'short':
        if P.shape[1] != n + t or sorted(coords) != list(range(coords[0], coords[0] + t)):
            return False
        EP, pp = F.rref(P)
        s = coords[0]
        Z = np.hstack([H[:, :s], np.zeros((k, t), dtype=np.uint8), H[:, s:]])
        return all(F.in_span(EP, pp, v) for v in Z)
    if rule == 'punct':
        return P.shape == (k, n + t) and F.same(np.delete(P, coords, axis=1), H)
    if rule == 'pad':
        return P.shape == (k, n - t) and F.same(np.delete(H, coords, axis=1), P)
    return False


def check_file(root, fname, q):
    F = A.Field(q)
    recs = load(root + '/submissions/tier2_custom_verified/' + fname)
    t1 = load(root + f'/submissions/tier1_magma_verified/tier1_gf{q}.json')
    t1cell = {(r['n'], r['k']): r for r in t1}
    t1name = {}
    for r in t1:
        m = A.RX_ANY_SELF.match(r['provenance'])
        if m:
            t1name[m.group(2)] = r
    mats = [mat(r) for r in recs]
    cell = {(r['n'], r['k']): i for i, r in enumerate(recs)}
    names = {}
    for i, r in enumerate(recs):
        m = A.RX_ANY_SELF.match(r['provenance'])
        if m:
            names[m.group(2)] = i
    bad, dep = [], {}
    if len(cell) != len(recs):
        bad.append(('file', 'two records share a cell'))
    for i, r in enumerate(recs):
        G, b, p = mats[i], r.get('basis'), r['provenance']
        tag = (r['n'], r['k'], r['d'])
        E, piv = F.rref(G) if G.ndim == 2 else (None, [])
        if G.shape != (r['k'], r['n']) or len(piv) != r['k'] or sha(q, r['n'], r['k'], r['rows']) != r['matrix_sha256']:
            bad.append((tag, 'shape, rank or hash'))
            continue
        if not b:
            bad.append((tag, 'no basis'))
            continue
        t = b['type']
        if t == 'symmetric':
            if not closed_under(F, G, E, piv, b['step'], b['frobenius_power'], b['wrap']):
                bad.append((tag, 'not closed as stated'))
        elif t == 'construction_x':
            if not x_holds(F, q, G, b):
                bad.append((tag, 'no Construction X shape as stated'))
        elif t == 'derived':
            if b['from'] == 'tier1':
                pr, dep[i] = t1cell.get(tuple(b['parent'])), 'tier1'
            else:
                j = cell.get(tuple(b['parent']))
                pr, dep[i] = (recs[j] if j is not None else None), j
            Y = derive(F, mat(pr), b['shorten'], b['delete'], b['append']) if pr else None
            if Y is None or Y.shape != G.shape or not F.same(Y, G):
                bad.append((tag, 'the stated operations on the parent do not give the stored matrix'))
            elif r['d'] > pr['d'] - len(b['delete']):
                bad.append((tag, 'stated d exceeds what the parent gives'))
        elif t == 'edge':
            j = cell.get(tuple(b['from']))
            dep[i] = j
            s = recs[j] if j is not None else None
            tt = len(b['coordinates'])
            if s is None or not (s['d'] >= r['d'] + tt if b['rule'] == 'punct' else s['d'] >= r['d']):
                bad.append((tag, 'stated d exceeds what the source record gives'))
            elif not edge_holds(F, G, mats[j], b['rule'], b['frobenius_power'], b['coordinates']):
                bad.append((tag, 'edge does not hold'))
        else:
            bad.append((tag, 'unknown basis type'))

        w = r.get('attaining_word')
        if w is not None:
            ok = isinstance(w, str) and len(w) == r['n']
            if ok:
                v = np.array([int(ch) for ch in w], dtype=np.uint8)
                ok = F.in_span(E, piv, v) and int(np.count_nonzero(v)) == r['d']
            if not ok:
                bad.append((tag, 'attaining_word is not a codeword of weight d'))
        if r.get('distance_exact') is not (w is not None):
            bad.append((tag, 'distance_exact does not match attaining_word'))

        # label against basis
        m, mf, mr, ms = A.RX_ANY_SELF.match(p), A.RX_FROM.match(p), RX_REC.match(p), RX_STORED.match(p)
        if m and m.group(1) in SYM_KINDS:
            l = int(m.group(6)) if m.group(6) else 1
            if t != 'symmetric' or b['step'] != l or kind_of(b['step'], b['frobenius_power'], b['wrap']) != m.group(1):
                bad.append((tag, 'label names a ' + m.group(1) + ' code; basis disagrees'))
        elif m and m.group(1) in X_KINDS:
            if t != 'construction_x':
                bad.append((tag, 'label names a Construction X code; basis disagrees'))
        elif mf or mr:
            if mf:
                name = mf.group(2)
                pc = ((recs[names[name]]['n'], recs[names[name]]['k']) if name in names
                      else (t1name[name]['n'], t1name[name]['k']) if name in t1name else None)
                S, D, pad = label_ops(mf.group(8))
            else:
                pc = (int(mr.group(1)), int(mr.group(2)))
                S, D, pad = label_ops(mr.group(4))
            if t != 'derived' or pc != tuple(b['parent']) or sorted(S) != sorted(b['shorten']) or sorted(D) != sorted(b['delete']) or pad != b['append']:
                bad.append((tag, 'label gives a parent and a recipe; basis disagrees'))
        elif ms:
            if t != 'edge' or (int(ms.group(1)), int(ms.group(2))) != tuple(b['from']):
                bad.append((tag, 'label names a source record; basis disagrees'))

    ends = {}
    for i, r in enumerate(recs):
        j, steps = i, 0
        while j in dep and dep[j] not in ('tier1', None) and steps <= len(recs):
            j, steps = dep[j], steps + 1
        tag = (r['n'], r['k'], r['d'])
        if steps > len(recs) or dep.get(j, 0) is None:
            bad.append((tag, 'chain does not end'))
        elif j in dep:
            ends[i] = 'tier1'
        elif recs[j].get('basis', {}).get('type') not in ('symmetric', 'construction_x'):
            bad.append((tag, 'chain ends at a record without a structure of its own'))
        else:
            ends[i] = j
            # the first seven characters are 'Tier 2A' or 'Tier 2B'; the rest of the text may differ
            # where the parent was also run in Magma and the record derived from it was not
            if (recs[j]['subtier'][:7], recs[j]['two_program_confirmed']) != (r['subtier'][:7], r['two_program_confirmed']):
                bad.append((tag, 'sub-tier differs from the record the chain ends at'))
    kinds, sub = {}, {}
    for r in recs:
        kinds[r.get('basis', {}).get('type', 'NONE')] = kinds.get(r.get('basis', {}).get('type', 'NONE'), 0) + 1
        sub[r['subtier'][:7]] = sub.get(r['subtier'][:7], 0) + 1
    print(f'##### {fname}: {len(recs)} records; basis {kinds}; {sub}; chains ending in Tier 1: '
          f'{sum(1 for v in ends.values() if v == "tier1")}; with a stored word of weight d: '
          f'{sum(1 for r in recs if r.get("attaining_word"))}; problems: {len(bad)}')
    for t in bad[:60]:
        print('   PROBLEM', t)
    return len(bad)


def main():
    root = sys.argv[1]
    total = sum(check_file(root, fname, q) for fname, q in FILES)
    print('BASIS CHECK PASSED for every Tier-2 record. No minimum distance was computed.' if total == 0
          else f'BASIS CHECK FAILED: {total} problem(s).')
    sys.exit(1 if total else 0)


if __name__ == '__main__':
    main()
