"""Write the Magma scripts in submissions/tier2_custom_verified/magma_scripts/ from the record files.

These scripts have NOT been run by us as a whole: every MinimumWeight call in them needs more than the
120 seconds the Sydney online calculator allows, which is why the records are Tier 2.  They are for
someone with a local Magma installation.  A record that has a 'magma_run' entry was run in Magma on its
own; its block is marked "Run in Magma".

Per record the script asserts length, dimension and rank, then
    dm eq d   if a codeword of weight exactly d is stored with the record (then d is the exact value
              provided our lower bound is right), or
    dm ge d   otherwise (we claim only the lower bound).

Two kinds of script are written for each field:
    verify_tier2_gf{8,9}.m           every Tier-2 record, in the order of the record file
    verify_tier2_gf{8,9}_parents.m   only the records whose stated d rests directly on a prover run
                                     (basis 'symmetric' or 'construction_x'), smallest dimension first.
                                     Every other Tier-2 record follows from one of these, or from a
                                     Tier-1 record, by shortening, puncturing, padding or taking a
                                     subcode, so checking the parents checks the file.

usage: make_tier2_magma_scripts.py <repo_root>
"""
import json
import sys

HEAD = {
    8: ('P<x> := PolynomialRing(GF(2));\nF<w> := ext<GF(2) | x^3 + x + 1>;\n'
        'dec := [F!0, F!1, w, w+1, w^2, w^2+1, w^2+w, w^2+w+1];\n',
        'ext<GF(2) | x^3 + x + 1> (digit = c0 + 2*c1 + 4*c2 for c0 + c1*w + c2*w^2)'),
    9: ('P<x> := PolynomialRing(GF(3));\nF<t> := ext<GF(3) | x^2 + 2*x + 2>;\n'
        'dec := [F!0, F!1, F!2, t, t+1, t+2, 2*t, 2*t+1, 2*t+2];\n',
        'ext<GF(3) | x^2 + 2*x + 2> (digit = c0 + 3*c1 for c0 + c1*t (t^2 = t + 1))'),
}
FILES = {8: 'tier2_gf8_777.json', 9: 'tier2_gf9_137.json'}
AUTHOR = '// Author: Joseph Ryan Crawford (Independent Researcher, joseph.r.crawford@gmail.com)'
PARENT_TYPES = ('symmetric', 'construction_x')


def load(path):
    return json.loads(open(path, 'rb').read().replace(b'\r\n', b'\n').decode('utf-8'))


def matrix_block(r):
    s = ''.join(r['rows'])
    chunks = [s[i:i + 120] for i in range(0, len(s), 120)]
    lines = []
    for i, c in enumerate(chunks):
        lines.append(('s := "' if i == 0 else '     "') + c + ('" cat' if i < len(chunks) - 1 else '";'))
    lines.append(f"M := Matrix(F, {r['k']}, {r['n']}, [dec[StringToCode(s[j]) - 47] : j in [1..#s]]);")
    lines.append('C := LinearCode(M);')
    lines.append(f"assert Length(C) eq {r['n']} and Dimension(C) eq {r['k']} and Rank(M) eq {r['k']};")
    return lines


def basis_line(r):
    b = r['basis']
    t = b['type']
    if t == 'symmetric':
        return (f"// basis: closed under rotation by {b['step']}, Frobenius power {b['frobenius_power']}, "
                f"wrap constant {b['wrap']}; d rests on our prover run(s)")
    if t == 'construction_x':
        return f"// basis: Construction X/XX shape, tail of {b['tail']} columns ({b['side']}); d rests on our prover run(s)"
    if t == 'derived':
        src = 'Tier-1 record' if b['from'] == 'tier1' else 'record'
        return (f"// basis: derived from the {src} [{b['parent'][0]},{b['parent'][1]}] by shortening {len(b['shorten'])}, "
                f"deleting {len(b['delete'])}, appending {b['append']} zero column(s)")
    return f"// basis: follows from the record [{b['from'][0]},{b['from'][1]}] by the rule '{b['rule']}'"


def roots(recs):
    """For every record the (n, k) of the parent record its distance finally rests on, or 'tier1'."""
    by = {(r['n'], r['k']): r for r in recs}
    out = {}
    for r in recs:
        cur, seen = r, set()
        while True:
            key = (cur['n'], cur['k'])
            if key in seen:
                raise SystemExit(f'cycle of derivations at {key}')
            seen.add(key)
            b = cur['basis']
            if b['type'] in PARENT_TYPES:
                out[(r['n'], r['k'])] = key
                break
            if b['type'] == 'derived' and b['from'] == 'tier1':
                out[(r['n'], r['k'])] = 'tier1'
                break
            nxt = tuple(b['parent'] if b['type'] == 'derived' else b['from'])
            if nxt not in by:
                raise SystemExit(f'{key}: parent {nxt} is not in the file')
            cur = by[nxt]
    return out


def record_block(q, r, tag, extra):
    sub = r['subtier'][:7]
    rel = 'eq' if r.get('distance_exact') else 'ge'
    out = [f"// {tag} [{r['n']}, {r['k']}, {r['d']}]_{q} (codetables LB={r['grassl_lb']}, 2026 floor={r['public_floor_2026']}, "
           f"+{r['gain']}, {sub}) | {r['technique']}", basis_line(r)]
    out += extra
    m = r.get('magma_run')
    if m:
        out.append(f"// Run in Magma V{m['magma_version']} on {m['date']} ({m['service']}): "
                   f"MinimumWeight = {m['minimum_weight']} in {m['seconds']} s")
    out += matrix_block(r)
    out += ['t0 := Cputime();', 'dm := MinimumWeight(C);', f"assert dm {rel} {r['d']};",
            f'printf "PASS {tag} [%o,%o,%o]_{q} (claimed {rel} {r["d"]}, {sub}) in %o s\\n", {r["n"]}, {r["k"]}, dm, Cputime(t0);',
            'passed +:= 1;', '']
    return out


def preamble(q, recs, first_lines):
    a = sum(1 for r in recs if r['subtier'].startswith('Tier 2A'))
    ex = sum(1 for r in recs if r.get('distance_exact'))
    n = len(recs)
    ran = sum(1 for r in recs if r.get('magma_run'))
    out = first_lines + [
        AUTHOR,
        '// These records were checked with our own programs.  Each MinimumWeight call below needs more',
        '// than the 120 s the Sydney online calculator allows, and most are expected to need far more.',
        f'// We have run {ran} of the blocks below in Magma; each of those is marked "Run in Magma".  The',
        '// script is for a local Magma installation.  See submissions/tier2_custom_verified/README.md.',
        f'// Count: {n} records ({a} Tier 2A: two of our own programs; {n - a} Tier 2B: one of our own programs)',
        f'// Assertion: "dm eq d" for the {ex} records stored with a codeword of weight d,',
        f'//            "dm ge d" for the other {n - ex}, where only the lower bound is claimed.',
        f'// Field representation: {HEAD[q][1]}', '']
    out += HEAD[q][0].rstrip('\n').split('\n')
    out += ['passed := 0;', '']
    return out


def script_all(q, recs):
    out = preamble(q, recs, [f'// Magma script for the Tier-2 records over GF({q}).  NOT RUN BY US AS A WHOLE.'])
    for i, r in enumerate(recs, 1):
        out += record_block(q, r, f'#{i:03d}', [])
    out.append(f'printf "ALL %o / {len(recs)} TIER-2 GF({q}) CODES PASSED!\\n", passed;')
    return '\n'.join(out) + '\n'


def script_parents(q, recs):
    root = roots(recs)
    parents = sorted((r for r in recs if r['basis']['type'] in PARENT_TYPES), key=lambda r: (r['k'], r['n']))
    followers = {}
    for cell, p in root.items():
        if p != 'tier1' and p != cell:
            followers.setdefault(p, []).append(cell)
    follow = sum(len(v) for v in followers.values())
    from_t1 = sum(1 for p in root.values() if p == 'tier1')
    assert len(parents) + follow + from_t1 == len(recs)
    first = [
        f'// Magma script for the PARENT codes of the Tier-2 records over GF({q}).  NOT RUN BY US AS A WHOLE.',
        f'// {len(parents)} of the {len(recs)} Tier-2 records over GF({q}) are here: those whose stated distance rests directly',
        f'// on a run of our own programs.  {follow} further records follow from one of these by shortening,',
        '// puncturing, padding or taking a subcode' + (f', and {from_t1} from a Tier-1 record' if from_t1 else '') + '.',
        '// Order: smallest dimension first, then length.  Dimension is only a rough guide to running time.',
        '// The script stops at the first failed assertion.  Each record is self-contained, so any block can',
        '// be run on its own after the lines that define the field.']
    out = preamble(q, parents, first)
    for i, r in enumerate(parents, 1):
        f = followers.get((r['n'], r['k']), [])
        out += record_block(q, r, f'P{i:03d}', [f'// {len(f)} further Tier-2 record(s) rest on this code.'])
    out.append(f'printf "ALL %o / {len(parents)} TIER-2 GF({q}) PARENT CODES PASSED!\\n", passed;')
    return '\n'.join(out) + '\n', len(parents), follow, from_t1


def main():
    root = sys.argv[1]
    for q in (8, 9):
        recs = load(root + '/submissions/tier2_custom_verified/' + FILES[q])
        base = root + f'/submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf{q}'
        open(base + '.m', 'wb').write(script_all(q, recs).encode('utf-8'))
        print('wrote', base + '.m', 'for', len(recs), 'records')
        text, n, follow, t1 = script_parents(q, recs)
        open(base + '_parents.m', 'wb').write(text.encode('utf-8'))
        print('wrote', base + '_parents.m', 'for', n, 'parents;', follow, 'records follow from them;', t1, 'from Tier 1')


if __name__ == '__main__':
    main()
