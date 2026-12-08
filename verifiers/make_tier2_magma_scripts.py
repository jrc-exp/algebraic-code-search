"""Write submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf{8,9}.m from the record files.

These scripts have NOT been run by us: every MinimumWeight call in them is expected to need far more
than the 120 seconds the Sydney online calculator allows, which is why the records are Tier 2.  They
are for someone with a local Magma installation.

Per record the script asserts length, dimension and rank, then
    dm eq d   if a codeword of weight exactly d is stored with the record (then d is the exact value
              provided our lower bound is right), or
    dm ge d   otherwise (we claim only the lower bound).

usage: make_tier2_magma_scripts.py <repo_root>            write the two scripts
       make_tier2_magma_scripts.py <repo_root> --legacy <json> <m_file>
                                                           check the generator against a 2.0.x script:
                                                           the matrix blocks must come out identical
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
    lines.append('dm := MinimumWeight(C);')
    return lines


def basis_line(r):
    b = r.get('basis')
    if not b:
        return None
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


def script(q, recs, legacy):
    n = len(recs)
    a = sum(1 for r in recs if r['subtier'].startswith('Tier 2A'))
    out = []
    if legacy:
        out += [f'// Local-Magma Verification Script — Tier-2 Custom-Prover Linear Code Records over GF({q})',
                '// Author: Joseph Ryan Crawford (Independent Researcher, joseph.r.crawford@gmail.com)',
                "// Note: These codes exceed the public Sydney Magma V2.30-1 online calculator's 120s CPU limit",
                '//       and were proven locally using custom exact bit-sliced AVX-512 / Blackwell CUDA BZ provers.',
                '//       Intended for verification on a local licensed Magma installation.',
                f'// Count: {n} strictly unique records ({a} Tier 2A dual-program + {n - a} Tier 2B GPU/BZ)']
    else:
        ex = sum(1 for r in recs if r.get('distance_exact'))
        out += [f'// Magma script for the Tier-2 records over GF({q}).  NOT RUN BY US.',
                '// Author: Joseph Ryan Crawford (Independent Researcher, joseph.r.crawford@gmail.com)',
                '// These records were checked only with our own programs, never in Magma: each MinimumWeight call',
                '// below is expected to need far more than the 120 s the Sydney online calculator allows.  The',
                '// script is for a local Magma installation.  See submissions/tier2_custom_verified/README.md.',
                f'// Count: {n} records ({a} Tier 2A: two of our own programs; {n - a} Tier 2B: one of our own programs)',
                f'// Assertion: "dm eq d" for the {ex} records stored with a codeword of weight d,',
                f'//            "dm ge d" for the other {n - ex}, where only the lower bound is claimed.']
    out += [f'// Field representation: {HEAD[q][1]}', '']
    out += HEAD[q][0].rstrip('\n').split('\n')
    out += ['passed := 0;', '']
    for i, r in enumerate(recs, 1):
        sub = r['subtier'][:7]
        out.append(f"// #{i:03d} [{r['n']}, {r['k']}, {r['d']}]_{q} (codetables LB={r['grassl_lb']}, 2026 floor={r['public_floor_2026']}, "
                   f"+{r['gain']}, {sub}) | {r['technique']}")
        if not legacy and basis_line(r):
            out.append(basis_line(r))
        out += matrix_block(r)
        rel = 'eq' if r.get('distance_exact') else 'ge'
        out.append(f"assert dm {rel} {r['d']};")
        out.append(f'printf "PASS #{i:03d} [%o,%o,%o]_{q} (claimed {rel} {r["d"]}, {sub})\\n", {r["n"]}, {r["k"]}, dm;')
        out += ['passed +:= 1;', '']
    out.append(f'printf "ALL %o / {n} TIER-2 GF({q}) CODES PASSED!\\n", passed;')
    return '\n'.join(out) + '\n'


def main():
    root = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == '--legacy':
        recs = load(sys.argv[3])
        want = open(sys.argv[4], 'rb').read().replace(b'\r\n', b'\n').decode('utf-8')
        got = script(recs[0]['q'], recs, True)
        print('identical to the 2.0.x script:', got == want)
        if got != want:
            for i, (x, y) in enumerate(zip(got.split('\n'), want.split('\n'))):
                if x != y:
                    print('first difference at line', i + 1)
                    print('  generated:', x[:160])
                    print('  stored   :', y[:160])
                    break
        sys.exit(0 if got == want else 1)
    for q in (8, 9):
        recs = load(root + '/submissions/tier2_custom_verified/' + FILES[q])
        path = root + f'/submissions/tier2_custom_verified/magma_scripts/verify_tier2_gf{q}.m'
        open(path, 'wb').write(script(q, recs, False).encode('utf-8'))
        print('wrote', path, 'for', len(recs), 'records')


if __name__ == '__main__':
    main()
