"""Move one coset while preserving its complementary subcode, using exact separation."""
import argparse
from collections import Counter
import json
from time import monotonic

import numpy as np

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline
from hyperplane_switch import restrict


def lanes(word):
    return np.array([(word >> (64*j)) & ((1 << 64)-1) for j in range(4)], dtype=np.uint64)


def words(rows):
    out = np.zeros((1 << len(rows), 4), dtype=np.uint64)
    for j, row in enumerate(rows):
        size = 1 << j
        np.bitwise_xor(out[:size], lanes(row), out=out[size:2*size])
    return out


def weights(vectors):
    return np.bitwise_count(vectors).sum(axis=1, dtype=np.uint16)


def move(coset, original, n, target, radius, seconds):
    from ortools.sat.python import cp_model
    started = monotonic()
    model = cp_model.CpModel()
    flags = [model.new_bool_var(f"v{i}") for i in range(n)]
    model.add(sum(flags) == radius)
    seen = set()

    def constrain(indices):
        for ix in indices:
            i = int(ix)
            if i in seen:
                continue
            seen.add(i)
            w = int.from_bytes(coset[i].astype("<u8", copy=False).tobytes(), "little")
            selected = []
            while w:
                bit = w & -w
                selected.append(flags[bit.bit_length()-1])
                w ^= bit
            # wt(word XOR switch) = wt(word) + radius - 2*overlap.
            model.add(sum(selected) <= (int(original[i])+radius-target)//2)

    def worst(distances, maximum):
        bad = np.flatnonzero(distances < target)
        if len(bad) <= maximum:
            return bad
        order = np.lexsort((bad, distances[bad]))
        # Retain an evenly distributed sample of the lightest layer, then the next.
        first = distances[bad[order[0]]]
        tied = bad[distances[bad] == first]
        if len(tied) >= maximum:
            return tied[np.arange(maximum) * len(tied) // maximum]
        return bad[order[:maximum]]

    constrain(worst(original, 192))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 1931
    probes = 0
    best = 0
    status = "time_limit"
    switch = None
    while monotonic()-started < seconds:
        solver.parameters.max_time_in_seconds = max(.001, seconds-(monotonic()-started))
        answer = solver.solve(model)
        if answer == cp_model.INFEASIBLE:
            status = "excluded"
            break
        if answer == cp_model.UNKNOWN:
            break
        assert answer in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        choice = sum(1 << j for j, v in enumerate(flags) if solver.value(v))
        assert choice.bit_count() == radius
        values = weights(coset ^ lanes(choice))
        d = int(values.min())
        probes += 1
        best = max(best, d)
        if d >= target:
            status, switch = "witness", choice
            break
        cuts = worst(values, 96)
        assert len(cuts) and not any(int(i) in seen for i in cuts)
        constrain(cuts)
    return dict(radius=radius, status=status, tested=probes, best_tested=best if probes else None,
                cuts=len(seen), elapsed_seconds=round(monotonic()-started,3)), switch


def seeds():
    for e in (9, 39, 111):
        name = f"domain_bank_{e}_4_3_6.json"
        c = json.loads((HERE/name).read_text())["cells"][0]
        rows = [int(s[:170][::-1], 2) for s in c["rows"]]
        yield str(e), name, 170, rows, 1 << 16
    name = "neighborhood_cells.json"
    c = json.loads((HERE/name).read_text())["cells"][0]
    normal = sum(int(s[-1]) << j for j,s in enumerate(c["rows"]))
    assert normal == 61057
    yield "220", name, 220, [int(s[:-1][::-1],2) for s in c["rows"]], normal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seconds", type=int, default=10, help="per seed and exact shell")
    cli.add_argument("--radii", nargs="+", type=int, default=[1,2,3,4,5,6,8,12,18,24])
    cli.add_argument("--seeds", nargs="+", default=["9","39","111","220"])
    args = cli.parse_args()
    small = words([31]) ^ lanes(1)
    assert move(small,weights(small),5,2,1,5)[0]["status"] == "witness"
    assert move(small,weights(small),5,3,1,5)[0]["status"] == "excluded"
    grassl, prior = baseline()
    additions = [(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]

    def floor(n,k):
        return max(prior(n,k),consequences(additions,n,k))

    for tag, source, n, rows, normal in seeds():
        if tag not in args.seeds:
            continue
        k = len(rows)
        base = words(restrict(rows,normal,-1))
        core_min = int(weights(base[1:]).min())
        coset = base ^ lanes(rows[(normal & -normal).bit_length()-1])
        original = weights(coset)
        target = min(floor(n,k)+1, floor(n+1,k)+1-floor(n+1,k)%2)
        assert int(original.min()) < target <= core_min and target <= grassl[n,k][1]
        results, cells = [], {}
        for radius in args.radii:
            trial, switch = move(coset,original,n,target,radius,args.seconds)
            if switch is not None:
                shifted = [v ^ (switch if normal >> j & 1 else 0) for j,v in enumerate(rows)]
                trial["positions"] = [j for j in range(n) if switch >> j & 1]
                for tail in range(core_min-int(original.min())+1):
                    nn = n+tail
                    extended = [v | ((((1<<tail)-1)<<n) if normal>>j&1 else 0) for j,v in enumerate(shifted)]
                    for parity in (False,True):
                        length = nn+int(parity)
                        matrix = [v | ((v.bit_count()%2)<<nn) for v in extended] if parity else extended
                        cert,_ = enumerate_words(matrix,length)
                        if cert["d"] > floor(length,k) and (length not in cells or cert["d"] > cells[length]["d"]):
                            cells[length] = dict(**cert,floor=floor(length,k),recipe=dict(seed=tag,normal=normal,
                                radius=radius,positions=trial["positions"],tail=tail,parity=parity))
            results.append(trial)
            name = f"coset_switch_{tag}_{args.seconds}_{'_'.join(map(str,args.radii))}.json"
            (HERE/name).write_text(json.dumps(dict(seed=tag,source=source,n=n,k=k,normal=normal,
                    core_min=core_min,coset_min=int(original.min()),target=target,seconds=args.seconds,
                    requested_radii=args.radii,trials=results,cells=[cells[j] for j in sorted(cells)]),indent=1)+"\n")
        print(name, Counter(r["status"] for r in results), [(j,c["d"]) for j,c in cells.items()],flush=True)


if __name__=="__main__":
    main()
