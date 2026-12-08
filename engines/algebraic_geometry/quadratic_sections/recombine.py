"""Optimize every offspring between two binary parents with nearby column multisets."""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations
import hashlib
import json
from pathlib import Path
from random import Random

from audit import HERE, enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from partial_circle import control, native


def rows_of(columns, k):
    return [sum(((v >> i) & 1) << j for j,v in enumerate(columns)) for i in range(k)]


def windows(a, b, k, minima, limit, count, rng):
    common = a[2] & b[2]
    left = sorted((a[2]-common).elements())
    right = sorted((b[2]-common).elements())
    if len(left)+len(right)<=limit and common:
        yield list(common.elements()), sorted(left+right), {}
        return
    for j in range(count):
        source, old, new = (a,left,right) if j%2==0 else (b,right,left)
        nr = min(len(old), max(limit//2,limit-len(new)))
        na = min(len(new),limit-nr)
        if not (nr and na):
            continue
        if j//2%3==0:
            removed, added = rng.sample(old,nr), rng.sample(new,na)
        elif j//2%3==1:
            # Similar columns in the trace graph can carry different sign bits.
            removed = rng.sample(old,nr)
            paired = {v & 65535 for v in removed}
            added = sorted(new,key=lambda v: (v & 65535 not in paired,rng.random()))[:na]
        else:
            messages = minima(source[0],source[1],k)
            sample = rng.sample(messages,min(12,len(messages)))
            def score(v):
                return sum((m & v).bit_count()%2 for m in sample)+rng.uniform(-2,2)
            removed = sorted(old,key=score)[:nr]
            added = sorted(new,key=score,reverse=True)[:na]
        fixed = list((source[2]-Counter(removed)).elements())
        yield fixed, sorted(removed+added), dict(anchor=list(source[:2]),removed=removed,added=added)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver", required=True, type=Path)
    cli.add_argument("--limit", type=int, default=20)
    cli.add_argument("--windows", type=int, default=0, help="sampled windows for each pair exceeding the limit")
    cli.add_argument("--seed", type=int, default=41297)
    cli.add_argument("sources", nargs="+")
    args = cli.parse_args()
    assert 1 <= args.limit <= 23
    exe = args.solver.resolve()
    control(exe)
    grassl, local = new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    parents = {}
    codes = {}
    for source in args.sources:
        for index,c in enumerate(json.loads((HERE/source).read_text())["cells"]):
            cols = Counter(int("".join(bits)[::-1],2) for bits in zip(*c["rows"],strict=True))
            key = c["k"], tuple(sorted(cols.items()))
            parents.setdefault(key, (source,index,cols))
            codes[source,index]=c
    @cache
    def minima(source,index,k):
        c=codes[source,index]
        assert k==c["k"]
        return enumerate_words([int(s[::-1],2) for s in c["rows"]],c["n"])[1]
    @cache
    def floor_at(n,k):
        return max(grassl[n,k][0],consequences(local,n,k))
    rng=Random(args.seed)
    records = list(parents.items())
    skipped = 0
    pairs = []
    winners = {}
    digest = hashlib.sha256()
    for ((ka, a), (kb, b)) in combinations(records,2):
        k = ka[0]
        if kb[0] != k:
            continue
        visited=False
        for fixed,pool,recipe in windows(a,b,k,minima,args.limit,args.windows,rng):
            visited=True
            base = rows_of(fixed,k)
            results, raw = native(exe,base,len(fixed),len(pool),[rows_of(pool,k)])
            digest.update(raw.encode())
            pair = len(pairs)
            pairs.append(dict(a=list(a[:2]),b=list(b[:2]),common=len(fixed),pool=len(pool),**recipe))
            for t,(d,ad,mask) in enumerate(results[0]):
                n = len(fixed)+t
                floor = floor_at(n,k)
                if d<=floor or ((n,k) in winners and (-d,ad)>=winners[n,k][0]):
                    continue
                cols = fixed+[v for j,v in enumerate(pool) if mask>>j&1]
                data,_ = enumerate_words(rows_of(cols,k),n)
                assert (data["d"],data["A_d"])==(d,ad)
                winners[n,k]=((-d,ad),dict(**data,recipe=dict(pair=pair,subset=mask),floor=floor))
        skipped+=not visited
    cells = [winners[key][1] for key in sorted(winners)]
    report=dict(sources=args.sources,limit=args.limit,distinct_parents=len(parents),skipped_pairs=skipped,
                pairs=pairs,labeled_subsets=sum(1<<p["pool"] for p in pairs),
                witness_sha256=digest.hexdigest(),cells=cells)
    # Source names are part of the identity so later generations keep their parents' reports.
    tag=hashlib.sha256("\n".join(args.sources).encode()).hexdigest()[:12]
    if args.windows:
        report.update(windows_per_distant_pair=args.windows,seed=args.seed)
        tag+=f"_w{args.windows}_s{args.seed}"
    path=HERE/f"recombine_{args.limit}_{tag}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(pairs),"pairs",report["labeled_subsets"],"subsets",
          [(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
