"""Enumerate subspaces of a small ternary quotient and redesign their coordinates."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from audit import HERE, ROOT
from projective_lines import archive, bank
from projective_planes import optimal
from ternary_completion_cells import certificate
from ternary_coset import kernel, rref
from ternary_neighbors import inverse
from ternary_suffix import optimize, profile, projective


@cache
def spaces(r, s, q=3):
    """RREF gives exactly one row basis for each s-subspace of GF(q)^r."""
    out = []
    for piv in combinations(range(r), s):
        free = [(i, j) for i in range(s) for j in range(piv[i]+1, r) if j not in piv]
        base = np.zeros((s, r), dtype=np.int8)
        base[np.arange(s, dtype=int), list(piv)] = 1
        for values in product(range(q), repeat=len(free)):
            u = base.copy()
            for (i, j), v in zip(free, values):
                u[i, j] = v
            out.append(u)
    return np.stack(out)


@cache
def class_indices(r, s):
    points, ids, _ = projective(r)
    table = np.zeros(3**r, dtype=np.int32)
    for scale in (1, 2):
        table[(scale*points % 3) @ (3**np.arange(r))] = np.arange(len(ids))+1
    return table[(projective(s)[0] @ spaces(r, s) % 3) @ (3**np.arange(r))]


def split(g, q):
    _, piv = rref(q.T)
    section = np.zeros((q.shape[1], len(g)), dtype=np.int32)
    section[:, piv] = inverse(q[piv])
    contained = np.all(q @ (section @ g % 3) % 3 == g, axis=0)
    return np.flatnonzero(~contained), section


def projections(g, depth, random_count):
    k, n = g.shape
    gram = g @ g.T % 3
    for drop in range(depth+1):
        suffix = g[:, n-drop:]
        yield f"last_{drop}", suffix
        h = (gram-suffix @ suffix.T) % 3
        yield f"gram_without_{drop}", h
        yield f"gram_and_last_{drop}", np.column_stack((gram, suffix))
    rng = np.random.default_rng(61908)
    for j in range(random_count):
        idx = rng.choice(n, size=min(n, 4+j%2), replace=False)
        yield "positions_"+"_".join(map(str, idx)), g[:, idx]


def control():
    expected = {(4, 1):40, (4, 2):130, (5, 3):1210}
    for (r, s), count in expected.items():
        u, idx = spaces(r, s), class_indices(r, s)
        assert len(u) == count and len({tuple(sorted(row)) for row in idx}) == count
        assert all(len(set(row)) == (3**s-1)//2 for row in idx)
    g = np.array([[1,0,1,0,1],[0,1,1,0,1],[0,0,0,1,2]],dtype=np.int32)
    keep, section = split(g, g[:, :2])
    assert keep.tolist() == [3,4] and np.array_equal(section @ g[:, :2], np.eye(2))


def search(exe, g, q, delta, max_loss, budget, floors, best, source, log):
    k, n = g.shape
    r = q.shape[1]
    keep, section = split(g, q)
    head = g[:,keep]
    if not len(keep) or r >= k:
        return
    core, costs = profile(exe, head, q)
    cost_table = np.r_[core, costs]
    log.update(rank=r,removed=n-len(keep),core=core)
    radical = kernel(q.T)
    counts = Counter()
    solves = 0
    for s in range(max(0,r-max_loss), min(3,r)+1):
        kk = k-r+s
        planes = spaces(r,s)
        projected = cost_table[class_indices(r,s)] if s else np.empty((1,0),dtype=np.int32)
        for t in range(0, min(n-len(keep)+delta,256-len(keep))+1):
            nn = len(keep)+t
            floor, upper = floors(nn,kk)
            target = max(floor,best.get((nn,kk),{}).get("d",0))+1
            if target>min(core,upper) or (not s and t):
                continue
            if s:
                deficits = np.maximum(0,target-projected)
                ok = (deficits.max(axis=1)<=t) & (deficits.sum(axis=1)<=3**(s-1)*t)
                if s==3 and np.any(ok):
                    ok[ok] = np.max(deficits[ok] @ (1-projective(3)[2]),axis=1)<=3*t
                ids = np.flatnonzero(ok)
            else:
                ids = [0]
            counts["past_incidence_bound"] += len(ids)
            for ix in ids:
                c = projected[ix]
                if s==3 and t:
                    if solves>=budget:
                        counts["skipped_milp_budget"] += 1
                        continue
                    mult,status=optimal(3,c,core,t,target,.25)
                    solves+=1
                    counts[status]+=1
                elif s:
                    if t==0:
                        mult=np.zeros(len(c),dtype=np.int32) if c.min()>=target else None
                    else:
                        mult,_=optimize(c,core,s,t,target,.25)
                else:
                    mult=np.zeros(0,dtype=np.int32)
                if mult is None:
                    continue
                distance=min(core,int((c+projective(s)[2]@mult).min())) if s else core
                if distance<target:
                    continue
                transform=np.vstack((radical,planes[ix]@section%3))
                add=np.zeros((kk,t),dtype=np.int32)
                if t:
                    add[-s:]=np.repeat(projective(s)[0].T,mult,axis=1)
                final=np.column_stack((transform@head%3,add))
                cert=certificate(final.astype(np.int8))
                assert cert["d"]==distance
                best[nn,kk]=dict(**cert,file=source[0],index=source[1],guaranteed=distance,floor=floor,
                    recipe=dict(parent_sha256=source[2],label=log["label"],keep=keep.tolist(),
                                transform=transform.tolist(),columns=add.T.tolist()))
                target=distance+1
                if target>min(core,upper):
                    break
    log.update(counts=dict(counts),milp_calls=solves)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--rank",type=int,choices=(3,4,5,6),default=5)
    cli.add_argument("--loss",type=int,default=2)
    cli.add_argument("--delta",type=int,default=10)
    cli.add_argument("--depth",type=int,default=8)
    cli.add_argument("--random",type=int,default=0)
    cli.add_argument("--budget",type=int,default=40)
    cli.add_argument("--max-dim",type=int,default=15)
    args=cli.parse_args()
    control()
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf3.json").read_text()).items()}
    records,donors=bank(3)
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines() if s.startswith("GF3 "))
    for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
        records.append((c["n"],c["k"],c["d"]))
        donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    @cache
    def floors(n,k):
        if (n,k) not in table:
            return 1000,0
        return max(d-max(0,m-(j-k)-n) for m,j,d in records if j>=k),table[n,k][1]
    logs,best=[],{}
    for rows,(file,index,c) in donors.items():
        n,k=c["n"],c["k"]
        if n>256 or k>args.max_dim or args.parent and [n,k]!=args.parent:
            continue
        g=np.array([list(map(int,row)) for row in rows],dtype=np.int32)
        sha=sha256("".join(rows).encode()).hexdigest()
        seen=set()
        for label,cols in projections(g,args.depth,args.random):
            q=rref(cols.T)[0].T
            if not 1<=q.shape[1]<=min(k-1,args.rank) or q.tobytes() in seen:
                continue
            seen.add(q.tobytes())
            log=dict(parent=sha,n=n,k=k,label=label)
            search(args.solver.resolve(),g,q,args.delta,args.loss,args.budget,floors,best,(file,index,sha),log)
            logs.append(log)
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    path=HERE/f"ternary_quotient_{tag}_{args.rank}_{args.loss}_{args.depth}_{args.delta}_{args.random}_{args.budget}_{args.max_dim}.json"
    path=archive(path,dict(trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
