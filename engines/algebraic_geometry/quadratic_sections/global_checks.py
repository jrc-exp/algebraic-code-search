"""After puncturing, append up to three arbitrary ambient linear checks over GF(2), GF(3) or GF(4)."""
import argparse
from functools import cache
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from field_quotient import points
from projective_lines import archive,bank,field,matrix_product,spectrum


def native(exe,q,g,goals,retain,budget):
    k,n=g.shape
    add,mul,_,_=field(q)
    text="\n".join([f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
                    "0 "*(3*257),*["".join(map(str,r)) for r in g]," ".join(map(str,(retain,budget,*goals)))])+"\n"
    output=subprocess.check_output([exe,"--global-checks"],input=text,text=True,stderr=subprocess.DEVNULL).splitlines()
    return int(output[0]),[list(map(int,s.split())) for s in output[1:]]


def columns(q,k,values):
    return (np.array(values)[:,None]//(q**np.arange(k))%q).T.astype(np.uint8)


def control(exe):
    rng=np.random.default_rng(9143)
    for q in (2,3,4):
        k=4 if q==2 else 3
        pts,hits=points(q,k)
        g=np.column_stack((np.eye(k,dtype=np.uint8),rng.integers(0,q,(k,11),dtype=np.uint8)))
        weights=np.count_nonzero(matrix_product(q,pts,g),axis=1)
        ds=[max(int((weights+hits[:,cols].sum(axis=1)).min()) for cols in combinations_with_replacement(range(len(pts)),t)) for t in (1,2,3)]
        for delta in (-1,0,1):
            goals=[d+delta for d in ds]
            d,rows=native(exe,q,g,goals,10000,10000000)
            assert d==weights.min()
            found=set()
            for t,target,_,_,_,_,limited,count,*ids in rows:
                assert not limited and len(ids)==count
                if ids:
                    final=np.column_stack((g,columns(q,k,ids)))
                    assert min(w for w in spectrum(q,final) if w)>=target
                    found.add(t)
            assert found==({1,2,3} if delta<=0 else set())


def cut_sets(g,depth,extra,rng):
    n=g.shape[1]
    spans=[tuple(range(n-j,n)) for j in range(depth+1)]
    spans.extend(tuple(sorted(map(int,rng.choice(n,min(n,2+i%5),replace=False)))) for i in range(extra))
    return list(dict.fromkeys(spans))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--q",required=True,type=int,choices=(2,3,4))
    cli.add_argument("--parent",nargs=2,type=int)
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--depth",type=int,default=7)
    cli.add_argument("--random",type=int,default=0)
    cli.add_argument("--clusters",type=int,default=0,help="Also try this many saved dual-support clusters per donor")
    cli.add_argument("--retain",type=int,default=1536)
    cli.add_argument("--budget",type=int,default=1200000)
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    control(exe)
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_2026.txt").read_text().splitlines() if s.startswith(f"GF{q} "))
    if q==2:
        records.extend([(n+1,k,d+1) for n,k,d in records if d%2])
    @cache
    def floor(n,k):
        return max((d-max(0,m-(j-k)-n) for m,j,d in records if j>=k),default=0)
    clustered={}
    if args.clusters:
        for path in sorted(HERE.glob(f"dual_clusters_{q}_*.json")):
            for case in json.loads(path.read_text())["trials"]:
                dest=clustered.setdefault(case["parent"],set())
                dest.update(tuple(map(int,t["label"].removeprefix("dual_support_").split("_"))) for t in case["trials"])
    best,logs={},[]
    for rows,(file,index,parent) in donors.items():
        k,n=parent["k"],parent["n"]
        if k<3 or n>256 or q**k>args.messages or args.parent and [n,k]!=args.parent:
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        rng=np.random.default_rng(int(sha[:16],16))
        cuts=cut_sets(g,min(args.depth,n-k),args.random,rng)
        choices=sorted(clustered.get(sha,()))
        rng.shuffle(choices)
        cuts=list(dict.fromkeys([*cuts,*choices[:args.clusters]]))
        log=dict(parent=sha,n=n,k=k,cuts=[])
        logs.append(log)
        for drop in cuts:
            length=n-len(drop)
            goals=[]
            for t in (1,2,3):
                nn=length+t
                prior=max(floor(nn,k),best.get((nn,k),{}).get("d",0))
                goals.append(prior+1 if (nn,k) in table and prior<min(table[nn,k][1],parent["d"]+t) else 0)
            if not any(goals):
                continue
            base=np.delete(g,drop,axis=1)
            md,stats=native(exe,q,base,goals,args.retain,args.budget)
            if not drop and md!=parent["d"]:
                log["parent_distance_mismatch"]=md
                break
            details=[]
            log["cuts"].append(dict(drop=drop,d=md,goals=goals,trials=details))
            for t,d,mandatory,eligible,retained,work,limited,count,*values in stats:
                assert count==len(values)
                details.append(dict(t=t,target=d,mandatory=mandatory,eligible_before_witness=eligible,retained=retained,
                                    pair_or_triple_checks=work,limited=limited,witness=values))
                if not values:
                    continue
                add=columns(q,k,values)
                final=np.column_stack((base,add))
                h=spectrum(q,final)
                dd=min(w for w in h if w)
                assert dd>=d
                best[length+t,k]=dict(n=length+t,k=k,d=dd,A_d=h[dd],spectrum=h,rows=["".join(map(str,row)) for row in final],
                    file=file,index=index,guaranteed=dd,floor=floor(length+t,k),recipe=dict(parent_sha256=sha,drop=list(drop),columns=add.T.tolist()))
    tag="_".join(map(str,args.parent)) if args.parent else "all"
    name=f"global_checks_{q}_{tag}_{args.depth}_{args.random}_{args.clusters}_{args.retain}_{args.budget}_{args.messages}.json"
    path=archive(HERE/name,dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),[(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
