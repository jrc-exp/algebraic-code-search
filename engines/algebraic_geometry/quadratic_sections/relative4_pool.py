"""Puncture, add or exchange a full circle against any subset of a new GF(4) circle."""
import argparse
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

from audit import HERE
from relative4 import enumerate4,field,floor_table
from run import EXP


def planes(row):
    a=sum((int(x)&1)<<j for j,x in enumerate(row))
    b=sum(((int(x)>>1)&1)<<j for j,x in enumerate(row))
    return ((a,b),(b,a^b))


def native(exe,rows,pools):
    k,n,p=len(rows),len(rows[0]),len(pools[0][0])
    lines=[f"{n} {k} {p} {len(pools)}"]
    for r in rows:
        for pair in planes(r):
            lines.append(" ".join(f"{(v>>(64*j))&((1<<64)-1):x}" for v in pair for j in range(4)))
    for pool in pools:
        lines.append(" ".join(f"{a|(b<<32):x}" for r in pool for a,b in planes(r)))
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    result=[]
    for line in raw.splitlines():
        values=list(map(int,line.split()))
        assert len(values)==3*(p+1)
        result.append([tuple(values[i:i+3]) for i in range(0,len(values),3)])
    assert len(result)==len(pools)
    return result,raw


def control(exe):
    base=[[1,0,0,2,1],[0,1,0,3,2],[0,0,1,1,1]]
    pools=[[[1,3,0,2,2],[0,1,1,2,0],[2,1,3,0,2]],[[1,1,1,0,2],[0,2,0,1,0],[1,3,1,3,0]]]
    results,_=native(exe,base,pools)
    for pool,result in zip(pools,results,strict=True):
        best={}
        for s in range(32):
            pos=[j for j in range(5) if s>>j&1]
            cert=enumerate4([r+[w[j] for j in pos] for r,w in zip(base,pool,strict=True)])
            score=(-cert["d"],cert["A_d"],s)
            best[len(pos)]=min(score,best.get(len(pos),score))
        assert result==[(-d,a,s) for t in sorted(best) for d,a,s in [best[t]]]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",required=True)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--subgroup",type=int,default=17,choices=(15,17))
    cli.add_argument("--mode",choices=("add","cut","trade"),default="add")
    cli.add_argument("--phases",nargs="+",type=int,default=[0])
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    h=args.subgroup
    index=255//h
    table,prior=floor_table()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    @cache
    def floor(n,k):
        return max(prior(n,k),max((d-max(0,l-(s-k)-n) for l,s,d in new if s>=k),default=0))
    tr,_=field()
    source=json.loads((HERE/args.source).read_text())
    cells,frontier={},{}
    tested=0
    digest=sha256()
    for ix,c in enumerate(source["cells"]):
        k=c["k"]
        mask,e=c["recipe"]["mask"],c["recipe"]["power"]
        slots=[j for j in range(index) if mask>>j&1]
        pts=sorted((EXP[j+index*i],j) for j in slots for i in range(h))
        matrix=[list(map(int,s)) for s in c["rows"]]
        for length in sorted({len(pts),c["n"]}):
            full=[r[:length] for r in matrix]
            for removed in ([-1] if args.mode=="add" else slots):
                drop=[j for j,(_,s) in enumerate(pts) if s==removed]
                remaining=sorted(set(range(length))-set(drop))
                base=[[r[j] for j in remaining] for r in full]
                pool_list,meta=[],[]
                if args.mode=="cut":
                    pool_list.append([[r[j] for j in drop] for r in full])
                    meta.append((removed,0,()))
                else:
                    for j in range(index):
                        if j in slots:
                            continue
                        for phase in args.phases:
                            group=[]
                            for power,offset in ((1,0),(e,phase)):
                                for b in range(4):
                                    group.append([int(tr[EXP[(b+offset+power*(j+index*i))%255]]) for i in range(h)])
                            for sign in product(range(4),repeat=k-8):
                                pool_list.append(group+[[s]*h for s in sign])
                                meta.append((j,phase,sign))
                if not pool_list:
                    continue
                results,raw=native(exe,base,pool_list)
                digest.update(raw.encode())
                tested+=len(results)
                for pool,(j,phase,sign),result in zip(pool_list,meta,results,strict=True):
                    for t,(d,ad,s) in enumerate(result):
                        n=len(remaining)+t
                        key=n,k
                        if key not in table or d<floor(*key):
                            continue
                        recipe=dict(source=args.source,index=ix,base_length=length,removed=removed,added=j,
                                    phase=phase,sign=sign,subset=s,mode=args.mode)
                        score=(-d,ad)
                        if key not in frontier or score<(-frontier[key]["d"],frontier[key]["A_d"]):
                            frontier[key]=dict(n=n,k=k,d=d,A_d=ad,recipe=recipe)
                        if d<=floor(*key) or (key in cells and score>=(-cells[key]["d"],cells[key]["A_d"])):
                            continue
                        pos=[b for b in range(h) if s>>b&1]
                        cert=enumerate4([r+[w[b] for b in pos] for r,w in zip(base,pool,strict=True)])
                        assert (cert["d"],cert["A_d"])==(d,ad)
                        cells[key]=dict(**cert,recipe=recipe,floor=floor(*key))
    tag="_".join(map(str,args.phases))
    name=f"relative4_pool_{Path(args.source).stem}_{args.mode}_{tag}.json"
    (HERE/name).write_text(json.dumps(dict(source=args.source,subgroup=h,mode=args.mode,phases=args.phases,
        pools=tested,decisions_sha256=digest.hexdigest(),frontier=[frontier[k] for k in sorted(frontier)],
        cells=[cells[k] for k in sorted(cells)]),indent=1)+"\n")
    print(name,tested,[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
