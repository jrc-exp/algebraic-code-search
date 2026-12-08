"""Select near-table signed orbit codes as parents even when their full domains only tie."""
import argparse
from array import array
from functools import cache
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
import struct

import numpy as np

from audit import HERE,enumerate_words
from circle_outer import core_rows,translate_tables
from compare import consequences
from cyclic_constituents import new_floors
from extend import solve,space
from partial_circle import compress
from run import EXP,combine,domains


def baseline():
    grassl,local=new_floors()
    for name in ("partial_cells.json","neighborhood_cells.json"):
        for c in json.loads((HERE/name).read_text())["cells"]: local.append((c["n"],c["k"],c["d"]))
    @cache
    def floor(n,k): return max(grassl[n,k][0],consequences(local,n,k))
    return grassl,floor


@cache
def field_rows(power):
    return core_rows(power)


def rebuild(power,mask,basis,tail=(),parity=False,h=17):
    index=255//h
    circles=[[EXP[j+index*i] for i in range(h)] for j in range(index) if mask>>j&1]
    points=sorted(x for orbit in circles for x in orbit)
    lookup={x:i for i,x in enumerate(points)}
    blocks=[sum(1<<lookup[x] for x in orbit) for orbit in circles]
    rows=[compress(w,points) for w in field_rows(power)]
    n=len(points)
    for j,b in enumerate(basis):
        rows.append(combine(blocks,b)|sum(((c>>j)&1)<<(n+i) for i,c in enumerate(tail)))
    n+=len(tail)
    if parity:
        rows=[w|((w.bit_count()%2)<<n) for w in rows]
        n+=1
    return n,rows


@cache
def tail_patterns(r,t):
    columns=np.asarray(list(combinations_with_replacement(range(1,1<<r),t)),dtype=np.uint8)
    parity=np.array([[((m&c).bit_count()%2) for m in range(1<<r)] for c in range(1<<r)],dtype=np.uint8)
    weights=sum((parity[columns[:,j]] for j in range(t)),start=np.zeros((len(columns),1<<r),dtype=np.uint8))
    return columns,weights


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--kernel-solver",type=Path,required=True)
    cli.add_argument("--power",type=int,default=127)
    cli.add_argument("--subgroup",type=int,choices=(15,17),default=17)
    cli.add_argument("--slack",type=int,default=4)
    cli.add_argument("--max-rank",type=int,default=3,choices=(1,2,3,4))
    cli.add_argument("--max-tail",type=int,default=6)
    args=cli.parse_args()
    grassl,floor=baseline()
    h=args.subgroup;index=255//h
    masks=[m for m,o,_,_ in domains(h) if not o]
    groups=[sum(1<<EXP[j+index*i] for i in range(h)) for j in range(index)]
    cutoffs={b:min(floor(h*b,16+r)-args.slack for r in range(args.max_rank+1)) for b in {m.bit_count() for m in masks}}
    tables=translate_tables(args.power,args.cost_solver.resolve(),masks,groups,cutoffs)
    offset=0
    bank=[]
    parents={}
    queue=[];meta=[]
    def flush():
        if not queue: return
        answers=solve(args.kernel_solver,queue)
        for (mask,r,table),basis in zip(meta,answers,strict=True):
            if basis is None: continue
            costs=[table[s] for s in space(basis)]
            key=mask,r
            if key not in parents or min(costs)>min(parents[key][1]):
                parents[key]=(basis,costs)
        queue.clear();meta.clear()
    for mask in masks:
        b=mask.bit_count();n=h*b
        size,=struct.unpack_from("<I",tables,offset)
        offset+=4
        cost=array("H");cost.frombytes(tables[offset:offset+2*size]);offset+=2*size
        if cost[0]>=floor(n,16)-args.slack: parents[mask,0]=([],list(cost[:1]))
        if size==1: continue
        for r in range(1,args.max_rank+1):
            for d in range(floor(n,16+r)-args.slack,min(cost[0],h*grassl[b,r][1],floor(n,16+r)+1)+1):
                forbidden={i for i in range(1,size) if cost[i]<d}
                if size-len(forbidden)<1<<r: continue
                queue.append((b,r,forbidden));meta.append((mask,r,cost))
                if len(queue)>=24: flush()
    flush()
    assert offset==len(tables)
    cells={}
    for (mask,r),(basis,costs) in sorted(parents.items()):
        n=h*mask.bit_count();k=16+r
        opts=[(min(costs),[],False)]
        if r:
            for t in range(1,args.max_tail+1):
                if opts[-1][0]==costs[0]: break
                cols,weights=tail_patterns(r,t)
                distances=(weights+np.array(costs,dtype=np.int16)).min(axis=1)
                winner=int(distances.argmax())
                opts.append((int(distances[winner]),cols[winner].tolist(),False))
        opts += [(d+1,tail,True) for d,tail,_ in opts if d%2]
        viable=[]
        for d,tail,parity in opts:
            length=n+len(tail)+int(parity)
            if (length,k) not in grassl: continue
            gain=d-floor(length,k)
            viable.append(dict(n=length,d=d,margin=gain,tail=tail,parity=parity))
            if gain<=0 or ((length,k) in cells and cells[length,k]["d"]>=d): continue
            nn,rows=rebuild(args.power,mask,basis,tail,parity,h)
            assert nn==length
            data,_=enumerate_words(rows,nn)
            assert (data["k"],data["d"])==(k,d)
            cells[length,k]=dict(**data,recipe=dict(mask=mask,basis=basis,tail=tail,parity=parity),floor=floor(nn,k))
        bank.append(dict(mask=mask,r=r,basis=basis,costs=costs,variants=viable))
    report=dict(power=args.power,slack=args.slack,max_rank=args.max_rank,max_tail=args.max_tail,
                domains=len(masks),table_sha256=hashlib.sha256(tables).hexdigest(),parents=bank,
                cells=[cells[nk] for nk in sorted(cells)])
    tag=f"h{h}_" if h!=17 else ""
    if tag: report["subgroup"]=h
    path=HERE/f"domain_bank_{tag}{args.power}_{args.slack}_{args.max_rank}_{args.max_tail}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(bank),"parents",[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
