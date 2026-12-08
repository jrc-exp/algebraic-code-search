"""Joint search of all 17-point partial shapes, independent circle signs and short tails."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from extend import space
from joint_signs import batch_search,control
from partial_signs import REPS,core,patterns
from run import combine


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--full-mask",type=int,default=7663)
    cli.add_argument("--circle",type=int,default=13)
    cli.add_argument("--phase",type=int,default=0)
    cli.add_argument("--max-rank",type=int,default=5)
    cli.add_argument("--max-tail",type=int,default=6)
    cli.add_argument("--per-cell",type=int,default=24,help="domain limit per shape size, rank and tail; zero means all")
    cli.add_argument("--budget",type=int,default=100000)
    args=cli.parse_args()
    assert 0<=args.circle<15 and 0<=args.phase<255 and 0<args.full_mask<32768
    full=[j for j in range(15) if args.full_mask>>j&1]
    assert args.circle not in full and 6<=len(full)<=14 and 1<=args.max_rank<=6
    control(args.solver.resolve())
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    weight_arrays=[[w.bit_count() for w in patterns(j,0)] for j in full]
    data=b"".join(bytes(p) for p in zip(*weight_arrays,strict=True))
    with TemporaryDirectory() as tmp:
        src,dst=Path(tmp)/"orbit.bin",Path(tmp)/"tables.bin"
        src.write_bytes(struct.pack("<III",len(full),len(REPS),0)+data+
                        struct.pack(f"<{len(REPS)}I",*patterns(args.circle,args.phase)))
        subprocess.run([args.cost_solver.resolve(),src,dst],check=True)
        raw=dst.read_bytes()
    masks=np.frombuffer(raw,dtype="<u4",count=7712)
    table=np.frombuffer(raw,dtype=np.uint8,offset=4*7712).reshape(2<<len(full),7712)
    counts=np.array([int(v).bit_count() for v in masks])
    assert np.all(masks[1:]>masks[:-1]) and masks[0]==0 and masks[-1]==131071
    for pos in (150,1933,4731,7133):
        _,rows,blocks=core(full,args.circle,args.phase,int(masks[pos]))
        words=space(rows)
        for sign in (0,3,1<<len(full),((pos*91)%(len(table)-1))+1):
            value=combine(blocks,sign)
            assert table[sign,pos]==min((w^value).bit_count() for w in (words if sign else words[1:]))
    # A rank-r set of nonzero sign vectors has 2^r-1 distinct members. A t-column
    # binary tail contributes exactly t*2^(r-1) ones across those messages.
    size=(1<<args.max_rank)-1
    top=np.partition(table[1:].T.copy(),-size,axis=1)[:,-size:].copy()
    top.sort(axis=1)
    top=top.astype(np.int16)
    groups=defaultdict(list)
    bins=[]
    for count in range(1,17):
        n0=17*len(full)+count
        for r in range(1,args.max_rank+1):
            length=(1<<r)-1
            best=top[:,-length:]
            for t in range(args.max_tail+1):
                n,k=n0+t,16+r
                if (n,k) not in grassl: continue
                target=1+max(grassl[n,k][0],consequences(local,n,k))
                deficit=np.maximum(target-best,0).sum(axis=1)
                eligible=np.nonzero((counts==count)&(table[0]>=target)&(best[:,0]+t>=target)&
                                    (deficit<=t*(1<<(r-1))))[0]
                if not eligible.size: continue
                ordered=sorted(map(int,eligible),key=lambda i:(int(deficit[i]),-int(best[i,0]),-int(table[0,i]),i))
                use=ordered[:args.per_cell] if args.per_cell else ordered
                bin_id=len(bins)
                bins.append(dict(size=count,r=r,t=t,target=target,eligible=len(ordered),tested=len(use)))
                for i in use: groups[i].append((bin_id,(r,t,target)))
    cells={}
    stats=Counter()
    cases=list(groups)
    witness=hashlib.sha256()
    for start in range(0,len(cases),24):
        batch=cases[start:start+24]
        queries=[(table[:,i].tolist(),[job for _,job in groups[i]]) for i in batch]
        for i,answers in zip(batch,batch_search(args.solver.resolve(),queries,args.budget),strict=True):
            for (bin_id,(r,t,target)),(status,probes,_,hit) in zip(groups[i],answers,strict=True):
                stats["probes"]+=probes
                key={-1:"limited",0:"excluded",1:"found"}[status]
                stats[key]+=1
                bins[bin_id][key]=bins[bin_id].get(key,0)+1
                witness.update(struct.pack("<IIiQ",i,bin_id,status,probes))
                if hit is None: continue
                n0=17*len(full)+int(counts[i])
                cell=n0+t,16+r
                if cell in cells and cells[cell]["d"]>=hit["d"]: continue
                _,rows,blocks=core(full,args.circle,args.phase,int(masks[i]))
                signs=[combine(blocks,s)|sum(((c>>j)&1)<<(n0+h) for h,c in enumerate(hit["tail"]))
                       for j,s in enumerate(hit["basis"])]
                cert,_=enumerate_words(rows+signs,n0+t)
                assert cert["d"]==hit["d"] and cert["k"]==16+r
                cells[cell]=dict(**cert,floor=target-1,recipe=dict(subset=int(masks[i]),**hit))
    report=dict(full_mask=args.full_mask,circle=args.circle,phase=args.phase,max_rank=args.max_rank,
                max_tail=args.max_tail,per_cell=args.per_cell,budget=args.budget,necklaces=len(masks),
                table_sha256=hashlib.sha256(raw).hexdigest(),decision_sha256=witness.hexdigest(),
                bins=bins,stats=stats,cells=[cells[k] for k in sorted(cells)])
    tag=f"{args.full_mask}_{args.circle}_{args.phase}_{args.max_rank}_{args.max_tail}_{args.per_cell}_{args.budget}"
    path=HERE/f"necklace_{tag}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,"tested",len(cases),"shapes",stats,"cells",[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
