"""Extend a hierarchy of GF(4) circle signs, including tied or weaker intermediate codes."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit import HERE
from relative4 import enumerate4, floor_table, generator, profiles
from relative4_signs import control,native
from run import EXP


MULT=np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]],dtype=np.uint8)


def add_sign(data,sign):
    # On each block shift the labels of the four symbol-count bins.
    translation=MULT[:,np.asarray(sign,dtype=np.uint8)]
    bins=np.arange(4,dtype=np.uint8)
    return np.concatenate([np.take_along_axis(data,(bins^s[:,None])[None,:,:],axis=2) for s in translation])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--source",default="relative4_17_51_12_all.json")
    cli.add_argument("--seeded",action="store_true")
    cli.add_argument("--budget",type=int,default=300000)
    cli.add_argument("--outer",type=int,default=2,choices=(2,3,4))
    cli.add_argument("--powers",nargs="+",type=int)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--count",type=int,default=0)
    cli.add_argument("--min-length",type=int,default=1)
    cli.add_argument("--max-length",type=int,default=256)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    table,prior=floor_table()
    previous=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    def floor(n,k):
        return max(prior(n,k),max((d-max(0,l-(j-k)-n) for l,j,d in previous if j>=k),default=0))
    source=json.loads((HERE/args.source).read_text())
    h=source["subgroup"]
    index=255//h
    initial={}
    if args.seeded:
        saved=json.loads((HERE/f"relative4_signs_relative4_{h}_51_12_all_1000000.json").read_text())
        initial={(v["power"],v["mask"]):v["sign"] for v in saved["trials"] if v["status"]==1}
    tmax=source["tail"]
    ks=8+args.outer
    work=[(p["power"],v) for p in source["exponents"] if not args.powers or p["power"] in args.powers
          for v in p["viable"] if args.min_length<=v["n"]<=args.max_length and
          (not args.seeded or (p["power"],v["mask"]) in initial)]
    work.sort(key=lambda x:(-x[1]["core"],x[0],x[1]["mask"]))
    end=args.start+args.count if args.count else None
    selected=work[args.start:end]
    log,cells=[],{}
    old_e=None
    for e,v in selected:
        n,mask,core=v["n"],v["mask"],v["core"]
        if e!=old_e:
            profile=profiles(e,h)
            old_e=e
        slots=[j for j in range(index) if mask>>j&1]
        blocks=len(slots)
        assert n==h*blocks
        zero=np.zeros((1,blocks,4),dtype=np.uint8)
        zero[:,:,0]=h
        data=np.concatenate((zero,profile[:,slots,:]))
        signs=[]
        if (e,mask) in initial:
            sign=initial[e,mask]
            core=min(core,n-int(sum(data[:,j,s].astype(np.uint16) for j,s in enumerate(sign)).max()))
            data=add_sign(data,sign)
            signs.append(sign)
        record=dict(power=e,mask=mask,n=n,steps=[])
        log.append(record)
        # The final extension can receive a tail, intermediate subcodes cannot.
        possible=[(floor(n+t,ks)+1,t) for t in range(tmax+1) if (n+t,ks) in table and
                  floor(n+t,ks)+1<=core and floor(n+t,ks)<table[n+t,ks][1]]
        if not possible:
            continue
        intermediate=min(d for d,_ in possible)
        while len(signs)<args.outer:
            last=len(signs)==args.outer-1
            target=min(d-t for d,t in possible if d<=core) if last else intermediate
            response=native(exe,[(data,n-target)],args.budget,True)[0]
            status,nodes,*sign=response
            step=dict(rank=len(signs)+1,target=target,status=status,nodes=nodes)
            record["steps"].append(step)
            if status!=1:
                break
            coset_min=n-int(sum(data[:,j,s].astype(np.uint16) for j,s in enumerate(sign)).max())
            assert coset_min>=target
            step.update(sign=sign,coset_min=coset_min)
            signs.append(sign)
            if last:
                points=sorted((EXP[j+index*i],j) for j in slots for i in range(h))
                rows=generator(e,h,mask)+[[dict(zip(slots,s))[j] for _,j in points] for s in signs]
                for t in range(tmax+1):
                    nn=n+t
                    key=nn,ks
                    d=min(core,coset_min+t)
                    if key not in table or d<=floor(*key) or (key in cells and cells[key]["d"]>=d):
                        continue
                    cert=enumerate4([r+[0]*t for r in rows[:-1]]+[rows[-1]+[1]*t])
                    assert cert["d"]==d
                    cells[key]=dict(**cert,floor=floor(*key),recipe=dict(power=e,mask=mask,signs=signs,tail=t))
            else:
                core=min(core,coset_min)
                data=add_sign(data,sign)
    seed="seed" if args.seeded else "fresh"
    powers="_".join(map(str,args.powers)) if args.powers else "all"
    length_tag=f"_n{args.min_length}_{args.max_length}" if (args.min_length,args.max_length)!=(1,256) else ""
    name=f"relative4_tower_{Path(args.source).stem}_{seed}_{args.outer}_{args.budget}_{powers}_{args.start}_{args.count}{length_tag}.json"
    (HERE/name).write_text(json.dumps(dict(source=args.source,seeded=args.seeded,outer=args.outer,budget=args.budget,
        available=len(work),steps=log,cells=[cells[key] for key in sorted(cells)]),indent=1)+"\n")
    print(name,len(log),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
