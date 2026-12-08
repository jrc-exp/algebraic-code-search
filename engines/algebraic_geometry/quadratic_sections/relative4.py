"""Survey GF(4)-valued relative traces of the multiplicative-domain constructions."""
import argparse
from collections import Counter
from functools import cache
import json

import numpy as np

from audit import HERE, ROOT
from run import EXP, LOG, domains


def floor_table():
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf4.json").read_text()).items()}
    records=set()
    for line in (ROOT/"external_floors_expanded_2026-12-06.txt").read_text().splitlines():
        if line.startswith("GF4 "):
            records.add(tuple(map(int,line.split()[1:])))
    for file in [*ROOT.glob("records*.json"),ROOT/"results/tier1_magma_independent.json"]:
        # The dashboard copy duplicates the certificates generated from this survey.
        if file.name=="records_quadratic_gf4_relative_trace.json":
            continue
        raw=json.loads(file.read_text(encoding="utf-8-sig"))
        if isinstance(raw,list):
            default_q=4 if "gf4" in file.stem.lower() else None
            records.update((r["n"],r["k"],r["d"]) for r in raw if isinstance(r,dict) and r.get("q",default_q)==4
                           and "experiments/quadratic_sections/relative4_cells.json" not in str(r.get("provenance",""))
                           and all(isinstance(r.get(j),int) for j in ("n","k","d")))
    @cache
    def floor(n,k):
        return max(table[n,k][0],max((d-max(0,l-(j-k)-n) for l,j,d in records if j>=k),default=0))
    return table,floor


def relative(x):
    return x^EXP[4*LOG[x]%255]^EXP[16*LOG[x]%255]^EXP[64*LOG[x]%255] if x else 0


@cache
def field():
    alphabet=[0,1,EXP[85],EXP[170]]
    tr=np.array([alphabet.index(relative(x)) for x in range(256)],dtype=np.uint8)
    logs=np.array([LOG.get(x,0) for x in range(256)],dtype=np.int32)
    products=np.array(EXP,dtype=np.uint8)[(logs[:,None]+logs[None,:])%255]
    products[0]=0
    products[:,0]=0
    return tr,products


def profiles(e,h):
    tr,mul=field()
    index=255//h
    x=np.array(EXP,dtype=np.uint8).reshape(h,index).T.reshape(-1)
    y=np.array([EXP[e*LOG[v]%255] for v in x],dtype=np.uint8)
    u=np.array(np.repeat(EXP[:index],256).tolist()+[0]*255)
    a=np.array(list(range(256))*index+list(range(1,256)))
    symbols=tr[mul[u[:,None],x]^mul[a[:,None],y]].reshape(-1,index,h)
    return np.stack([(symbols==c).sum(axis=2,dtype=np.uint8) for c in range(4)],axis=2)


def generator(e,h,mask):
    xs=sorted(EXP[j] for j in range(255) if mask>>(j%(255//h))&1)
    alphabet=[0,1,EXP[85],EXP[170]]
    return [[alphabet.index(relative(EXP[(j+p*LOG[x])%255])) for x in xs]
            for p in (1,e) for j in range(4)]


def enumerate4(rows):
    scale=np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]],dtype=np.uint8)
    n=len(rows[0])
    def span(part):
        out=np.zeros((1,n),dtype=np.uint8)
        for r in part:
            out=(out[None,:,:]^scale[:,np.array(r,dtype=np.uint8)][:,None,:]).reshape(-1,n)
        return out
    split=min(7,len(rows))
    small=span(rows[:split])
    hist=np.zeros(n+1,dtype=np.int64)
    for word in span(rows[split:]):
        hist+=np.bincount(np.count_nonzero(small^word,axis=1),minlength=n+1)
    assert hist[0]==1 and int(hist.sum())==4**len(rows)
    d=int(np.flatnonzero(hist[1:])[0]+1)
    return dict(n=n,k=len(rows),d=d,A_d=int(hist[d]),rows=["".join(map(str,r)) for r in rows],
                spectrum={i:int(v) for i,v in enumerate(hist) if v})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--subgroup",type=int,choices=(15,17),default=17)
    cli.add_argument("--min-length",type=int,default=51)
    cli.add_argument("--powers",nargs="+",type=int)
    cli.add_argument("--tail",type=int,default=12)
    cli.add_argument("--outer",type=int,choices=(1,2,3,4),default=1)
    args=cli.parse_args()
    h=args.subgroup
    powers=args.powers or [e for e in range(2,255) if (cl:={(e*4**j)%255 for j in range(4)}) and
                           len(cl)==4 and min(cl)==e]
    masks=[m for m,zero,_,_ in domains(h,args.min_length) if not zero]
    table,floor=floor_table()
    records=[]
    best={}
    for e in powers:
        profile=profiles(e,h)
        counts=Counter()
        survivors=[]
        for mask in masks:
            slots=[i for i in range(255//h) if mask>>i&1]
            n=h*len(slots)
            zero=profile[:,slots,0].sum(axis=1,dtype=np.uint16)
            d=n-int(zero.max())
            if e==powers[0] and mask==masks[len(masks)//2]:
                cert=enumerate4(generator(e,h,mask))
                assert cert["d"]==d
            if d>floor(n,8):
                if n not in best or best[n]["d"]<d:
                    cert=enumerate4(generator(e,h,mask))
                    assert cert["d"]==d
                    best[n]=dict(**cert,recipe=dict(power=e,mask=mask),floor=floor(n,8))
            # Extra row has zero or nonzero GF(4) coefficient; each copy of
            # that coefficient appends one to every word outside the core.
            k=8+args.outer
            viable=[floor(n+t,k)+1-t for t in range(args.tail+1) if (n+t,k) in table
                    and floor(n+t,k)<table[n+t,k][1] and floor(n+t,k)+1<=d]
            if viable:
                survivors.append(dict(mask=mask,n=n,core=d,target=min(viable)))
            counts[d-floor(n,8)]+=1
        records.append(dict(power=e,core_margin_histogram=counts,viable=survivors))
    tag="_".join(map(str,powers)) if args.powers else "all"
    extra=f"_r{args.outer}" if args.outer!=1 else ""
    path=HERE/f"relative4_{h}_{args.min_length}_{args.tail}_{tag}{extra}.json"
    path.write_text(json.dumps(dict(subgroup=h,domains=len(masks),tail=args.tail,exponents=records,
                       cells=[best[n] for n in sorted(best)]),indent=1)+"\n")
    print(path.name,len(powers),len(masks),sum(len(r["viable"]) for r in records),
          [(n,c["d"]) for n,c in sorted(best.items())],flush=True)


if __name__=="__main__":
    main()
