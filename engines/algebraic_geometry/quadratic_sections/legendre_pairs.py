"""Partially fill two distinct inversion circles with complementary 17-period supports."""
import argparse
from functools import cache
import hashlib
from itertools import permutations
import json
from pathlib import Path

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from partial_circle import base_variants,compress,control,native
from partial_signs import term


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--shape",choices=["legendre","interval"],default="legendre")
    cli.add_argument("--phase",type=int,default=0,help="second circle's nonlinear coefficient exponent")
    args=cli.parse_args()
    assert 0<=args.phase<255
    exe=args.solver.resolve()
    control(exe)
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    @cache
    def floor(n,k):
        return max(grassl[n,k][0],consequences(local,n,k))
    first=sorted({(i*i)%17 for i in range(1,17)}) if args.shape=="legendre" else list(range(8))
    second=sorted(set(range(17))-set(first))
    assert len(first)==8 and len(second)==9
    parents=json.loads((HERE/"outer_127.json").read_text())["cells"]
    digest=hashlib.sha256()
    cases=0
    best={}
    for parent in parents:
        missing=[j for j in range(15) if not parent["mask"]>>j&1]
        for n,k,_,rows,variant in base_variants(parent):
            types=1<<(k-16)
            for a,b in permutations(missing,2):
                left=[term(1<<(j%8),1 if j<8 else 127,a,0) for j in range(16)]
                right=[term(1<<(j%8),1 if j<8 else 127,b,0 if j<8 else args.phase) for j in range(16)]
                for shift in range(17):
                    pos=[(i+shift)%17 for i in second]
                    core=[compress(x,first)|(compress(y,pos)<<8) for x,y in zip(left,right,strict=True)]
                    pools=[core+[(255*((s>>j)&1))|(0x1ff00*((t>>j)&1)) for j in range(k-16)]
                           for s in range(types) for t in range(types)]
                    output,raw=native(exe,rows,n,17,pools)
                    digest.update(raw.encode())
                    cases+=len(pools)
                    for pair,(pool,entries) in enumerate(zip(pools,output,strict=True)):
                        for size,(d,ad,mask) in enumerate(entries):
                            key=n+size,k
                            if key in best and (-d,ad)>=best[key][0]: continue
                            ix=[j for j in range(17) if mask>>j&1]
                            matrix=[w|(compress(v,ix)<<n) for w,v in zip(rows,pool,strict=True)]
                            recipe=dict(parent_mask=parent["mask"],variant=variant,circles=[a,b],shift=shift,
                                        signs=list(divmod(pair,types)),subset=mask)
                            best[key]=((-d,ad),recipe,matrix)
    cells=[]
    frontier=[]
    for (n,k),((neg_d,ad),recipe,matrix) in sorted(best.items()):
        bound=floor(n,k)
        frontier.append(dict(n=n,k=k,d=-neg_d,A_d=ad,floor=bound,recipe=recipe))
        if -neg_d>bound:
            data,_=enumerate_words(matrix,n)
            assert (data["k"],data["d"],data["A_d"])==(k,-neg_d,ad)
            cells.append(dict(**data,recipe=recipe,floor=bound))
    report=dict(shape=args.shape,left=first,right=second,phase=args.phase,pools=cases,
                labeled_subsets=cases*(1<<17),witness_sha256=digest.hexdigest(),cells=cells,frontier=frontier)
    path=HERE/f"pair_pools_{args.shape}_{args.phase}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,cases,"pools",[(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
