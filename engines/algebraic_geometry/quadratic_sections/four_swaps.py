"""Census all one-column swaps of rank-five parity checks and score their weight-five words."""
import argparse
from itertools import combinations,product
import json
from math import comb
from pathlib import Path

import numpy as np

from audit import HERE
from four_general import verify
from four_high_cells import certify
from projective_lines import archive,field,matrix_product


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--checker",required=True,type=Path)
    a=p.parse_args()
    src=json.loads(a.source.read_text())
    q,n=src["field"],src["n"]
    assert 5<=n<63
    add,mul,_,inv=field(q)
    powers=q**np.arange(5)
    ids=np.arange(q**5)
    vectors=(ids[:,None]//powers%q).astype(np.uint8)
    first=vectors[np.arange(len(ids)),(vectors!=0).argmax(axis=1)]
    canonical=mul[vectors,inv[first,None]]@powers
    points=ids[first==1]
    normals=vectors[points]
    choose5=np.array([comb(i,5) for i in range(n+1)])
    best=min(c["A_d"] for c in src["representatives"])
    start=best
    winner=None
    cases=[]
    for code in src["representatives"]:
        pts=code["points"]
        h=verify(q,5,pts).T
        # A blocker is a set of <=3 retained columns spanning the proposed point.
        # Deleting one column frees it precisely when it hits every blocker.
        all_bits=(1<<n)-1
        allowed=np.full(q**5,all_bits,dtype=np.int64)
        for width in (1,2,3):
            subs=np.array(list(combinations(range(n),width)))
            masks=np.sum(1<<subs,axis=1)
            for scalars in product(range(1,q),repeat=width-1):
                v=h[subs[:,0]]
                for j,s in enumerate(scalars,1):
                    v=add[v,mul[s,h[subs[:,j]]]]
                np.bitwise_and.at(allowed,canonical[v@powers],masks)
        incidence=(matrix_product(q,normals,h.T)==0)
        zeros=incidence.sum(axis=1)
        # Every dependent five-set lies in exactly one projective hyperplane
        # because any four of its points are independent.
        assert int(choose5[zeros].sum())*(q-1)==code["A_d"]
        extras=points[allowed[points]==all_bits].tolist()
        allowed[pts]=0
        swaps=0
        lowest=None
        for i in range(n):
            for x in points[(allowed[points]&(1<<i))!=0]:
                swaps+=1
                zx=(matrix_product(q,normals,vectors[x,:,None])[:,0]==0)
                value=int(choose5[zeros-incidence[:,i]+zx].sum())*(q-1)
                lowest=value if lowest is None else min(lowest,value)
                if value<best:
                    child=pts.copy()
                    child[i]=int(x)
                    winner=certify(q,a.checker.resolve(),child)
                    assert value==winner["A_d"]
                    winner.update(parent_sha256=code["matrix_sha256"],removed=pts[i],added=int(x))
                    best=value
        cases.append(dict(parent=code["matrix_sha256"],A_d=code["A_d"],direct_extensions=extras,
                          legal_swaps=swaps,lowest_swap_A_d=lowest))
    out=archive(HERE/f"four_swaps_{q}_{n}_{a.source.stem}.json",dict(field=q,n=n,source=a.source.name,
                initial_A_d=start,best_A_d=best,cases=cases,winner=winner))
    print(out.name,"parents",len(cases),"swaps",sum(c["legal_swaps"] for c in cases),
          "extensions",sum(len(c["direct_extensions"]) for c in cases),"best",best,flush=True)


if __name__=="__main__":
    main()
