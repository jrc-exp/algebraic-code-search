"""Convert extension-field generators to prime-field codes with simplex or partial inner codes."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit import HERE,ROOT
from field_quotient import echelon,native_profile,points
from projective_lines import archive,bank,field


def expand(Q,q,s,g,chosen,phases):
    """Each selected inner coordinate is a prime-field linear functional on a symbol."""
    mul=field(Q)[1]
    pt=points(q,s)[0]
    digits=(np.arange(Q)[:,None]//(q**np.arange(s)))%q
    evaluations=(digits@pt.T%q).astype(np.uint8)
    raw=np.concatenate([mul[q**j,g] for j in range(s)],axis=0)
    values=mul[raw,phases]
    return evaluations[values][:,:,chosen].reshape(len(raw),-1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",type=int,required=True,choices=(4,8,9))
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--slack",type=int,default=3)
    cli.add_argument("--patterns",type=int,default=4)
    args=cli.parse_args()
    Q=args.q
    q,s={4:(2,2),8:(2,3),9:(3,2)}[Q]
    _,donors=bank(Q)
    table={tuple(map(int,a.split(","))):v for a,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    comp,prior=bank(q)
    comp.extend((n,k,v[0]) for (n,k),v in table.items())
    comp.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_2026.txt").read_text().splitlines() if line.startswith(f"GF{q} "))
    if q==2:
        comp.extend([(n+1,k,d+1) for n,k,d in comp if d%2])
    from functools import cache
    @cache
    def floor(n,k):
        return max((d-max(0,l-(j-k)-n) for l,j,d in comp if j>=k),default=0)
    pt=points(q,s)[0]
    rng=np.random.default_rng(2531)
    retained,attempts=[],[]
    seen=set()
    for rows,(src,index,p) in donors.items():
        k,n=p["k"],p["n"]
        if Q**k>args.messages or n>256:
            continue
        g=np.array([list(map(int,t)) for t in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        for length in range(1,min(len(pt),256//n)+1):
            # At a full simplex, nonzero symbols have known constant weight.
            if length==len(pt) and p["d"]*(Q//q)<floor(n*length,k*s)-args.slack:
                continue
            subsets=list(combinations(range(len(pt)),length))
            if len(subsets)>3:
                subsets=[subsets[i] for i in sorted(rng.choice(len(subsets),3,replace=False))]
            for part in subsets:
                for phase in range(1 if length==len(pt) else args.patterns):
                    if phase==0:
                        phases=np.ones(n,dtype=np.uint8)
                    elif phase==1:
                        phases=1+np.arange(n,dtype=np.int32)%(Q-1)
                    elif phase==2:
                        phases=1+np.arange(n,dtype=np.int32)//max(1,n//3)%(Q-1)
                    else:
                        phases=rng.integers(1,Q,n,dtype=np.uint8)
                    matrix=echelon(q,expand(Q,q,s,g,part,phases))[0]
                    dim,nn=matrix.shape
                    if dim<3 or (nn,dim) not in table or q**dim>args.messages:
                        continue
                    strings=["".join(map(str,v)) for v in matrix]
                    h=sha256("".join(strings).encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    d=int(native_profile(args.solver.resolve(),q,matrix,1).min())
                    if length==len(pt):
                        assert d==p["d"]*(Q//q) and dim==s*k
                    previous=floor(nn,dim)
                    attempts.append(dict(parent=sha,n=nn,k=dim,d=d,floor=previous,points=part,phase=phase))
                    if d>=previous-args.slack and tuple(strings) not in prior:
                        retained.append(dict(n=nn,k=dim,d=d,sha256=h,rows=strings,outer_field=Q,
                            outer_file=src,outer_index=index,outer_sha256=sha,points=part,phase=phase,
                            scalars=phases.tolist(),credit=p.get("credit",p.get("provenance")),url=p.get("url")))
    name=f"field_reduction_{Q}_{q}_{args.messages}_{args.slack}_{args.patterns}.json"
    path=archive(HERE/name,dict(field=q,outer_field=Q,parents=retained,trials=attempts))
    print(path.name,len(attempts),len(retained),[(v["n"],v["k"],v["d"]) for v in retained if v["d"]>floor(v["n"],v["k"])],flush=True)


if __name__=="__main__":
    main()
