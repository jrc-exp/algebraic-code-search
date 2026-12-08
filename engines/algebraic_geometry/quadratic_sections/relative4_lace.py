"""Try a rank-two suffix on archived GF(4) matrices, refining failed proposals with witnesses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from relative4 import enumerate4,floor_table
from relative4_hermitian import factors,gram,parents
from relative4_lines import norm,omega
from relative4_pool import planes
from relative4_tower import MULT


def light(exe,g,limit,cap):
    k,n=g.shape
    lines=[f"{n} {k} {limit} {cap}"]
    for r in g:
        for pair in planes(r):
            lines.append(" ".join(f"{(v>>(64*j))&((1<<64)-1):x}" for v in pair for j in range(4)))
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    weights,hist={},{}
    for line in raw.splitlines():
        d,count,*sample=map(int,line.split())
        hist[d]=3*count
        weights.update((s,d) for s in sample)
    assert 0 not in hist and sum(hist.values())==4**k-1
    return weights,hist


def packed(col):
    return sum(int(s)<<(2*j) for j,s in enumerate(col))


def score(exe,k,cols,words,jobs):
    ordered=sorted(words,key=words.get)
    lines=[f"{k} {len(cols)} {len(words)} {len(jobs)}"," ".join(map(str,cols))]
    lines.extend(f"{s} {words[s]}" for s in ordered)
    lines.extend(f"{t} {d}" for t,d in jobs)
    raw=subprocess.check_output([exe],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    passed,*results=raw.splitlines()
    assert len(results)==len(jobs)
    return int(passed),[list(map(int,s.split())) for s in results]


def construct(g,cols,t,result):
    d,a,b,*cost=result
    x,y=cols[a],cols[b]
    z=omega(y)
    choices=(x,y,x^y,x^z,x^y^z)
    suffix=[]
    for c,v in zip(cost[:5],choices,strict=True):
        qty=min(t-len(suffix),t+c-d)
        assert qty>=0
        suffix.extend([v]*qty)
    assert len(suffix)==t
    add=np.array([[(v>>(2*j))&3 for v in suffix] for j in range(len(g))],dtype=np.uint8)
    return np.column_stack((g,add)),suffix


def control(light_exe,solver):
    g=np.array([[1,0,0,2,3],[0,1,0,1,3],[0,0,1,2,1]],dtype=np.uint8)
    w,h=light(light_exe,g,5,128)
    ref=enumerate4(g.tolist())
    assert h=={i:c for i,c in ref["spectrum"].items() if i}
    vals=list(range(1,64))
    cols=sorted({norm(v) for v in vals})
    jobs=[(t,1) for t in range(1,5)]
    # Include a job above the largest possible distance to avoid clipping other scores.
    _,results=score(solver,3,cols,w,[*jobs,(1,7)])
    for (t,_),r in zip(jobs,results[:-1],strict=True):
        matrix,_=construct(g,cols,t,r)
        assert enumerate4(matrix.tolist())["d"]==r[0]
    for m,d in w.items():
        u=np.array([(m>>(2*j))&3 for j in range(len(g))],dtype=np.uint8)
        assert np.count_nonzero(np.bitwise_xor.reduce(MULT[u[:,None],g],axis=0))==d


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--light",type=Path,required=True)
    cli.add_argument("--columns",type=int,default=768)
    cli.add_argument("--cap",type=int,default=256)
    cli.add_argument("--rounds",type=int,default=4)
    cli.add_argument("--tail",type=int,default=8)
    args=cli.parse_args()
    solver,verifier=args.solver.resolve(),args.light.resolve()
    control(verifier,solver)
    table,prior=floor_table()
    known=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    def floor(n,k):
        return max(prior(n,k),max((dd-max(0,l-(j-k)-n) for l,j,dd in known if j>=k),default=0))
    cells,logs={},[]
    for f,index,r,g in parents():
        k,n=g.shape
        d=r["d"]
        jobs=[(t,floor(n+t,k)+1) for t in range(1,args.tail+1) if (n+t,k) in table
                and floor(n+t,k)<min(d+t,table[n+t,k][1]) and n+t<=256]
        if not jobs or k>15:
            continue
        ws,hist=light(verifier,g,max(v for _,v in jobs),args.cap)
        digest=sha256(g.tobytes()).hexdigest()
        rec=dict(source=f,index=index,matrix_sha256=digest,n=n,k=k,d=d,exact=min(hist),jobs=jobs,rounds=[])
        logs.append(rec)
        if d!=min(hist):
            continue
        seed=int(digest[:16],16)
        rng=np.random.default_rng(seed)
        cols={norm(packed(c)) for c in g.T}
        cols.update(norm(packed(c)) for c in factors(gram(g)).T)
        cols.discard(0)
        while len(cols)<min(args.columns,(4**k-1)//3):
            cols.update(norm(int(v)) for v in rng.integers(1,4**k,size=64))
        cols=sorted(cols)
        rec["columns"]=len(cols)
        for _ in range(args.rounds):
            passed,results=score(solver,k,cols,ws,jobs)
            rr=dict(sample=len(ws),planes_passing_kernel=passed,proposals=[])
            rec["rounds"].append(rr)
            more=[]
            for (t,goal),trial in zip(jobs,results,strict=True):
                if not trial[0]:
                    continue
                matrix,suffix=construct(g,cols,t,trial)
                failed,spectrum=light(verifier,matrix,goal-1,64)
                distance=min(spectrum)
                rr["proposals"].append(dict(t=t,goal=goal,predicted=trial[0],actual=distance,suffix=suffix))
                if distance<goal:
                    more.append((t,goal))
                    for m in failed:
                        u=np.array([(m>>(2*j))&3 for j in range(k)],dtype=np.uint8)
                        ws[m]=int(np.count_nonzero(np.bitwise_xor.reduce(MULT[u[:,None],g],axis=0)))
                else:
                    key=n+t,k
                    if key not in cells or distance>cells[key]["d"]:
                        cells[key]=dict(n=n+t,k=k,d=distance,A_d=spectrum[distance],
                                rows=["".join(map(str,row)) for row in matrix],spectrum={0:1,**spectrum},
                                floor=goal-1,recipe=dict(file=f,index=index,parent_sha256=digest,
                                    suffix=suffix,method="rank-two GF(4) suffix"))
            jobs=more
            if not jobs:
                break
    name=f"relative4_lace_{args.columns}_{args.cap}_{args.rounds}_{args.tail}.json"
    (HERE/name).write_text(json.dumps(dict(prior_cells=known,trials=logs,cells=list(cells.values())),indent=1)+"\n")
    print(name,len(logs),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
