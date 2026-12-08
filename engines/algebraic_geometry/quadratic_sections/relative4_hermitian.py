"""Complete the Hermitian Gram matrix of a quaternary code to force even weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import HERE,ROOT
from relative4 import enumerate4,floor_table
from relative4_tower import MULT


CONJ=np.array([0,1,3,2],dtype=np.uint8)


def gram(rows):
    return np.bitwise_xor.reduce(MULT[rows[:,None,:],CONJ[rows]],axis=2)


def factors(initial):
    h=initial.copy()
    cols=[]
    while np.any(h):
        diagonal=np.flatnonzero(np.diag(h))
        if len(diagonal):
            v=h[:,diagonal[0]].copy()
        else:
            i,j=np.argwhere(h!=0)[0]
            a=next(s for s in (1,2,3) if (MULT[s,h[i,j]]^CONJ[MULT[s,h[i,j]]])==1)
            v=h[:,i]^MULT[a,h[:,j]]
        h^=MULT[v[:,None],CONJ[v]]
        cols.append(v)
        assert len(cols)<=len(h)
    return np.stack(cols,axis=1) if cols else np.empty((len(h),0),dtype=np.uint8)


def control():
    rng=np.random.default_rng(347)
    for k in range(1,6):
        for n in range(1,9):
            g=rng.integers(0,4,size=(k,n),dtype=np.uint8)
            h=gram(g)
            b=factors(h)
            assert np.array_equal(gram(b),h)
            complete=np.column_stack((np.eye(k,dtype=np.uint8),g,b,np.eye(k,dtype=np.uint8)))
            assert all(w%2==0 for w in enumerate4(complete.tolist())["spectrum"])


def parents():
    seen=set()
    for f in sorted(ROOT.glob("records*.json")):
        records=json.loads(f.read_text(encoding="utf-8-sig"))
        if not isinstance(records,list):
            continue
        for i,r in enumerate(records):
            if not isinstance(r,dict) or r.get("q",4 if "gf4" in f.stem.lower() else None)!=4:
                continue
            rows=r.get("rows",[])
            if not rows or not all(isinstance(s,str) and len(s)==r["n"] and set(s)<=set("0123") for s in rows):
                continue
            key=tuple(rows)
            if key in seen or len(rows)!=r["k"]:
                continue
            seen.add(key)
            yield f.name,i,r,np.array([list(map(int,s)) for s in rows],dtype=np.uint8)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--max-cuts",type=int,choices=(0,1),default=1)
    args=cli.parse_args()
    control()
    table,prior=floor_table()
    known=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    trials,cells=[],{}
    for name,i,r,g in parents():
        n,k,d=r["n"],r["k"],r["d"]
        h=gram(g)
        histogram={}
        hits=[]
        for cut in range(-1,n if args.max_cuts else 0):
            defect=h if cut<0 else h^MULT[g[:,cut,None],CONJ[g[:,cut]]]
            # A length-zero extension has no columns and even codeword weights.
            b=factors(defect)
            t=b.shape[1]
            length=n-int(cut>=0)+t
            histogram[cut>=0,t]=histogram.get((cut>=0,t),0)+1
            if (length,k) not in table:
                continue
            floor=max(prior(length,k),max((dd-max(0,l-(j-k)-length) for l,j,dd in known if j>=k),default=0))
            lower=2*((d-int(cut>=0)+1)//2)
            if lower<=floor:
                continue
            remaining=g if cut<0 else np.delete(g,cut,axis=1)
            final=np.column_stack((remaining,b))
            assert not gram(final).any()
            cert=enumerate4(final.tolist())
            assert cert["d"]>=lower
            hits.append(dict(cut=cut,rank=t,n=length,d=cert["d"]))
            if (length,k) not in cells or cert["d"]>cells[length,k]["d"]:
                cells[length,k]=dict(**cert,floor=floor,recipe=dict(file=name,index=i,cut=cut,
                        columns=b.T.tolist(),method="Hermitian Gram completion"))
        trials.append(dict(file=name,index=i,sha256=sha256(g.tobytes()).hexdigest(),n=n,k=k,d=d,
                  ranks={f"{int(c)}_{t}":v for (c,t),v in sorted(histogram.items())},hits=hits))
    path=HERE/f"relative4_hermitian_{args.max_cuts}.json"
    path.write_text(json.dumps(dict(prior_cells=known,trials=trials,cells=list(cells.values())),indent=1)+"\n")
    print(path.name,len(trials),[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
