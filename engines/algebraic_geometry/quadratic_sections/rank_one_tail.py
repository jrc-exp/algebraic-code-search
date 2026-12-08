"""Repair multiple appended checks at once with a rank-one matrix update."""
import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import points,search_bank
from global_checks import columns
from projective_lines import archive,field,matrix_product,spectrum


def run(exe,q,g,checks,d,budget,seed):
    add,mul,_,_=field(q)
    k,n=g.shape
    lines=[f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),"0 "*(3*257),
           *["".join(map(str,row)) for row in g],f"{len(checks)} {d} {budget} {seed}"," ".join(map(str,checks))]
    out=subprocess.check_output([exe,"--rank-one-tail"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    bad,eligible,tested,h,shift,*final=map(int,out.split())
    assert len(final)==len(checks)
    if h:
        change=mul[columns(q,k,[h]),columns(q,len(checks),[shift]).T]
        np.testing.assert_array_equal(columns(q,k,final),add[columns(q,k,checks),change])
    return bad,eligible,tested,h,shift,final


def control(exe):
    rng=np.random.default_rng(128125)
    for q in (2,3,4,5,7,8,9):
        add,mul,_,_=field(q)
        msgs,_=points(q,3)
        shifts=columns(q,2,np.arange(q*q)).T
        for extra in (1,2):
            g=np.column_stack((np.eye(3,dtype=np.uint8),rng.integers(0,q,(3,9),dtype=np.uint8)))
            checks=rng.integers(1,q**3,2).tolist()
            base=np.count_nonzero(matrix_product(q,msgs,g),axis=1)
            tail=matrix_product(q,msgs,columns(q,3,checks))
            weights=base+np.count_nonzero(tail,axis=1)
            d=int(weights.min())+extra
            bad,eligible,_,h,__,final=run(exe,q,g,checks,d,100000,489)
            assert bad==np.sum(weights<d)
            expected=False
            count=0
            for normal in msgs:
                val=matrix_product(q,msgs,normal[:,None])[:,0]
                if np.any((val==0)&(weights<d)):
                    continue
                count+=1
                changed=add[tail[:,None,:],mul[val[:,None,None],shifts[None,:,:]]]
                expected|=bool(np.any((base[:,None]+np.count_nonzero(changed,axis=2)>=d).all(axis=0)))
            assert count==eligible and expected==bool(h)
            if h:
                assert np.min(base+np.count_nonzero(matrix_product(q,msgs,columns(q,3,final)),axis=1))>=d


@cache
def read(name):
    return json.loads((HERE/name).read_text())


def trials(q):
    for src in sorted(HERE.glob("fourier_checks_*.json")):
        name=src.name
        if name.startswith((f"fourier_checks_{q}_",f"fourier_checks_resume_{q}_")):
            for i,t in enumerate(read(name)["trials"]):
                yield name,[i],t["parent"],t["drop"],t["checks"],t["target"],t["loss"]
        elif name.startswith(f"fourier_checks_bridge_{q}_"):
            for i,entry in enumerate(read(name)["trials"]):
                base=read(entry["source"])["trials"][entry["index"]]
                for j,t in enumerate(entry["extensions"]):
                    checks=t["checks"] if "_relax" in name else base["checks"]+t["checks"]
                    yield name,[i,j],entry["parent"],base["drop"],checks,t["target"],t["loss"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",required=True,type=int)
    p.add_argument("--solver",required=True,type=Path)
    p.add_argument("--trials",type=int,default=50)
    p.add_argument("--normals",type=int,default=36)
    p.add_argument("--tail-space",type=int,default=600000)
    p.add_argument("--messages",type=int,default=2500000)
    p.add_argument("--seed",type=int,default=83492)
    p.add_argument("--all-controls",action="store_true")
    a=p.parse_args()
    q,exe=a.q,a.solver.resolve()
    if a.all_controls:
        control(exe)
    donors,floors=search_bank(q)
    lookup={sha256("".join(rows).encode()).hexdigest():(rows,file,index,parent)
            for rows,(file,index,parent) in donors.items() if q**parent["k"]<=a.messages}
    pool={}
    for src,ix,sha,drop,checks,d,loss in trials(q):
        if sha not in lookup or not loss or q**len(checks)>min(2500000,a.tail_space):
            continue
        parent=lookup[sha][3]
        n,k=parent["n"]-len(drop)+len(checks),parent["k"]
        floor,upper=floors(n,k)
        if d<=floor or d>upper:
            continue
        key=sha,tuple(drop),tuple(sorted(checks)),d
        pool.setdefault(key,(loss,src,ix,sha,drop,checks,d,n,k))
    logs,best=[],{}
    for loss,src,ix,sha,drop,checks,d,n,k in sorted(pool.values(),key=lambda x:(x[0],len(x[5]),x[1],x[2])):
        if best.get((n,k),{}).get("d",0)>=d:
            continue
        rows,file,index,parent=lookup[sha]
        g=np.delete(np.array([list(map(int,row)) for row in rows],dtype=np.uint8),drop,axis=1)
        bad,eligible,tested,h,shift,final=run(exe,q,g,checks,d,a.normals,a.seed+len(logs))
        assert bad
        logs.append(dict(source=src,trial=ix,n=n,k=k,target=d,loss=loss,bad=bad,eligible=eligible,
                         tested=tested,normal=h,shift=shift))
        if h:
            suffix=columns(q,k,final)
            matrix=np.column_stack((g,suffix))
            hist=spectrum(q,matrix)
            md=min(w for w in hist if w)
            assert md>=d
            best[n,k]=dict(n=n,k=k,d=md,A_d=hist[md],spectrum=hist,guaranteed=md,floor=floors(n,k)[0],
                           rows=["".join(map(str,row)) for row in matrix],file=file,index=index,
                           recipe=dict(parent_sha256=sha,drop=drop,columns=suffix.T.tolist(),
                                       near_source=src,near_trial=ix,normal=h,shift=shift))
        if len(logs)>=a.trials:
            break
    tag="_".join(map(str,(q,a.trials,a.normals,a.tail_space,a.messages,a.seed)))
    path=archive(HERE/f"rank_one_tail_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),sum(t["tested"] for t in logs),[(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
