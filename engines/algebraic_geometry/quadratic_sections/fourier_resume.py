"""Resume the closest Fourier near misses, increasing penalties on persistently short words."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import HERE
from field_quotient import search_bank
from fourier_checks import native,pair_control
from global_checks import columns
from projective_lines import archive,spectrum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--trials",type=int,default=40)
    p.add_argument("--steps",type=int,default=160)
    p.add_argument("--seed",type=int,default=11507)
    p.add_argument("--paired",action="store_true")
    a=p.parse_args()
    q=a.q
    if a.paired:
        pair_control(a.solver.resolve(),(q,))
    donors,floors=search_bank(q)
    lookup={sha256("".join(rows).encode()).hexdigest():(rows,file,index,parent)
            for rows,(file,index,parent) in donors.items()}
    cases={}
    sources=sorted(HERE.glob(f"fourier_checks_{q}_*.json"))+sorted(HERE.glob(f"fourier_checks_resume_{q}_*.json"))
    for src in sources:
        for trial in json.loads(src.read_text())["trials"]:
            sha=trial["parent"]
            if sha not in lookup or not trial["loss"] or not trial["steps"]:
                continue
            parent=lookup[sha][3]
            length=parent["n"]-len(trial["drop"])+trial["t"]
            floor,upper=floors(length,parent["k"])
            if not floor<trial["target"]<=upper:
                continue
            key=sha,tuple(trial["drop"]),trial["t"],trial["target"]
            if key not in cases or trial["loss"]<cases[key][0]["loss"]:
                cases[key]=trial,src.name
    best,logs={},[]
    ordered=sorted(cases.values(),key=lambda pair:(pair[0]["loss"],pair[0]["deficient_projective_words"]))
    for trial,src in ordered[:a.trials]:
        sha=trial["parent"]
        rows,file,index,parent=lookup[sha]
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        cut,t,goal=trial["drop"],trial["t"],trial["target"]
        base=np.delete(g,cut,axis=1)
        nn,k=base.shape[1]+t,len(base)
        if best.get((nn,k),{}).get("d",0)>=goal:
            continue
        md,count,done,loss,w=native(a.solver.resolve(),q,base,t,goal,a.steps,a.seed,trial["checks"],True,a.paired)
        assert loss<=trial["loss"] and md==trial["base_minimum"]
        logs.append(dict(parent=sha,drop=cut,t=t,target=goal,base_minimum=md,deficient_projective_words=count,
                         steps=done,previous_loss=trial["loss"],loss=loss,checks=w,source=src))
        if loss:
            continue
        add=columns(q,k,w)
        final=np.column_stack((base,add))
        hist=spectrum(q,final)
        d=min(v for v in hist if v)
        assert d>=goal
        best[nn,k]=dict(n=nn,k=k,d=d,A_d=hist[d],spectrum=hist,guaranteed=d,floor=floors(nn,k)[0],
                        rows=["".join(map(str,row)) for row in final],file=file,index=index,
                        recipe=dict(parent_sha256=sha,drop=cut,columns=add.T.tolist()))
    tag="_".join(map(str,(q,a.trials,a.steps,a.seed)))
    if a.paired:
        tag+="_paired"
    path=archive(HERE/f"fourier_checks_resume_{tag}.json",dict(field=q,trials=logs,candidates=list(best.values())))
    print(path.name,len(logs),sum(c["loss"]<c["previous_loss"] for c in logs),
          [(c["n"],c["k"],c["d"]) for c in best.values()],flush=True)


if __name__=="__main__":
    main()
