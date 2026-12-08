"""Exhaust small exchanges around two transitive distance-five check matrices."""
import argparse
import json
from math import comb
from pathlib import Path
import subprocess

from audit import HERE
from four_general import PAPER,cubic_seed,verify
from projective_lines import archive,field


def run(exe,q,r,ids,depth,budget,anchored):
    add,mul,_,_=field(q)
    lines=[f"{q} {r} {budget} {depth} 0 {len(ids)}"," ".join(map(str,add.flat)),
           " ".join(map(str,mul.flat))," ".join(map(str,ids)),str(int(anchored))]
    raw=subprocess.check_output([exe,"--exchange"],input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    masks,pools,nodes,largest,limited,n,*winner=map(int,raw.split())
    assert len(winner)==n
    if winner:
        verify(q,r,winner)
        assert n==len(ids)+1
    total=comb(len(ids)-int(anchored),depth-int(anchored))
    if not limited and not winner:
        assert masks==total
    return dict(deletions=depth,anchored=anchored,masks_available=total,masks_visited=min(budget,masks),
                pools_with_enough_points=pools,largest_pool=largest,extension_nodes=nodes,limited=bool(limited),
                points=winner)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),required=True)
    p.add_argument("--input",type=Path,help="Start at the largest independently checked set in an earlier search")
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--budget",type=int,default=2500000)
    p.add_argument("--solver",type=Path,required=True)
    a=p.parse_args()
    q=a.q
    if a.input:
        raw=json.loads(a.input.read_text())
        assert raw["field"]==q
        r=raw["rank"]
        if "trials" in raw:
            ids=max((v["points"] for v in raw["trials"]),key=len)
        elif "trial" in raw:
            ids=raw["trial"]["points"]
        else:
            ids=raw["points"]
        if not ids:
            p.error("The earlier exchange has no witness")
        metadata=dict(input_file=a.input.name)
    else:
        if q not in (3,4):
            p.error("Specify --input for a computed seed")
        r=7 if q==3 else 6
        ids,modulus=cubic_seed(q)
        metadata=dict(cubic_modulus=modulus,source=PAPER)
    verify(q,r,ids)
    exe=a.solver.resolve()
    # A binary basis has three columns in rank three. Its all-ones vector
    # belongs to their plane, so a four-column independent set is impossible.
    assert not run(exe,2,3,[1,2,4],1,100,False)["points"]
    # In rank four the all-ones vector extends the coordinate frame.
    assert run(exe,2,4,[1,2,4,8],0,100,False)["points"]
    result=run(exe,q,r,ids,a.depth,a.budget,a.depth>0 and not a.input)
    tag=f"_{a.input.stem}" if a.input else ""
    path=archive(HERE/f"four_exchange_{q}_{a.depth}_{a.budget}{tag}.json",
                 dict(field=q,rank=r,input_points=ids,trial=result,**metadata))
    print(path.name,{k:v for k,v in result.items() if k!="points"},len(result["points"]),flush=True)


if __name__=="__main__":
    main()
