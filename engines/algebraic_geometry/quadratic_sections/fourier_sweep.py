"""Prioritize donors by the slack in incidence counting for a short Fourier extension."""
import argparse
from pathlib import Path
import subprocess
import sys

from audit import HERE
from field_quotient import search_bank


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver",type=Path,required=True)
    p.add_argument("--q",type=int,required=True,choices=(2,3,4,5,7,8,9))
    p.add_argument("--donors",type=int,default=30)
    p.add_argument("--messages",type=int,default=2500000)
    p.add_argument("--steps",type=int,default=24)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--random",type=int,default=1)
    p.add_argument("--tail",type=int,nargs=2,default=(2,8))
    p.add_argument("--restarts",type=int,default=1)
    a=p.parse_args()
    donors,floors=search_bank(a.q)
    by_cell={}
    for _,(_,__,c) in donors.items():
        n,k,d=(c[key] for key in ("n","k","d"))
        if a.q**k>a.messages or n>256:
            continue
        scores=[]
        for t in range(a.tail[0],a.tail[1]+1):
            lower,upper=floors(n+t,k)
            if lower<upper and lower<d+t:
                # Expected nonzero positions of t random checks on one fixed word,
                # less the number that a minimum word needs to reach the target.
                scores.append((a.q-1)*t-a.q*(lower+1-d))
        if scores:
            score=(max(scores),sum(scores)/len(scores),len(scores),-k)
            by_cell[n,k]=max(score,by_cell.get((n,k),score))
    selected=sorted(by_cell,key=by_cell.get,reverse=True)[:a.donors]
    print(a.q,[(key,by_cell[key][0]) for key in selected],flush=True)
    for n,k in selected:
        subprocess.run([sys.executable,HERE/"fourier_checks.py","--solver",a.solver.resolve(),"--q",str(a.q),
                        "--parent",str(n),str(k),"--steps",str(a.steps),"--depth",str(a.depth),
                        "--random",str(a.random),"--messages",str(a.messages),"--tail",*map(str,a.tail),
                        "--restarts",str(a.restarts)],check=True)


if __name__=="__main__":
    main()
