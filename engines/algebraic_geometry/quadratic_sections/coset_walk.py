"""Check and replay a tabu search for distant cosets of the strong binary subcode."""
import argparse
import json
from pathlib import Path
import random
import subprocess

from audit import HERE, enumerate_words
from compare import consequences
from coset_switch import seeds
from domain_bank import baseline
from extend import space
from hyperplane_switch import restrict
from run import lanes


def native(exe, n, rows, center, jobs):
    inp = [f"{n} {len(rows)} {len(jobs)}", *map(lanes,rows), lanes(center)]
    inp.extend(f"{steps} {goal} {seed}" for steps,goal,seed in jobs)
    raw = subprocess.check_output([exe],input="\n".join(inp)+"\n",text=True,stderr=subprocess.DEVNULL)
    result = []
    for line in raw.splitlines():
        d,count,step,*hexwords = line.split()
        assert len(hexwords) == 4
        word = sum(int(v,16) << (64*j) for j,v in enumerate(hexwords))
        result.append((int(d),int(count),int(step),word))
    assert len(result) == len(jobs)
    return result


def control(exe):
    rng = random.Random(921351)
    n = 34
    for _ in range(4):
        rows = [rng.getrandbits(n) for _ in range(6)]
        center = rng.getrandbits(n)
        sub = space(rows)
        def score(x):
            w = [(v^x).bit_count() for v in sub]
            d = min(w)
            return d,-w.count(d)
        best = max([score(center)] + [score(center^(1<<j)) for j in range(n)])
        results = native(exe,n,rows,center,[(0,n,4),(1,n,4),(240,n,5)])
        assert [(r[0],-r[1]) for r in results[:2]] == [score(center),best]
        for d,count,_,x in results:
            assert score(x) == (d,-count)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--steps",type=int,default=3000)
    cli.add_argument("--trials",type=int,default=4)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--seeds",nargs="+",default=["9","39","111","220"])
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    _,earlier=baseline()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]
    def floor(n,k):
        return max(earlier(n,k),consequences(new,n,k))
    for tag,source,n,rows,normal in seeds():
        if tag not in args.seeds:
            continue
        k=len(rows)
        reduced=restrict(rows,normal,-1)
        sub=space(reduced)
        core=min(v.bit_count() for v in sub[1:])
        original=rows[(normal&-normal).bit_length()-1]
        target=min(floor(n,k)+1,floor(n+1,k)+1-floor(n+1,k)%2)
        jobs=[(args.steps,target,1016191+int(tag)*1009+j) for j in range(args.start,args.start+args.trials)]
        records,cells=[],{}
        for (d,count,step,center),(_,_,seed) in zip(native(exe,n,reduced,original,jobs),jobs,strict=True):
            dist=[(v^center).bit_count() for v in sub]
            assert min(dist)==d and dist.count(d)==count
            records.append(dict(seed=seed,d=d,A_d=count,step=step,center=hex(center),
                                switch_weight=(original^center).bit_count()))
            if d<target:
                continue
            for tail in range(max(0,core-d)+1):
                nn=n+tail
                augmented=[*reduced,center | (((1<<tail)-1)<<n)]
                for parity in (False,True):
                    length=nn+int(parity)
                    matrix=[v|((v.bit_count()%2)<<nn) for v in augmented] if parity else augmented
                    cert,_=enumerate_words(matrix,length)
                    if cert["d"]>floor(length,k) and (length not in cells or cert["d"]>cells[length]["d"]):
                        cells[length]=dict(**cert,recipe=dict(seed=seed,center=hex(center),source=source,normal=normal,
                                                             tail=tail,parity=parity),floor=floor(length,k))
        name=f"coset_walk_{tag}_{args.start}_{args.trials}_{args.steps}.json"
        (HERE/name).write_text(json.dumps(dict(source=source,seed_tag=tag,normal=normal,core=core,goal=target,
            steps=args.steps,trials=records,cells=[cells[j] for j in sorted(cells)]),indent=1)+"\n")
        print(name,[(r["d"],r["A_d"],r["switch_weight"]) for r in records],list(cells),flush=True)


if __name__=="__main__":
    main()
