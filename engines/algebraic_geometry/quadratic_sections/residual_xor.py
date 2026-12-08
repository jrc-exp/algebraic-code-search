"""Find the strongest residual at each length across all eligible words of a binary matrix."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from partial_circle import compress
from run import combine,lanes


def native(exe,rows,n):
    data=f"{n} {len(rows)}\n"+"\n".join(map(lanes,rows))+"\n"
    raw=subprocess.check_output([exe],input=data,text=True,stderr=subprocess.DEVNULL)
    header,*body,end=raw.splitlines()
    assert end=="end"
    d,eligible,forward,inverse,direct=map(int,header.split())
    frontier={}
    for line in body:
        w,dist,ad,m,total,best=map(int,line.split())
        assert 0<w<2*d and dist>0 and total>=best>=1 and ad>0 and m>0
        frontier[w]=dict(d=dist,A_d=ad,message=m,centers=total,at_best=best)
    assert sum(v["centers"] for v in frontier.values())==eligible
    return dict(distance=d,eligible=eligible,forward=forward,inverse=inverse,direct=direct,frontier=frontier)


def residual(rows,n,m):
    word=combine(rows,m)
    kept=[i for i in range(n) if not word>>i&1]
    pivot=(m&-m).bit_length()-1
    return [compress(w,kept) for j,w in enumerate(rows) if j!=pivot],len(kept)


def control(exe):
    rng=Random(27409)
    for k,n in ((4,12),(8,36),(9,53)):
        rows=[(1<<j)|(rng.getrandbits(n-k)<<k) for j in range(k)]
        d=enumerate_words(rows,n)[0]["d"]
        hist={}
        for m in range(1,1<<k):
            w=combine(rows,m).bit_count()
            if w>=2*d: continue
            short,length=residual(rows,n,m)
            code,_=enumerate_words(short,length)
            hist.setdefault(w,[]).append((-code["d"],code["A_d"],m))
        ans=native(exe,rows,n)
        assert ans["distance"]==d and set(ans["frontier"])==set(hist)
        for w,values in hist.items():
            v=ans["frontier"][w]
            assert min(values)==(-v["d"],v["A_d"],v["message"])
            assert (len(values),sum(x[0]==-v["d"] for x in values))==(v["centers"],v["at_best"])
        if k==9: assert ans["inverse"]>0


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    seen=set()
    frontier=[]
    cells={}
    for source in args.sources:
        for index,c in enumerate(json.loads((HERE/source).read_text())["cells"]):
            rows=[int(s[::-1],2) for s in c["rows"]]
            n,k=c["n"],c["k"]
            key=n,tuple(rows)
            if key in seen: continue
            seen.add(key)
            result=native(exe,rows,n)
            assert result["distance"]==c["d"]
            if "spectrum" in c:
                assert result["eligible"]==sum(v for w,v in c["spectrum"].items() if 0<int(w)<2*c["d"])
            result.update(source=source,index=index)
            frontier.append(result)
            for w,choice in result["frontier"].items():
                nk=n-w,k-1
                floor=max(grassl[nk][0],consequences(local,*nk))
                if choice["d"]<=floor or (nk in cells and cells[nk]["d"]>=choice["d"]): continue
                matrix,length=residual(rows,n,choice["message"])
                data,_=enumerate_words(matrix,length)
                assert (data["k"],data["d"],data["A_d"])==(k-1,choice["d"],choice["A_d"])
                cells[nk]=dict(**data,floor=floor,recipe=dict(source=source,index=index,message=choice["message"]))
    tag=hashlib.sha256("\n".join(args.sources).encode()).hexdigest()[:12]
    path=HERE/f"residual_xor_{tag}.json"
    path.write_text(json.dumps(dict(sources=args.sources,parents=frontier,cells=[cells[k] for k in sorted(cells)]),indent=1)+"\n")
    print(path.name,len(frontier),"parents",sum(p["eligible"] for p in frontier),"centers",
          [(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
