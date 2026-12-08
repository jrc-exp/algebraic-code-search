"""Screen the intersections and complements of every projective word of the Gabor parents."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import subprocess

from verify import HERE,enumerate_words,times


def native(exe,rows,goals):
    n=len(rows[0])
    request=[f"{n} {len(rows)}",*rows,*[" ".join(map(str,g)) for g in goals]]
    raw=subprocess.check_output([exe],input="\n".join(request)+"\n",text=True,stderr=subprocess.DEVNULL)
    count,*body,end=raw.splitlines()
    assert end=="end" and int(count)==(8**len(rows)-1)//7
    out=[]
    for line in body:
        support,length,tried,passed,d,m=map(int,line.split())
        assert 0<=passed<=tried and (not passed or d>=goals[support][length])
        out.append(dict(support=support,n=length,tried=tried,passing=passed,d=d,center=m))
    return out


def project(rows,center,support):
    scalars=[(center>>(3*j))&7 for j in range(len(rows))]
    word=[0]*len(rows[0])
    for s,row in zip(scalars,rows,strict=True):
        word=[a^times(s,int(v)) for a,v in zip(word,row,strict=True)]
    points=[j for j,v in enumerate(word) if bool(v)==bool(support)]
    pivot=next(j for j,s in enumerate(scalars) if s)
    return ["".join(row[j] for j in points) for i,row in enumerate(rows) if support or i!=pivot]


def control(exe):
    rng=Random(9273)
    k,n=3,18
    rows=["".join(str(int(j==i) if j<k else rng.randrange(8)) for j in range(n)) for i in range(k)]
    goals=[[max(1,h//3) for h in range(n+1)] for _ in range(2)]
    out=native(exe,rows,goals)
    stats=defaultdict(list)
    for j in range(k):
        for m in range(8**j,2*8**j):
            for s in range(2):
                matrix=project(rows,m,s)
                length=len(matrix[0])
                if not length: continue
                try:
                    cert=enumerate_words([list(map(int,row)) for row in matrix])
                except ValueError as e:
                    if str(e)!="rank or enumerator failure": raise
                    continue
                if cert["distance"]>=goals[s][length]: stats[s,length].append((-cert["distance"],m))
    for v in out:
        entries=stats[v["support"],v["n"]]
        assert len(entries)==v["passing"]
        if entries: assert min(entries)==(-v["d"],v["center"])
    assert any(v["passing"] for v in out)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    root=HERE.parents[1]
    grassl={tuple(map(int,key.split(","))):pair for key,pair in json.loads((root/"codetables_gf8.json").read_text()).items()}
    local=[tuple(map(int,line.split()[1:])) for line in (root/"external_floors_expanded_2026-12-06.txt").read_text().splitlines()
           if line.startswith("GF8 ")]
    for file in root.glob("records*gf8*.json"):
        entries=json.loads(file.read_text())
        if isinstance(entries,list):
            local.extend((v["n"],v["k"],v["d"]) for v in entries if all(key in v for key in ("n","k","d")))
    parents=json.loads((HERE/"cells.json").read_text())+json.loads((HERE/"phase_cells.json").read_text())["cells"]
    local.extend((v["n"],v["k"],v["distance"]) for v in parents)
    thresholds={}
    for (n,k),(lo,hi) in grassl.items():
        if k not in (6,7): continue
        bound=max([lo]+[d-max(0,length-(dim-k)-n) for length,dim,d in local if dim>=k])
        if bound<hi: thresholds[n,k]=bound+1
    reports=[]
    cells={}
    for i,c in enumerate(parents):
        rows=c["rows"]
        n=c["n"]
        goals=[[thresholds.get((h,k),n+1) for h in range(n+1)] for k in (6,7)]
        out=native(exe,rows,goals)
        reports.append(dict(parent=i,n=n,d=c["distance"],outcomes=out))
        for v in out:
            if not v["passing"]: continue
            matrix=project(rows,v["center"],v["support"])
            key=v["n"],len(matrix)
            if key in cells and cells[key]["distance"]>=v["d"]: continue
            cert=enumerate_words([list(map(int,row)) for row in matrix])
            assert cert["distance"]==v["d"]
            cells[key]=dict(n=key[0],k=key[1],rows=matrix,**cert,previous=thresholds[key]-1,
                            recipe=dict(parent=i,center=v["center"],support=v["support"]))
    report=dict(sources=["cells.json","phase_cells.json"],projective_centers_per_parent=(8**7-1)//7,
                targets={f"{n},{k}":d for (n,k),d in thresholds.items() if n<=max(c["n"] for c in parents)},
                parents=reports,cells=[cells[key] for key in sorted(cells)])
    (HERE/"hyperplane_sections.json").write_text(json.dumps(report,indent=1)+"\n")
    print(len(parents),"parents",sum(v["tried"] for p in reports for v in p["outcomes"]),"projections",
          [(n,k,c["distance"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
