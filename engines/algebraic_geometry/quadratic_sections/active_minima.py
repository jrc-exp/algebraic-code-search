"""Seek an arbitrary new binary check on every rotation class of a partial-circle subset."""
import argparse
from functools import cache
import hashlib
import json
from pathlib import Path
import subprocess

from audit import HERE,enumerate_words,single_column
from compare import consequences
from cyclic_constituents import new_floors
from exchange_radius import replace
from partial_circle import base_variants,compress
from partial_signs import term
from run import lanes


def native(exe,rows,n,p,pools,floors,parity,rotate,include_base=False):
    data=[f"{len(rows)} {n} {p} {len(pools)} {int(rotate)}",*map(lanes,rows),
          " ".join(map(str,floors))," ".join(map(str,parity))]
    data.extend(" ".join(map(str,t)) for t in pools)
    cmd=[exe,"--include-base"] if include_base else [exe]
    raw=subprocess.check_output(cmd,input="\n".join(data)+"\n",text=True,stderr=subprocess.DEVNULL)
    out=[]
    for line in raw.splitlines():
        vals=list(map(int,line.split()))
        stride=7 if include_base else 5
        assert len(vals)==stride*(p+1)
        out.append([tuple(vals[i:i+stride]) for i in range(0,len(vals),stride)])
    assert len(out)==len(pools)
    return out,raw


def control(exe):
    rows=[0b10011,0b11001,0b01110]
    tail=[0b110011,0b100101,0b011011]
    p=6
    results,_=native(exe,rows,5,p,[tail],[-1]*7,[-1]*7,False)
    expected=[[0,0,-1,0] for _ in range(7)]
    for s in range(1<<p):
        t=s.bit_count()
        ix=[i for i in range(p) if s>>i&1]
        matrix=[w|(compress(v,ix)<<5) for w,v in zip(rows,tail)]
        info,minimum=enumerate_words(matrix,5+t)
        a=expected[t]
        a[0]+=1
        if single_column(minimum,len(rows)) is None: continue
        a[1]+=1
        if info["d"]>a[2]: a[2:]=[info["d"],s]
    assert [list(item[:4]) for item in results[0]]==expected
    for t,(_,count,d,s,c) in enumerate(results[0]):
        if count:
            ix=[i for i in range(p) if s>>i&1]
            matrix=[w|(compress(v,ix)<<5) for w,v in zip(rows,tail)]
            assert enumerate_words(replace(matrix,[5+t],[c]),6+t)[0]["d"]==d+1


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--phase-start",type=int,default=0)
    cli.add_argument("--phase-stop",type=int,default=1,help="exclusive")
    cli.add_argument("--mask",type=int)
    cli.add_argument("--circle",type=int)
    args=cli.parse_args()
    assert 0<=args.phase_start<args.phase_stop<=255
    exe=args.solver.resolve()
    control(exe)
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    # The frozen phase-zero comparison allows the known phase-11 extension to act as a recovery control.
    @cache
    def floor(n,k):
        return max(grassl[n,k][0],consequences(local,n,k))
    parents=json.loads((HERE/"outer_127.json").read_text())["cells"]
    cells={}
    counts=[0,0,0]
    digest=hashlib.sha256()
    for parent in parents:
        mask=parent["mask"]
        if args.mask is not None and args.mask!=mask: continue
        for n,k,_,rows,variant in base_variants(parent):
            floors=[floor(n+t+1,k) for t in range(18)]
            parity=[floor(n+t+2,k) for t in range(18)]
            for circle in range(15):
                if mask>>circle&1 or (args.circle is not None and circle!=args.circle): continue
                for start in range(args.phase_start,args.phase_stop,4):
                    pools,labels=[],[]
                    for phase in range(start,min(start+4,args.phase_stop)):
                        trace=[term(1<<(j%8),1 if j<8 else 127,circle,0 if j<8 else phase) for j in range(16)]
                        for sign in range(1<<(k-16)):
                            pools.append(trace+[131071*((sign>>j)&1) for j in range(k-16)])
                            labels.append((phase,sign))
                    results,raw=native(exe,rows,n,17,pools,floors,parity,True)
                    digest.update(raw.encode())
                    counts[0]+=len(pools)
                    for pool,label,entries in zip(pools,labels,results,strict=True):
                        for t,(tried,feasible,d,s,c) in enumerate(entries):
                            counts[1]+=tried;counts[2]+=feasible
                            if not feasible: continue
                            ix=[j for j in range(17) if s>>j&1]
                            base=[w|(compress(v,ix)<<n) for w,v in zip(rows,pool)]
                            matrix=replace(base,[n+t],[c])
                            recipe=dict(parent=mask,variant=variant,circle=circle,phase=label[0],sign=label[1],subset=s,check=c)
                            for ext in (0,1) if d%2==0 else (0,):
                                length=n+t+1+ext
                                distance=d+1+ext
                                key=length,k
                                if distance<=floor(length,k) or (key in cells and cells[key]["d"]>=distance): continue
                                code=[w|((w.bit_count()%2)<<(length-1)) for w in matrix] if ext else matrix
                                data,_=enumerate_words(code,length)
                                assert data["d"]==distance and data["k"]==k
                                cells[key]=dict(**data,recipe=dict(**recipe,parity=bool(ext)),floor=floor(length,k))
    report=dict(phase_range=[args.phase_start,args.phase_stop],parent_filter=args.mask,circle_filter=args.circle,
                pools=counts[0],tested_shapes=counts[1],feasible_shapes=counts[2],decision_sha256=digest.hexdigest(),
                cells=[cells[key] for key in sorted(cells)])
    assert counts[0]
    path=HERE/f"active_minima_{args.mask}_{args.circle}_{args.phase_start}_{args.phase_stop}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,counts,[(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
