"""Test block-constant GF(4) rows and short tails on each viable relative-trace core."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE
from relative4 import enumerate4,floor_table,generator,profiles
from run import EXP


def native(exe,cases,budget,scale,all_signs=False):
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"profiles.bin"
        with path.open("wb") as stream:
            stream.write(struct.pack("<I",len(cases)))
            for array,cap in cases:
                w,b,q=array.shape
                assert q==4 and 0<=cap<255
                stream.write(struct.pack("<5I",b,w,cap,budget,scale))
                stream.write(array.astype(np.uint8,copy=False).tobytes())
        raw=subprocess.check_output([exe,str(path)]+(["--list"] if all_signs else []),text=True,stderr=subprocess.DEVNULL)
    answers=[list(map(int,line.split())) for line in raw.splitlines()]
    assert len(answers)==len(cases)
    return answers


def control(exe):
    rng=np.random.default_rng(914)
    counts=np.stack([rng.multinomial(5,[.25]*4,size=10) for _ in range(5)],axis=1)
    optimum=min(int(sum(counts[:,j,s] for j,s in enumerate(v)).max()) for v in product(range(4),repeat=5))
    tests=[(counts,cap) for cap in range(optimum-2,optimum+3)]
    for (_,cap),(status,_,*v) in zip(tests,native(exe,tests,100000,False),strict=True):
        assert status==int(cap>=optimum)
        if status:
            assert int(sum(counts[:,j,s] for j,s in enumerate(v)).max())<=cap


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--budget",type=int,default=1000000)
    cli.add_argument("source")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe)
    table,floor=floor_table()
    source=json.loads((HERE/args.source).read_text())
    h=source["subgroup"]
    index=255//h
    trials,cells=[],{}
    for item in source["exponents"]:
        if not item["viable"]:
            continue
        e=item["power"]
        costs=profiles(e,h)
        cases=[]
        for v in item["viable"]:
            slots=[j for j in range(index) if v["mask"]>>j&1]
            data=costs[:,slots,:]
            # Include the zero core word when testing distance to an added generator.
            zero=np.zeros((1,len(slots),4),dtype=np.uint8)
            zero[:,:,0]=h
            cases.append((np.concatenate((zero,data)),v["n"]-v["target"]))
        for v,(status,nodes,*sign) in zip(item["viable"],native(exe,cases,args.budget,True),strict=True):
            trials.append(dict(**v,power=e,status=status,nodes=nodes))
            if status!=1:
                continue
            slots=[j for j in range(index) if v["mask"]>>j&1]
            points=sorted((EXP[j+index*i],a) for j,a in zip(slots,sign,strict=True) for i in range(h))
            rows=generator(e,h,v["mask"])+[[a for _,a in points]]
            cert=enumerate4(rows)
            assert cert["d"]>=v["target"]
            for t in range(source["tail"]+1):
                n=v["n"]+t
                if (n,9) not in table or min(v["core"],cert["d"]+t)<=floor(n,9):
                    continue
                final=enumerate4([r+[0]*t for r in rows[:-1]]+[rows[-1]+[1]*t])
                if n not in cells or final["d"]>cells[n]["d"]:
                    cells[n]=dict(**final,floor=floor(n,9),recipe=dict(power=e,mask=v["mask"],sign=sign,tail=t))
            trials[-1]["sign"]=sign
    name=f"relative4_signs_{Path(args.source).stem}_{args.budget}.json"
    (HERE/name).write_text(json.dumps(dict(source=args.source,budget=args.budget,trials=trials,
                             cells=[cells[n] for n in sorted(cells)]),indent=1)+"\n")
    print(name,Counter(t["status"] for t in trials),[(n,c["d"]) for n,c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
