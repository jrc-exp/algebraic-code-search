"""Puncture the length-257 dual Zetterberg code on Frobenius orbits; optimize orbit signs."""
import argparse
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE, enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from extend import solve, space
from run import combine


def construct():
    exp=[1]
    for _ in range(65534):
        x=exp[-1]<<1
        exp.append(x ^ (0x1100b if x & 65536 else 0))
    assert len(set(exp))==65535 and exp[-1]==0x8805
    @cache
    def trace(log):
        value=0
        for j in range(16):
            value^=exp[(log<<j)%65535]
        assert value in (0,1)
        return value
    # Position j-1 represents t^j for j=1..256. The omitted t^0 is fixed by Frobenius.
    rows=[sum(trace((i+255*j)%65535)<<(j-1) for j in range(1,257)) for i in range(16)]
    groups=[]
    used=set()
    for j in range(1,257):
        if j not in used:
            orbit={(j<<s)%257 for s in range(16)}
            assert len(orbit)==16 and not used.intersection(orbit)
            used.update(orbit)
            groups.append(sum(1<<(s-1) for s in orbit))
    assert len(groups)==16 and len(used)==256
    profiles=set()
    full=Counter()
    word=0
    origin=0
    for i in range(1,65536):
        bit=(i & -i).bit_length()-1
        word^=rows[bit]
        origin^=trace(bit)
        profiles.add(bytes((word & block).bit_count() for block in groups))
        full[word.bit_count()+origin]+=1
    assert sum(full.values())==65535 and 0 not in full and all(w%2==0 for w in full)
    assert sum(w*a for w,a in full.items())==257*32768
    assert sum(w*(w-1)*a for w,a in full.items())==257*256*16384
    return rows,groups,sorted(profiles),dict(sorted(full.items()))


def distances(profiles):
    # Vectorized min of all pairwise sums for the low and high halves of a mask.
    weights=np.asarray([list(w) for w in profiles],dtype=np.uint16)
    masks=np.arange(256)[:,None]
    choices=((masks>>np.arange(8))&1).astype(np.uint16)
    low=weights[:,:8]@choices.T
    high=weights[:,8:]@choices.T
    best=np.full((256,256),257,dtype=np.uint16)
    scratch=np.empty_like(best)
    for a,b in zip(low,high,strict=True):
        np.add(b[:,None],a[None,:],out=scratch)
        np.minimum(best,scratch,out=best)
    return best.ravel()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",type=Path,required=True)
    cli.add_argument("--kernel-solver",type=Path,required=True)
    cli.add_argument("--top",type=int,default=8,help="domain limit per length; zero screens bases only")
    args=cli.parse_args()
    assert args.top>=0
    rows,groups,profiles,spectrum=construct()
    bases=distances(profiles)
    for mask in (0x9696,0x77ff,65535):
        domain=combine(groups,mask)
        packed=[w&domain for w in rows]
        assert int(bases[mask])==min(w.bit_count() for w in space(packed)[1:])
    grassl,local=new_floors()
    for c in json.loads((HERE/"partial_cells.json").read_text())["cells"]:
        local.append((c["n"],c["k"],c["d"]))
    summaries,goals,selected={},{},[]
    for b in range(8,17):
        n=16*b
        goals[b]={}
        for r in range(b+1):
            goal=1+max(grassl[n,16+r][0],consequences(local,n,16+r))
            if not r or 16*grassl[b,r][1]>=goal:
                goals[b][r]=goal
        cutoff=min(goals[b].values())
        order=sorted((m for m in range(65536) if m.bit_count()==b),key=lambda m:(-int(bases[m]),m))
        active=[m for m in order if int(bases[m])>=cutoff]
        selected.extend(active[:args.top])
        summaries[b]=dict(length=n,domains=len(order),peak=int(bases[order[0]]),peak_mask=order[0],
                          cutoff=cutoff,surviving=len(active),tested=min(len(active),args.top))
    cells={}
    digest=hashlib.sha256()
    checks=0
    with TemporaryDirectory() as tmp:
        src,dst=Path(tmp)/"weights.bin",Path(tmp)/"costs.bin"
        for start in range(0,len(selected),12):
            masks=selected[start:start+12]
            src.write_bytes(struct.pack("<II",len(profiles),len(masks))+b"".join(profiles)+
                            b"".join(struct.pack("<HH",m,int(bases[m])) for m in masks))
            subprocess.run([args.cost_solver.resolve(),src,dst,"16"],check=True,stderr=subprocess.DEVNULL)
            raw=dst.read_bytes()
            digest.update(raw)
            offset=0
            jobs,meta=[],[]
            for mask in masks:
                b=mask.bit_count()
                size,=struct.unpack_from("<I",raw,offset)
                offset+=4
                assert size==1<<b
                table=np.frombuffer(raw,dtype="<u2",offset=offset,count=size)
                offset+=2*size
                assert table[0]==bases[mask]
                keep=[block for j,block in enumerate(groups) if mask>>j&1]
                # Scalar full-row check of a nonconstant sign coset including the zero message.
                domain=combine(keep,(1<<b)-1)
                if mask==masks[0]:
                    z=0x55%size
                    assert table[z]==min((w^combine(keep,z)).bit_count() for w in space([v&domain for v in rows]))
                for r,goal in goals[b].items():
                    if goal>table[0]: continue
                    forbidden=set(map(int,np.nonzero(table<goal)[0]))
                    if size-len(forbidden)<1<<r: continue
                    jobs.append((b,r,forbidden))
                    meta.append((mask,keep,r,goal,table))
            assert offset==len(raw)
            checks+=len(jobs)
            for (mask,keep,r,goal,table),signs in zip(meta,solve(args.kernel_solver,jobs) if jobs else [],strict=True):
                if signs is None: continue
                d=int(min(table[t] for t in space(signs)))
                n,k=16*len(keep),16+r
                if (n,k) in cells and cells[n,k]["d"]>=d: continue
                domain=combine(keep,(1<<len(keep))-1)
                pos=[j for j in range(256) if domain>>j&1]
                matrix=[sum(((w>>j)&1)<<i for i,j in enumerate(pos))
                        for w in rows+[combine(keep,s) for s in signs]]
                data,_=enumerate_words(matrix,n)
                assert (data["d"],data["k"])==(d,k)
                cells[n,k]=dict(**data,mask=mask,sign_basis=signs,floor=goal-1)
    report=dict(top=args.top,full_spectrum=spectrum,profiles=len(profiles),lengths=summaries,
                bases_sha256=hashlib.sha256(bases.astype("<u2").tobytes()).hexdigest(),
                masks=selected,sign_tables_sha256=digest.hexdigest(),sign_problems=checks,
                cells=[cells[key] for key in sorted(cells)])
    path=HERE/f"zetterberg_{args.top}.json"
    path.write_text(json.dumps(report,indent=1)+"\n")
    print(path.name,len(selected),"domains",checks,"sign problems",
          [(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
