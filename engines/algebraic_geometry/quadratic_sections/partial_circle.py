"""Search every subset of a pool of 17 coordinates extending an inversion code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from inversion_cells import parent_variants
from run import EXP,trace


def native(exe,base,n,p,pools):
    text=[f"{len(base)} {n} {p} {len(pools)}"]
    text.extend(" ".join(f"{(w>>(64*j))&((1<<64)-1):x}" for j in range(4)) for w in base)
    text.extend(" ".join(map(str,rows)) for rows in pools)
    result=subprocess.check_output([str(exe)],input="\n".join(text)+"\n",text=True,
                                   stderr=subprocess.DEVNULL)
    output=[]
    for line in result.splitlines():
        nums=list(map(int,line.split()))
        assert len(nums)==3*(p+1)
        output.append([tuple(nums[i:i+3]) for i in range(0,len(nums),3)])
    assert len(output)==len(pools)
    return output,result


def compress(w,positions):
    return sum(((w>>bit)&1)<<i for i,bit in enumerate(positions))


def control(exe):
    base=[0b01011,0b11001,0b10101]
    pool=[0b11001,0b01011,0b10110]
    output,_=native(exe,base,5,5,[pool])
    best=[None]*6
    for s in range(32):
        ix=[j for j in range(5) if s>>j&1]
        data,_=enumerate_words([w | (compress(t,ix)<<5) for w,t in zip(base,pool)],5+len(ix))
        score=(-data["d"],data["A_d"],s)
        if best[len(ix)] is None or score<best[len(ix)]:
            best[len(ix)]=score
    assert output[0]==[(-d,a,s) for d,a,s in best]


def base_variants(parent):
    variants=list(parent_variants(parent))
    selected=[variants[0], max(variants,key=lambda v:(v[2],-v[0]))]
    seen=set()
    for entry in selected:
        n,k,d,rows,recipe=entry
        key=n,k,tuple(rows)
        if key not in seen:
            seen.add(key)
            yield entry


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--phases",nargs="+",type=int,default=[0])
    cli.add_argument("--mode",choices=["add","puncture","exchange"],default="add")
    args=cli.parse_args()
    assert all(0<=v<255 for v in args.phases)
    exe=args.solver.resolve()
    control(exe)
    grassl,local=new_floors()
    parents=json.loads((HERE/"outer_127.json").read_text())["cells"]
    best={}
    digest=hashlib.sha256()
    pool_count=0
    all_groups=[[EXP[j+15*i] for i in range(17)] for j in range(15)]
    tr=[trace(x,8) for x in EXP]
    for parent in parents:
        support=[i for i in range(15) if parent["mask"]>>i&1]
        extra=[i for i in range(15) if i not in support]
        points=sorted(x for j in support for x in all_groups[j])
        for n,k,_,rows,variant in base_variants(parent):
            for removed in ([-1] if args.mode=="add" else support):
                indices=[i for i in range(n) if i>=len(points) or removed<0 or points[i] not in all_groups[removed]]
                base=[compress(w,indices) for w in rows]
                length=len(indices)
                added=([removed] if args.mode=="puncture" else extra)
                for circle in added:
                    for start in range(0,len(args.phases),8):
                        pools,labels=[],[]
                        for phase in args.phases[start:start+8]:
                            trace_rows=[sum(tr[((j%8)+(circle+15*i)*(1 if j<8 else 127)
                                             +(0 if j<8 else phase))%255]<<i for i in range(17)) for j in range(16)]
                            for sign in range(1<<(k-16)):
                                pools.append(trace_rows+[0x1ffff*((sign>>i)&1) for i in range(k-16)])
                                labels.append((phase,sign))
                        output,raw=native(exe,base,length,17,pools)
                        digest.update(raw.encode())
                        pool_count+=len(pools)
                        for pool,label,results in zip(pools,labels,output,strict=True):
                            for t,(d,ad,s) in enumerate(results):
                                assert s.bit_count()==t and ad>0
                                key=length+t,k
                                if key in best and (-d,ad)>=best[key][0]:
                                    continue
                                selected=[j for j in range(17) if s>>j&1]
                                matrix=[w | (compress(tail,selected)<<length) for w,tail in zip(base,pool)]
                                recipe=dict(parent_mask=parent["mask"],base=variant,removed=removed,added=circle,
                                            phase=label[0],sign=label[1],subset=s)
                                best[key]=((-d,ad),recipe,matrix)
    cells,frontier=[],[]
    for (n,k),((neg_d,ad),recipe,rows) in sorted(best.items()):
        floor=max(grassl[n,k][0],consequences(local,n,k))
        frontier.append(dict(n=n,k=k,d=-neg_d,A_d=ad,floor=floor,recipe=recipe))
        if -neg_d<=floor:
            continue
        data,_=enumerate_words(rows,n)
        assert (data["k"],data["d"],data["A_d"])==(k,-neg_d,ad)
        cells.append(dict(**data,recipe=recipe,floor=floor))
    report=dict(mode=args.mode,phases=args.phases,pools=pool_count,witness_sha256=digest.hexdigest(),
                frontier=frontier,cells=cells)
    phases="_".join(map(str,args.phases)) if len(args.phases)<16 else hashlib.sha256(bytes(args.phases)).hexdigest()[:12]
    (HERE/f"partial_circle_{args.mode}_{phases}.json").write_text(json.dumps(report,indent=1)+"\n")
    print(args.mode,pool_count,"pools",[(c["n"],c["k"],c["d"]) for c in cells],flush=True)


if __name__=="__main__":
    main()
