"""Glue two code blocks along a common message quotient, screening via exact weight distributions."""
import argparse
from collections import Counter,defaultdict
from functools import cache,lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE,ROOT
from field_quotient import echelon
from projective_lines import archive,bank,field,field_table,matrix_product,spectrum


def request(exe,q,g,parameter,dense=False):
    k,n=g.shape
    add,mul,_,_=field(q)
    text="\n".join([f"{q} {n} {k} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
                    "0 "*(3*257),*["".join(map(str,t)) for t in g],str(parameter)])+"\n"
    output=subprocess.check_output([exe,"--glue-dense" if dense else "--glue"],input=text.encode(),stderr=subprocess.DEVNULL)
    if dense:
        a=np.frombuffer(output,dtype="<u2")
        assert len(a)==q**(k-int(parameter!=0)) and a[0]==0
        return a
    out=[]
    head,*lines=output.decode().splitlines()
    for row in lines:
        center,r,core,*h=map(int,row.split())
        assert sum(h)==(q**r-1)//(q-1) and len(h)==n+1
        out.append((center,r,core,h))
    assert len(out)==int(head)
    return out


def parts(q,g,center):
    if not center:
        return g,None
    m=(center//(q**np.arange(len(g)))%q).astype(np.uint8)
    piv=np.flatnonzero(m)[0]
    return np.delete(g,piv,axis=0),matrix_product(q,m[None,:],g)[0]


def join(q,a,b,ca,cb,transform):
    left,ka=parts(q,a,ca)
    right,kb=parts(q,b,cb)
    g=np.column_stack((left,matrix_product(q,transform,right)))
    if ka is not None:
        g=np.vstack((g,np.r_[ka,np.zeros(b.shape[1],dtype=np.uint8)]))
    if kb is not None:
        g=np.vstack((g,np.r_[np.zeros(a.shape[1],dtype=np.uint8),kb]))
    return g


def control(exe):
    rng=np.random.default_rng(4912)
    for q in (2,3,4,5,7,8,9):
        g=np.column_stack((np.eye(4,dtype=np.uint8),rng.integers(0,q,(4,12),dtype=np.uint8)))
        for center,r,core,h in request(exe,q,g,2):
            vals=request(exe,q,g,center,True)
            assert np.array_equal(np.bincount(vals[1:],minlength=len(h)),np.array(h)*(q-1))
            T=np.eye(r,dtype=np.uint8)[::-1]
            both=join(q,g,g,center,center,T)
            ids=np.arange(1,q**r)
            mapped=(ids[:,None]//q**np.arange(r)%q)@(q**np.arange(r)[::-1])
            assert min(core,int((vals[ids]+vals[mapped]).min()))==min(w for w in spectrum(q,both) if w)


def core_score(ha,hb,d):
    # Projective points are transitive under GL(r,q). This is the exact
    # numerator of the expected number of violating projective words.
    cumulative=np.r_[0,np.cumsum(hb)]
    total=int(cumulative[-1])
    acc=miss=0
    for i,number in enumerate(ha):
        if not number:
            continue
        acc+=number
        bad=int(cumulative[max(0,min(len(hb),d-i))])
        if acc+bad>total:
            return None
        miss+=number*bad
    return miss


def align(q,r,A,B,d,trials,rng):
    min_b=int(B[1:].min())
    ids=np.concatenate([np.flatnonzero(A[q**j:2*q**j]<d-min_b)+q**j for j in range(r)])
    rng.shuffle(ids)
    ids=ids[np.argsort(A[ids],kind="stable")]
    msgs=(ids[:,None]//(q**np.arange(r))%q).astype(np.uint8)
    place=q**np.arange(r)
    for attempt in range(trials):
        if not attempt:
            t=np.eye(r,dtype=np.uint8)
        else:
            while True:
                t=rng.integers(0,q,(r,r),dtype=np.uint8)
                if len(echelon(q,t)[0])==r:
                    break
        previous=0
        for stop in sorted({min(len(ids),64),min(len(ids),1024),len(ids)}):
            dst=matrix_product(q,msgs[previous:stop],t)@place
            if np.any(A[ids[previous:stop]]+B[dst]<d):
                break
            previous=stop
        else:
            return t,attempt+1
    return None,trials


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",required=True,type=int,choices=(2,3,4,5,7,8,9))
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--messages",type=int,default=5000000)
    cli.add_argument("--centers",type=int,default=4)
    cli.add_argument("--pairs",type=int,default=60)
    cli.add_argument("--trials",type=int,default=512)
    cli.add_argument("--expected",type=float,default=120)
    args=cli.parse_args()
    q,exe=args.q,args.solver.resolve()
    control(exe)
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    table=field_table(q)
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    records.extend(tuple(map(int,s.split()[1:])) for s in (ROOT/"external_floors_2026.txt").read_text().splitlines() if s.startswith(f"GF{q} "))
    if q==2:
        records.extend([(n+1,k,d+1) for n,k,d in records if d%2])
    @cache
    def floor(n,k):
        return max((d-max(0,m-(j-k)-n) for m,j,d in records if j>=k),default=0)
    matrices={}
    profiles=[]
    by_rank=defaultdict(list)
    for rows,(file,index,c) in donors.items():
        k,n=c["k"],c["n"]
        if k<3 or q**k>args.messages or n>=256:
            continue
        g=np.array([list(map(int,v)) for v in rows],dtype=np.uint8)
        sha=sha256("".join(rows).encode()).hexdigest()
        matrices[sha]=g
        for center,r,core,h in request(exe,q,g,args.centers):
            if not center and next(j for j,v in enumerate(h) if v)!=c["d"]:
                break
            by_rank[r].append(len(profiles))
            profiles.append(dict(file=file,index=index,parent_sha256=sha,n=n,r=r,center=center,core=core,histogram=h))
    counts=Counter()
    jobs=[]
    for r,indices in by_rank.items():
        points=(q**r-1)//(q-1)
        for i,j in combinations_with_replacement(indices,2):
            a,b=profiles[i],profiles[j]
            n=a["n"]+b["n"]
            k=r+int(bool(a["center"]))+int(bool(b["center"]))
            if (n,k) not in table or q**k>args.messages:
                continue
            d=floor(n,k)+1
            counts["pairs"]+=1
            if d>min(a["core"],b["core"],table[n,k][1]):
                counts["kernel_or_upper"]+=1
                continue
            score=core_score(a["histogram"],b["histogram"],d)
            if score is None:
                counts["pigeonhole"]+=1
                continue
            if score<points:
                counts["expectation_below_one"]+=1
            jobs.append((score/points,score,i,j,n,k,d))
    jobs.sort()
    seen=Counter()
    def diversify(job):
        key=job[-3:-1]
        v=seen[key]
        seen[key]+=1
        return (job[0]>=1,v,job)
    ordered=[job for _,_,job in sorted(map(diversify,jobs)) if job[0]<=args.expected][:args.pairs]
    @lru_cache(maxsize=8)
    def values(i):
        p=profiles[i]
        return request(exe,q,matrices[p["parent_sha256"]],p["center"],True)
    rng=np.random.default_rng(87263)
    best,logs={},[]
    for expected,num,i,j,n,k,d in ordered:
        if (n,k) in best:
            continue
        a,b=profiles[i],profiles[j]
        T,tested=align(q,a["r"],values(i),values(j),d,args.trials,rng)
        logs.append(dict(left=i,right=j,n=n,k=k,target=d,expected_numerator=num,trials=tested,found=T is not None))
        if T is None:
            continue
        final=join(q,matrices[a["parent_sha256"]],matrices[b["parent_sha256"]],a["center"],b["center"],T)
        h=spectrum(q,final)
        dd=min(w for w in h if w)
        assert dd>=d
        best[n,k]=dict(n=n,k=k,d=dd,A_d=h[dd],spectrum=h,rows=["".join(map(str,v)) for v in final],
            guaranteed=dd,floor=d-1,file=a["file"],index=a["index"],recipe=dict(parent_sha256=a["parent_sha256"],
            right_file=b["file"],right_index=b["index"],right_sha256=b["parent_sha256"],
            left_kernel=a["center"],right_kernel=b["center"],transform=T.tolist()))
    name=f"glue_search_{q}_{args.centers}_{args.messages}_{args.pairs}_{args.trials}_{args.expected:g}.json"
    out=archive(HERE/name,dict(field=q,counts=dict(counts),profiles=profiles,smallest_expected=jobs[0][0] if jobs else None,
                              trials=logs,candidates=list(best.values())))
    print(out.name,dict(counts),len(logs),[(v["n"],v["k"],v["d"]) for v in best.values()],flush=True)


if __name__=="__main__":
    main()
