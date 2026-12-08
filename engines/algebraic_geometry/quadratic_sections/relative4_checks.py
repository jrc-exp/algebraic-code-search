"""Exact or budgeted searches for up to two GF(4) columns after orbit-reduced puncturings."""
import argparse
from functools import cache
import json
from pathlib import Path

import numpy as np

from audit import HERE
from relative4 import enumerate4,floor_table
from relative4_tower import MULT
from two_checks import punctures


def words(rows):
    out=np.zeros((1,len(rows[0])),dtype=np.uint8)
    for row in rows:
        out=(out[None,:,:]^MULT[:,row][:,None,:]).reshape(-1,len(row))
    return out


@cache
def dual(k):
    directions=np.arange(1<<(2*k),dtype=np.uint32)
    # Multiplication by omega on packed two-bit field elements.
    lo=(directions&0x55555555)
    hi=(directions>>1)&0x55555555
    omega=hi|((lo^hi)<<1)
    reps=directions[(directions>0)&(directions<omega)&(directions<(omega^directions))]
    frequency=hi|((lo^hi)<<1)
    return directions,omega,reps,frequency


def zeros(messages,k):
    """Number of affected words perpendicular to each column (scalar-closed word set)."""
    size=1<<(2*k)
    fourier=np.zeros(size,dtype=np.int32)
    fourier[messages]=1
    h=1
    while h<size:
        pair=fourier.reshape(-1,2,h)
        x=pair[:,0,:].copy()
        pair[:,0,:]+=pair[:,1,:]
        pair[:,1,:]=x-pair[:,1,:]
        h*=2
    numerator=len(messages)+3*fourier[dual(k)[3]]
    assert np.all(numerator%4==0)
    return numerator//4


def orthogonal(messages,column):
    c=int(column)
    lo=messages&0x55555555
    hi=(messages>>1)&0x55555555
    a=c&0x55555555
    b=(c>>1)&0x55555555
    real=np.bitwise_count((lo&a)^(hi&b))&1
    imag=np.bitwise_count((lo&b)^(hi&(a^b)))&1
    return (real|imag)==0


def search(weights,k,target,num,budget):
    _,omega,reps,_=dual(k)
    needs=target-weights.astype(np.int16)
    needs[0]=0
    count=0
    if int(needs.max())>num:
        return "excluded",[],count
    hard=np.flatnonzero(needs==2).astype(np.uint32)
    soft=np.flatnonzero(needs==1).astype(np.uint32)
    good=np.ones(1<<(2*k),dtype=bool) if not len(hard) else zeros(hard,k)==0
    hits=zeros(soft,k)
    single=reps[good[reps]&(hits[reps]==0)]
    if len(single):
        return "witness",[int(single[0])]*num,count
    if num==1:
        return "excluded",[],count
    possible=reps[good[reps]]
    if len(possible)<2:
        return "excluded",[],count
    if len(possible)<50:
        for j,u in enumerate(possible):
            residual=soft[orthogonal(soft,u)]
            for v in possible[j+1:]:
                count+=1
                if not np.any(orthogonal(residual,v)):
                    return "witness",[int(u),int(v)],count
        return "excluded",[],count
    # A rank-two dual space has five projective lines. If its kernel
    # misses the soft set, each soft word vanishes on exactly one line.
    anchors=reps[5*hits[reps]<=len(soft)]
    for u in anchors[np.argsort(hits[anchors],kind="stable")]:
        if count>=budget:
            return "limited",[],count
        count+=1
        residual=soft[orthogonal(soft,u)]
        partners=reps[zeros(residual,k)[reps]==0]
        if not len(partners):
            continue
        a=int(u)
        for v in partners:
            b=int(v)
            if a==b:
                continue
            lines=[a,b,a^b,a^int(omega[b]),a^b^int(omega[b])]
            valid=[x for x in lines if good[x]]
            if len(valid)>=2:
                return "witness",valid[:2],count
    return "excluded",[],count


def control():
    rows=np.array([[1,0,0,1,2],[0,1,0,2,3],[0,0,1,1,1]],dtype=np.uint8)
    ws=words(rows)
    weights=np.count_nonzero(ws,axis=1)
    reps=dual(3)[2]
    for goal in range(2,7):
        for ncols in (1,2):
            status,cols,_=search(weights,3,goal,ncols,1000)
            inc=[~orthogonal(np.arange(64,dtype=np.uint32),c) for c in reps]
            possible=any(np.all((weights+x.astype(int)+y)[1:]>=goal)
                         for x in inc for y in (inc if ncols==2 else [0]))
            assert (status=="witness")==possible and status!="limited"
            if cols:
                matrix=[[*r,*[(c>>(2*i))&3 for c in cols]] for i,r in enumerate(rows)]
                assert enumerate4(matrix)["d"]>=goal


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",default="relative4_signs_relative4_17_51_12_all_1000000.json")
    cli.add_argument("--radius",type=int,default=2,choices=(0,1,2,3))
    cli.add_argument("--budget",type=int,default=250)
    args=cli.parse_args()
    control()
    _,earlier=floor_table()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"relative4_cells.json").read_text())["cells"]]
    def floor(n,k):
        return max(earlier(n,k),max((d-max(0,l-(s-k)-n) for l,s,d in new if s>=k),default=0))
    cases,cells=[],{}
    for seed in json.loads((HERE/args.source).read_text())["cells"]:
        n,k=seed["n"],seed["k"]
        rows=np.array([list(map(int,s)) for s in seed["rows"]],dtype=np.uint8)
        ws=words(rows)
        weights=np.count_nonzero(ws,axis=1)
        assert int(weights[1:].min())==seed["d"]
        for r in range(args.radius+1):
            drops=punctures(n,17,seed["recipe"]["mask"],r) if r else [()]
            for t in (1,2):
                length=n-r+t
                goal=floor(length,k)+1
                record=dict(parent=[n,k],punctures=r,columns=t,target=goal,representatives=len(drops),
                            excluded=0,limited=[],directions=0)
                cases.append(record)
                for cut in drops:
                    w=weights.copy()
                    for j in cut:
                        w-=ws[:,j]!=0
                    status,cols,count=search(w,k,goal,t,args.budget)
                    record["directions"]+=count
                    if status=="excluded":
                        record["excluded"]+=1
                    elif status=="limited":
                        record["limited"].append(cut)
                    else:
                        kept=np.delete(rows,cut,axis=1)
                        matrix=[[*v,*[(c>>(2*i))&3 for c in cols]] for i,v in enumerate(kept)]
                        cert=enumerate4(matrix)
                        assert cert["d"]>=goal
                        old=cells.get((length,k))
                        if old is None or (cert["d"],-cert["A_d"])>(old["d"],-old["A_d"]):
                            cells[length,k]=dict(**cert,floor=floor(length,k),recipe=dict(cut=cut,columns=cols))
                        record["witness"]=dict(cut=cut,columns=cols)
                        break
    tag="" if args.source=="relative4_signs_relative4_17_51_12_all_1000000.json" else f"{Path(args.source).stem}_"
    name=f"relative4_checks_{tag}{args.radius}_{args.budget}.json"
    (HERE/name).write_text(json.dumps(dict(source=args.source,radius=args.radius,budget=args.budget,cases=cases,
                              cells=[cells[key] for key in sorted(cells)]),indent=1)+"\n")
    print(name,[(q["punctures"],q["columns"],q["excluded"],len(q["limited"])) for q in cases],
          [(n,k,c["d"]) for (n,k),c in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
