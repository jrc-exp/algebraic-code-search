"""Exact local replacement on all coordinate-generated projective lines over several fields."""
import argparse
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from audit import HERE,ROOT
from ternary_completion import inputs
from weight_tensor import arithmetic


def field_table(q):
    table={tuple(map(int,key.split(","))):list(v) for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
    from directory_bounds import apply_directory
    apply_directory(q,table)
    if q==7:
        for c in json.loads((HERE/"check_space_bounds_7.json").read_text())["improvements"]:
            table[c["n"],c["k"]][1]=min(table[c["n"],c["k"]][1],c["upper"])
    if q==9:
        geometry= json.loads((HERE/"plane_bounds_9.json").read_text())
        for c in geometry["direct_closures"]:
            table[c["n"],c["k"]][1]=min(table[c["n"],c["k"]][1],c["d"])
        for c in geometry["propagated_improvements"]:
            table[c["n"],c["k"]][1]=min(table[c["n"],c["k"]][1],c["upper"])
    return table


def archive(path,data):
    """Keep previous run inputs and witnesses addressable when a bank grows."""
    content=json.dumps(data,indent=1)+"\n"
    digest=sha256(content.encode()).hexdigest()[:16]
    with NamedTemporaryFile(dir=path.parent,delete=False,mode="w",encoding="utf-8") as f:
        f.write(content)
    tmp=Path(f.name)
    try:
        for target in (path,path.with_name(f"{path.stem}_{digest}.json")):
            try:
                os.link(tmp,target)
                return target
            except FileExistsError:
                if target.read_text(encoding="utf-8")==content:
                    return target
        raise ValueError(f"Content hash collision at {path}")
    finally:
        tmp.unlink()


@cache
def field(q):
    if q in (5,9):
        add,mul,_,neg,inv=arithmetic(q)
    elif q in (2,3,7):
        a,b=np.indices((q,q))
        add,mul=(a+b)%q,a*b%q
        neg,inv=np.argmax(add==0,axis=1),np.argmax(mul==1,axis=1)
    else:
        a,b=np.indices((q,q))
        add=a^b
        poly={4:7,8:11}[q]
        mul=np.zeros_like(a)
        while b.any():
            mul^=a*(b&1)
            a=a*2
            a=np.where(a>=q,a^poly,a)
            b=b//2
        neg,inv=np.arange(q),np.argmax(mul==1,axis=1)
    return tuple(x.astype(np.uint8) for x in (add,mul,neg,inv))


def matrix_product(q,a,b):
    add,mul,_,_=field(q)
    c=np.zeros((len(a),b.shape[1]),dtype=np.uint8)
    for i in range(len(b)):
        c=add[c,mul[a[:,i,None],b[i]]]
    return c


def nullspace(q,a):
    add,mul,neg,inv=field(q)
    a=a.copy()
    r,piv=0,[]
    for j in range(a.shape[1]):
        rows=np.flatnonzero(a[r:,j])
        if not len(rows):
            continue
        i=rows[0]+r
        a[[r,i]]=a[[i,r]]
        row=mul[a[r],inv[a[r,j]]]
        a=add[a,mul[neg[a[:,j,None]],row]]
        a[r]=row
        piv.append(j)
        r+=1
    free=[j for j in range(a.shape[1]) if j not in piv]
    out=np.zeros((len(free),a.shape[1]),dtype=np.uint8)
    for i,j in enumerate(free):
        out[i,j]=1
        out[i,piv]=neg[a[:r,j]]
    return out


def reconstruct(q,g,rec):
    n,k,d,i,j,dir,*counts=rec
    add,mul,_,inv=field(q)
    a,b=g[:,i],g[:,j]
    line=np.stack([a,b,*[add[a,mul[s,b]] for s in range(1,q)]],axis=1)
    def key(col):
        nz=np.flatnonzero(col)
        return mul[inv[col[nz[0]]],col].tobytes() if len(nz) else None
    keys={key(c) for c in line.T}
    assert len(keys)==q+1
    cut=[h for h,c in enumerate(g.T) if key(c) in keys]
    kept=np.delete(g,cut,axis=1)
    if dir<0:
        final=np.column_stack((kept,np.repeat(line,counts,axis=1)))
    elif dir:
        t,=counts
        kept=np.column_stack((kept,np.repeat(line[:,[int(dir==1)]],t,axis=1)))
        final=matrix_product(q,nullspace(q,line[:,[dir-1]].T),kept)
    else:
        final=matrix_product(q,nullspace(q,line[:,:2].T),kept)
    assert final.shape==(k,n)
    return final,cut


def spectrum(q,g):
    add,mul,neg,_=field(q)
    def span(rows):
        out=np.zeros((1,g.shape[1]),dtype=np.uint8)
        for r in rows:
            out=np.concatenate([add[out,mul[a,r]] for a in range(q)])
        return out
    split=0
    while split<len(g) and q**(split+1)<=8192:
        split+=1
    low=span(g[:split])
    h=np.zeros(g.shape[1]+1,dtype=np.int64)
    for v in span(g[split:]):
        h+=np.bincount(np.count_nonzero(low!=neg[v],axis=1),minlength=len(h))
    assert h[0]==1 and int(h.sum())==q**len(g)
    return {j:int(w) for j,w in enumerate(h) if w}


def native(exe,q,g,floors,delta,planes=None):
    add,mul,_,_=field(q)
    k,n=g.shape
    lines=[f"{q} {n} {k} {delta}",*( " ".join(map(str,x.flat)) for x in (add,mul,*floors)),
           *["".join(map(str,r)) for r in g]]
    command=[exe]
    if planes is not None:
        command.append("--profiles")
        lines.extend([str(len(planes)),*[" ".join(map(str,b)) for b in planes]])
    raw=subprocess.check_output(command,input="\n".join(lines)+"\n",text=True,stderr=subprocess.DEVNULL)
    head,*records=raw.splitlines()
    return list(map(int,head.split())),[list(map(int,s.split())) for s in records]


def control(exe,binary=False):
    rng=np.random.default_rng(2781)
    for q in ((2,) if binary else (3,4,5,7,8,9)):
        g=np.column_stack((np.eye(4,dtype=np.uint8),rng.integers(0,q,size=(4,9),dtype=np.uint8)))
        floors=np.full((3,257),1000,dtype=np.int32)
        floors[:,3:20]=0
        head,wins=native(exe,q,g,floors,2)
        orig=spectrum(q,g)
        md=min(w for w in orig if w)
        assert head[:2]==[md,orig[md]]
        assert {w[1] for w in wins}=={2,3,4}
        for w in wins:
            matrix,_=reconstruct(q,g,w)
            assert min(d for d in spectrum(q,matrix) if d)==w[2]


def bank(q,exclude_provenance=None):
    if q==3:
        return inputs(True)
    records,donors=[],{}
    if q==2:
        from doubly_even import parents
        from cyclic_constituents import new_floors
        _,prior=new_floors()
        records.extend(prior)
        for file,i,c,_ in parents():
            if exclude_provenance and exclude_provenance in str(c.get("provenance","")):
                continue
            rows=tuple(c.get("rows",c.get("rows_hex",[])))
            donors[rows]=(file,i,c)
            records.append((c["n"],c["k"],c["d"]))
    files=[*sorted(ROOT.glob("records*.json")),ROOT/"results/tier1_magma_independent.json"]
    for f in files:
        raw=json.loads(f.read_text(encoding="utf-8-sig"))
        if not isinstance(raw,list):
            continue
        for i,c in enumerate(raw):
            if not isinstance(c,dict) or c.get("q",q if f"gf{q}" in f.stem or c.get("field")==f"GF({q})" else None)!=q:
                continue
            if exclude_provenance and exclude_provenance in str(c.get("provenance","")):
                continue
            if all(isinstance(c.get(j),int) for j in ("n","k","d")):
                records.append((c["n"],c["k"],c["d"]))
            g=c.get("rows",[])
            if len(g)==c.get("k") and all(isinstance(s,str) and len(s)==c["n"] and all(ch in "012345678"[:q] for ch in s) for s in g):
                donors.setdefault(tuple(g),(f.relative_to(ROOT).as_posix(),i,c))
    for public in (HERE/f"public_parents_gf{q}.json",HERE/f"chen_parents_gf{q}.json",HERE/f"public_high_gf{q}.json",HERE/f"extra_parents_gf{q}.json"):
        if not public.exists():
            continue
        for i,c in enumerate(json.loads(public.read_text())["parents"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),(public.relative_to(ROOT).as_posix(),i,c))
    return records,donors


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--q",type=int,choices=(2,3,4,5,7,8,9),required=True)
    cli.add_argument("--delta",type=int,default=12)
    cli.add_argument("--messages",type=int,default=20000000)
    cli.add_argument("--input",type=Path,help="Search only the parent matrices in this archived input")
    args=cli.parse_args()
    exe=args.solver.resolve()
    control(exe,args.q==2)
    q=args.q
    table=field_table(q)
    records,donors=bank(q)
    if q==3:
        for i,c in enumerate(json.loads((HERE/"ternary_completion_cells.json").read_text())["cells"]):
            records.append((c["n"],c["k"],c["d"]))
            donors.setdefault(tuple(c["rows"]),("ternary_completion_cells.json",i,c))
    if args.input:
        source=args.input.resolve()
        data=json.loads(source.read_text())
        if isinstance(data,list):
            entries=data
            if any(c.get("q")!=q for c in entries):
                raise ValueError("Input dashboard contains a different field")
        else:
            assert data["field"]==q
            entries=data["parents"]
        donors={tuple(c["rows"]):(source.relative_to(ROOT).as_posix(),i,c) for i,c in enumerate(entries)}
    records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_2026.txt").read_text().splitlines()
                   if line.startswith(f"GF{q} "))
    # Prefix closure of the table under puncturing and shortening, all q-ary.
    records.extend((n,k,v[0]) for (n,k),v in table.items())
    if q==2:
        records.extend([(n+1,k,d+1) for n,k,d in records if d%2])
    @cache
    def floor(n,k):
        return max((d-max(0,l-(j-k)-n) for l,j,d in records if j>=k),default=0)
    @cache
    def thresholds(k):
        return np.array([[floor(n,k-r) if (n,k-r) in table and floor(n,k-r)<table[n,k-r][1] else 1000
                          for n in range(257)] for r in range(3)],dtype=np.int32)
    logs,cells=[],{}
    for rows,(file,i,c) in donors.items():
        k,n=c["k"],c["n"]
        if q**k>args.messages or k<3 or n>256:
            continue
        g=np.array([list(map(int,s)) for s in rows],dtype=np.uint8)
        floors=thresholds(k).copy()
        for (nn,kk),v in cells.items():
            if kk<=k<=kk+2:
                floors[k-kk,nn]=max(floors[k-kk,nn],v["d"])
        head,wins=native(exe,q,g,floors,args.delta)
        md,ad,lines,lookups,maxlook=head
        rec=dict(file=file,index=i,n=n,k=k,d=c["d"],exact=md,A_d=ad,lines=lines,lookups=lookups,
                 max_lookups=maxlook,sha256=sha256("".join(rows).encode()).hexdigest())
        logs.append(rec)
        if md!=c["d"] or isinstance(c.get("A_d"),int) and ad!=c["A_d"]:
            rec["parent_mismatch"]=True
            continue
        for w in wins:
            nn,kk,dd=w[:3]
            final,cut=reconstruct(q,g,w)
            h=spectrum(q,final)
            assert min(d for d in h if d)==dd
            cells[nn,kk]=dict(n=nn,k=kk,d=dd,A_d=h[dd],spectrum=h,rows=["".join(map(str,r)) for r in final],
                           guaranteed=dd,file=file,index=i,floor=floor(nn,kk),recipe=dict(native=w,removed=cut,parent_sha256=rec["sha256"]))
    tag="_"+args.input.stem if args.input else ""
    path=HERE/f"projective_lines_{q}_{args.delta}_{args.messages}{tag}.json"
    path=archive(path,dict(field=q,trials=logs,candidates=list(cells.values())))
    print(path.name,len(logs),sum(t["lines"] for t in logs),[(n,k,v["d"]) for (n,k),v in sorted(cells.items())],flush=True)


if __name__=="__main__":
    main()
