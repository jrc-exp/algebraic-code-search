"""Use the quadratic Veronese embedding to bound the cost of weight-divisibility surgery."""
import json
from itertools import combinations_with_replacement
import numpy as np

from audit import HERE,ROOT


def arithmetic(q):
    a,b=np.indices((q,q))
    if q==5:
        add=(a+b)%5
        mul=a*b%5
        conj=np.arange(5)
    else:
        # GF(9) digit convention used by the FABLE bank, t²=t+1.
        x,y,u,v=a%3,a//3,b%3,b//3
        add=(x+u)%3+3*((y+v)%3)
        mul=(x*u+y*v)%3+3*((x*v+y*u+y*v)%3)
        vals=np.arange(9)
        conj=mul[mul[vals,vals],vals]
    neg=np.argmax(add==0,axis=1)
    inv=np.argmax(mul==1,axis=1)
    return add,mul,conj,neg,inv


def matmul(q,a,b):
    if q==5:
        return (a@b)%5
    x,y,u,v=a%3,a//3,b%3,b//3
    mixed=y@v
    return (x@u+mixed)%3+3*((x@v+y@u+mixed)%3)


def flatten(q,g):
    _,mul,conj,_,_=arithmetic(q)
    v=np.stack([mul[g[i],g[j]] for i,j in combinations_with_replacement(range(len(g)),2)])
    return matmul(q,v,conj[v].T)


def rank(q,a):
    add,mul,_,neg,inv=arithmetic(q)
    a=a.copy()
    r=0
    for j in range(a.shape[1]):
        nz=np.flatnonzero(a[r:,j])
        if not len(nz):
            continue
        i=r+nz[0]
        a[[r,i]]=a[[i,r]]
        a[r]=mul[a[r],inv[a[r,j]]]
        a[r+1:]=add[a[r+1:],mul[neg[a[r+1:,j,None]],a[r]]]
        r+=1
        if r==len(a):
            break
    return r


def control(q):
    rng=np.random.default_rng(73)
    _,mul,conj,_,_=arithmetic(q)
    p=5 if q==5 else 3
    for k in (2,3,4):
        g=rng.integers(0,q,size=(k,9),dtype=np.int32)
        h=flatten(q,g)
        for msg in rng.integers(0,q,size=(30,k)):
            w=matmul(q,msg,g)
            lift=np.array([mul[mul[msg[i],msg[j]],1 if i==j else 2]
                           for i,j in combinations_with_replacement(range(k),2)])
            assert matmul(q,matmul(q,lift,h),conj[lift])==np.count_nonzero(w)%p
        one=flatten(q,g[:,:1])
        assert rank(q,one)==int(g[:,0].any())


def main():
    report=[]
    for q,p in ((5,5),(9,3)):
        control(q)
        table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
        rows,records={},[]
        for f in sorted(ROOT.glob("records*.json")):
            raw=json.loads(f.read_text(encoding="utf-8-sig"))
            if not isinstance(raw,list):
                continue
            for index,c in enumerate(raw):
                if not isinstance(c,dict) or c.get("q",q if f"gf{q}" in f.stem else None)!=q:
                    continue
                if all(isinstance(c.get(j),int) for j in ("n","k","d")):
                    records.append((c["n"],c["k"],c["d"]))
                g=c.get("rows",[])
                if not g or not all(isinstance(s,str) and len(s)==c["n"] for s in g) or len(g)!=c["k"]:
                    continue
                if q==9 and "t^2 + 2t + 2" not in c.get("field_polynomial",""):
                    continue
                rows.setdefault(tuple(g),(f.name,index,c))
        records.extend(tuple(map(int,line.split()[1:])) for line in (ROOT/"external_floors_2026.txt").read_text().splitlines()
                       if line.startswith(f"GF{q} "))
        for matrix,(file,index,c) in rows.items():
            g=np.array([list(map(int,s)) for s in matrix],dtype=np.int32)
            n,k,d=c["n"],c["k"],c["d"]
            r=rank(q,flatten(q,g))
            cases=[]
            for cuts in range(5):
                benefit=p*((d-cuts+p-1)//p)
                lengths=[l for l in range(n-cuts,257) if (l,k) in table and
                        benefit>max(table[l,k][0],max((dd-max(0,ll-(kk-k)-l) for ll,kk,dd in records if kk>=k),default=0))]
                budget=max(lengths,default=n-cuts-1)-(n-cuts)
                cases.append(dict(cuts=cuts,max_additions=budget,minimum_for_single_residual=max(0,r-cuts-1),
                                  excluded=max(0,r-cuts-1)>budget))
            report.append(dict(q=q,file=file,index=index,n=n,k=k,d=d,flattening_rank=r,cases=cases))
    (HERE/"weight_tensor.json").write_text(json.dumps(dict(trials=report),indent=1)+"\n")
    print([(q,len([r for r in report if r["q"]==q]),
            sum(not c["excluded"] for r in report if r["q"]==q for c in r["cases"])) for q in (5,9)])


if __name__=="__main__":
    main()
