"""Try cyclic and semilinear symmetries of projective parity-check columns."""
import argparse
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from audit import HERE
from field_quotient import echelon,search_bank
from four_general import verify
from projective_lines import archive,field,matrix_product


def factors(n):
    return [i for i in range(2,n+1) if n%i==0 and all(i%j for j in range(2,int(i**0.5)+1))]


def power(q,m,e):
    y=np.eye(len(m),dtype=np.uint8)
    while e:
        if e%2:
            y=matrix_product(q,y,m)
        m=matrix_product(q,m,m)
        e//=2
    return y


def primitive(q,r):
    """A companion matrix of multiplicative order q**r-1 generates the extension field."""
    size=q**r-1
    identity=np.eye(r,dtype=np.uint8)
    divisors=factors(size)
    _,_,neg,_=field(q)
    constants=set()
    for a in range(1,q):
        determinant=a if r%2 else int(neg[a])
        value=np.array([[determinant]],dtype=np.uint8)
        if all(power(q,value,(q-1)//p)[0,0]!=1 for p in factors(q-1)):
            constants.add(a)
    for coefficients in product(range(q),repeat=r):
        if coefficients[0] not in constants:
            continue
        m=np.zeros((r,r),dtype=np.uint8)
        m[1:,:-1]=np.eye(r-1,dtype=np.uint8)
        m[:,-1]=coefficients
        if np.array_equal(power(q,m,size),identity) and all(
            not np.array_equal(power(q,m,size//p),identity) for p in divisors):
            return m
    raise ValueError("No primitive companion matrix")


def actions(q,r):
    identity=np.eye(r,dtype=np.uint8)
    add,mul,neg,_=field(q)
    p=2 if q in (4,8) else 3 if q==9 else q
    if q!=p:
        yield "frobenius",2 if q in (4,9) else 3,p,identity
    for length in range(3,r+1):
        m=identity.copy()
        m[:length,:length]=np.roll(np.eye(length,dtype=np.uint8),1,axis=0)
        yield f"cycle{length}",length,1,m
    # Restrict the (r+1)-cycle to the sum-zero subspace, in the basis e_i-e_r.
    augmentation=np.zeros((r,r),dtype=np.uint8)
    augmentation[0,:]=neg[1]
    augmentation[1:,:-1]=np.eye(r-1,dtype=np.uint8)
    yield f"augmentation{r+1}",r+1,1,augmentation
    for largest in range(3,r+1):
        m=identity.copy()
        for i in range(1,largest):
            m[i-1,i]=1
        order=p
        while order<largest:
            order*=p
        yield f"jordan{largest}",order,1,m
    for pairs in range(1,r//2+1):
        m=identity.copy()
        for j in range(pairs):
            m[j,pairs+j]=1
        yield f"unipotent{pairs}pairs",p,1,m
    if p!=2:
        for dim in range(1,r//2+1):
            m=identity.copy()
            for j in range(dim):
                m[j,j]=neg[1]
            yield f"involution{dim}",2,1,m
    z=next(a for a in range(1,q) if len({int(power(q,np.array([[a]],dtype=np.uint8),j)[0,0])
                                            for j in range(q-1)})==q-1)
    for t in (3,4,5,7,8):
        if (q-1)%t:
            continue
        scalar=int(power(q,np.array([[z]],dtype=np.uint8),(q-1)//t)[0,0])
        m=identity.copy()
        for i in range(1,r):
            m[i,i]=mul[m[i-1,i-1],scalar]
        yield f"diagonal{t}",t,1,m
    # Binary forms of degree r-1 carry an action of PGL(2,q). Different powers
    # of the same torus character can occur even over the quadratic extension.
    base=primitive(q,2)
    sym=np.zeros((r,r),dtype=np.uint8)
    for j in range(r):
        poly=np.array([1],dtype=np.uint8)
        for i in [0]*(r-1-j)+[1]*j:
            out=np.zeros(len(poly)+1,dtype=np.uint8)
            out[:-1]=mul[base[0,i],poly]
            out[1:]=add[out[1:],mul[base[1,i],poly]]
            poly=out
        sym[:,j]=poly
    for t in range(3,q+2):
        if (q+1)%t==0:
            yield f"nonsplittorus{t}",t,1,power(q,sym,(q+1)//t)
    for s in (r,r-1,r-2):
        base=primitive(q,s)
        full=q**s-1
        group=full//(q-1) if r==s else full
        for t in (3,4,5,7,8,9,11,13):
            if group%t:
                continue
            m=identity.copy()
            m[:s,:s]=power(q,base,group//t)
            yield f"extension{s}order{t}",t,1,m


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q",type=int,required=True)
    cli.add_argument("--rank",type=int,default=5)
    cli.add_argument("--steps",type=int,default=120)
    cli.add_argument("--seed",type=int,default=20261207)
    cli.add_argument("--target",type=int,help="Continue beyond the first open table entry")
    cli.add_argument("--action",help="Search only the named projective action")
    cli.add_argument("--solver",type=Path,required=True)
    a=cli.parse_args()
    q,r=a.q,a.rank
    _,bounds=search_bank(q)
    first=next(n for n in range(r+1,257) if bounds(n,n-r)[0]<5<=bounds(n,n-r)[1])
    target=a.target or first
    add,mul,_,_=field(q)
    for name,order,frobenius,m in actions(q,r):
        if a.action and name!=a.action:
            continue
        tag=f"{q}_{r}_{name}_{a.steps}_{a.seed}"
        if a.target:
            tag+=f"_target{target}"
        path=HERE/f"four_orbits_{tag}.json"
        if path.exists():
            continue
        lines=[f"{q} {r} {a.steps} {target} {a.seed} 0"," ".join(map(str,add.flat))," ".join(map(str,mul.flat)),
               f"{order} {frobenius}"," ".join(map(str,(q**np.arange(r))@m))]
        raw=subprocess.check_output([a.solver.resolve(),"--orbits"],input="\n".join(lines)+"\n",text=True)
        blocks,valid,companions,steps,n,*pts=map(int,raw.split())
        assert n==len(pts)
        h=(np.array(pts,dtype=int)[:,None]//(q**np.arange(r))%q).astype(np.uint8).T
        rank=len(echelon(q,h)[0]) if n else 0
        if rank==r:
            np.testing.assert_array_equal(verify(q,r,pts),h)
        archive(path,dict(field=q,rank=r,first_target=first,target=target,action=name,matrix=m.tolist(),frobenius=frobenius,
                          projective_order=order,orbits=blocks,admissible_orbits=valid,
                          first_orbit_compatible_companions=companions,steps=steps,seed=a.seed,n=n,
                          full_rank=rank==r,points=pts,check_rows=["".join(map(str,row)) for row in h]))
        print(name,n,rank,companions,flush=True)


if __name__=="__main__":
    main()
