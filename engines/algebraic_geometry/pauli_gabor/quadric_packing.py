"""Pack projective column orbits under automorphisms of an elliptic quadric over GF(9)."""
import argparse
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np

from verify import HERE,ADD,MUL,NEG,POWERS,half_words


def projective_points(k):
    return np.array([(0,)*pivot+(1,)+tail for pivot in range(k)
                     for tail in product(range(9),repeat=k-1-pivot)],dtype=np.uint8)


def norm(x,y):
    return ADD[MUL[x,x],NEG[MUL[4,MUL[y,y]]]]


def multiply(a,b):
    x,y=a
    z,w=b
    return int(ADD[MUL[x,z],MUL[4,MUL[y,w]]]),int(ADD[MUL[x,w],MUL[y,z]])


def prepare(kind):
    planes=projective_points(4)
    if kind=="quadric":
        points=np.array([(1,x,y,norm(x,y)) for x,y in product(range(9),repeat=2)]+[(0,0,0,1)],dtype=np.uint8)
    else:
        points=planes.copy()
    inc=np.zeros((len(planes),len(points)),dtype=np.uint8)
    for j in range(4): inc=ADD[inc,MUL[planes[:,j,None],points[None,:,j]]]
    inc=(inc==0).astype(np.int16)
    if kind=="quadric":
        assert dict(zip(*np.unique(inc.sum(axis=1),return_counts=True)))=={1:82,10:738}
    else: assert np.all(inc.sum(axis=1)==91)
    powers=[]
    for a in product(range(9),repeat=2):
        if a==(0,0): continue
        powers=[(1,0)]
        while (z:=multiply(powers[-1],a))!=(1,0): powers.append(z)
        if len(powers)==80: break
    assert len(powers)==80
    lookup={tuple(p):j for j,p in enumerate(points)}
    def permutation(f):
        result=[]
        for p in points:
            v=f(*p)
            pivot=next(x for x in v if x)
            inv=POWERS[-POWERS.index(pivot)%8]
            result.append(lookup[tuple(MUL[inv,x] for x in v)])
        assert len(set(result))==len(points)
        return result
    transforms={}
    for h in (2,4,5,8,10,16,20,40):
        a,b=powers[80//h]
        def rotation(w,x,y,t):
            u,v=multiply((a,b),(x,y))
            return w,u,v,MUL[norm(a,b),t]
        transforms[f"r{h}"]=permutation(rotation)
    transforms["inv"]=permutation(lambda w,x,y,t:(t,x,NEG[y],w))
    transforms["conj"]=permutation(lambda w,x,y,t:(w,x,NEG[y],t))
    for key,b,c in (("tx",1,0),("ty",0,1),("ti",3,0)):
        def translation(w,x,y,t):
            polar=MUL[2,ADD[MUL[x,b],NEG[MUL[4,MUL[y,c]]]]]
            return w,ADD[x,MUL[b,w]],ADD[y,MUL[c,w]],ADD[ADD[t,polar],MUL[norm(b,c),w]]
        transforms[key]=permutation(translation)
    return points,inc,transforms


def orbits(permutations,n):
    seen=set()
    groups=[]
    for i in range(n):
        if i in seen: continue
        todo=[i];seen.add(i)
        for j in todo:
            for p in permutations:
                if p[j] not in seen:
                    todo.append(p[j]);seen.add(p[j])
        groups.append(sorted(todo))
    return groups


def floors():
    root=HERE.parents[1]
    table={tuple(map(int,s.split(","))):v for s,v in json.loads((root/"codetables_gf9.json").read_text()).items()}
    records=[(*nk,ds[0]) for nk,ds in table.items()]
    records.extend(tuple(map(int,line.split()[1:])) for line in (root/"external_floors_2026.txt").read_text().splitlines()
                   if line.startswith("GF9 "))
    for f in root.glob("records*gf9*.json"):
        data=json.loads(f.read_text())
        if isinstance(data,list):
            records.extend((v["n"],v["k"],v["d"]) for v in data if all(s in v for s in ("n","k","d")))
    return {n:(max(d-max(0,s-(k-4)-n) for s,k,d in records if k>=4),hi)
            for (n,dim),(_,hi) in table.items() if dim==4}


def verify(points):
    rows=points.T
    a,b=half_words(rows[:2]),half_words(rows[2:])
    spectrum=np.zeros(len(points)+1,dtype=np.int64)
    for left in a:
        weights=np.count_nonzero(ADD[left,b],axis=1)
        spectrum+=np.bincount(weights,minlength=len(spectrum))
    assert spectrum[0]==1 and int(spectrum.sum())==6561
    d=next(i for i,v in enumerate(spectrum) if i and v)
    return dict(n=len(points),k=4,d=d,A_d=int(spectrum[d]),rows=["".join(map(str,row)) for row in rows],
                spectrum={int(i):int(v) for i,v in enumerate(spectrum) if v})


def pack(matrix,sizes,cap,minimum,length_cap,seconds,backend):
    if backend=="highs":
        from scipy.optimize import Bounds,LinearConstraint,milp
        constraints=[LinearConstraint(matrix,-np.inf,cap),LinearConstraint(sizes,minimum,length_cap)]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads")
            sol=milp(-sizes,integrality=np.ones(len(sizes)),bounds=Bounds(0,1),constraints=constraints,
                     options=dict(time_limit=seconds,threads=1,mip_rel_gap=0))
        return int(sol.status),None if sol.x is None else np.flatnonzero(np.rint(sol.x)).tolist()
    from ortools.sat.python import cp_model
    model=cp_model.CpModel()
    flags=[model.new_bool_var(f"x_{i}") for i in range(len(sizes))]
    for row in matrix:
        model.add(sum(int(a)*v for a,v in zip(row,flags,strict=True) if a)<=cap)
    length=sum(int(a)*v for a,v in zip(sizes,flags,strict=True))
    model.add(length>=minimum);model.add(length<=length_cap);model.maximize(length)
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=seconds
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=19217
    answer=solver.solve(model)
    if answer==cp_model.INFEASIBLE: return 2,None
    if answer==cp_model.UNKNOWN: return 1,None
    assert answer in (cp_model.OPTIMAL,cp_model.FEASIBLE)
    return int(answer!=cp_model.OPTIMAL),[i for i,x in enumerate(flags) if solver.value(x)]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--space",choices=["quadric","whole"],default="quadric")
    cli.add_argument("--seconds",type=float,default=1.0,help="per integer program")
    cli.add_argument("--backend",choices=["cp","highs"],default="cp")
    cli.add_argument("--cap",nargs="+",type=int,default=list(range(5,16)))
    cli.add_argument("--groups",nargs="+",default=["r5","r5+inv","r5+conj","r8","r10","r10+inv","r16",
                                                   "tx+ty","tx+ti","r4+tx","r5+inv+conj","r8+conj","r4+inv"])
    cli.add_argument("--tag",default="pilot")
    args=cli.parse_args()
    points,inc,actions=prepare(args.space)
    bounds=floors()
    length_cap=min(130,max(bounds))
    cells={}
    reports=[]
    for group in args.groups:
        orbit=orbits([actions[name] for name in group.split("+")],len(points))
        sizes=np.array([len(o) for o in orbit])
        matrix=np.unique(np.stack([inc[:,o].sum(axis=1) for o in orbit],axis=1),axis=0)
        for cap in args.cap:
            eligible=[n for n,(lo,hi) in bounds.items() if n<=length_cap and lo<hi and lo<n-cap<=hi]
            if not eligible: continue
            minimum=min(eligible)
            status,chosen=pack(matrix,sizes,cap,minimum,length_cap,args.seconds,args.backend)
            row=dict(group=group,orbits=len(orbit),distinct_constraints=len(matrix),cap=cap,
                     minimum=minimum,status=status)
            if chosen is not None:
                cols=sorted(j for i in chosen for j in orbit[i])
                assert len(cols)>=minimum and len(cols)<=length_cap and int(inc[:,cols].sum(axis=1).max())<=cap
                row.update(n=len(cols),orbit_ids=chosen)
                # Keeping the first n columns loses at most the number removed in distance.
                for n in eligible:
                    if n>len(cols): continue
                    subset=cols[:n]
                    d=n-int(inc[:,subset].sum(axis=1).max())
                    if n in cells and cells[n]["d"]>=d: continue
                    cert=verify(points[subset])
                    assert cert["d"]==d and d>bounds[n][0]
                    cells[n]=dict(**cert,floor=bounds[n][0],recipe=dict(group=group,cap=cap,point_ids=subset))
            reports.append(row)
        print(args.space,group,"witnesses",[(n,c["d"]) for n,c in sorted(cells.items())],flush=True)
        path=HERE/f"packing_{args.space}_{args.tag}.json"
        path.write_text(json.dumps(dict(space=args.space,seconds=args.seconds,groups=args.groups,caps=args.cap,
                                        backend=args.backend,trials=reports,cells=[cells[k] for k in sorted(cells)]),indent=1)+"\n")


if __name__=="__main__":
    main()
