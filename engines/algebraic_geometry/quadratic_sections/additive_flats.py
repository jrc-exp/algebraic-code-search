"""Partitions induced by binary quotient spaces and spreads of four-dimensional flats."""
from collections import Counter,defaultdict
from itertools import combinations, product
import random

from extend import space
from run import EXP,LOG


def basis(rows):
    pivots={}
    for x in rows:
        for i in sorted(pivots,reverse=True):
            if x>>i&1:
                x^=pivots[i]
        if x:
            i=x.bit_length()-1
            for j,v in pivots.items():
                if v>>i&1:
                    pivots[j]^=x
            pivots[i]=x
    return tuple(pivots[i] for i in sorted(pivots))


def spaces(dim):
    for pivots in combinations(range(8),dim):
        rows=[]
        for p in pivots:
            free=[1<<b for b in range(p) if b not in pivots]
            rows.append([v|(1<<p) for v in space(free)])
        yield from product(*rows)


def points(mask):
    return sorted(EXP[j] for j in range(255) if mask>>(j%15)&1)


def parallel(mask,dim):
    residues={i for i in range(15) if mask>>i&1}
    def preserves(a,b):
        return {(a*x+b)%15 for x in residues}==residues
    trans=next(b for b in range(1,16) if preserves(1,b))
    frob,shift=next((1<<s,b) for s in range(1,9) for b in range(15) if preserves(1<<s,b))
    actions=[]
    for a,b in [(1,trans),(frob,shift)]:
        mapping=[0]*256
        for j,x in enumerate(EXP):
            mapping[x]=EXP[(a*j+b)%255]
        actions.append(mapping)
    domain=points(mask)
    seen=set()
    total=0
    for u in spaces(dim):
        total+=1
        if u in seen:
            continue
        seen.add(u)
        orbit=[u]
        for v in orbit:
            for action in actions:
                w=basis([action[x] for x in v])
                if w not in seen:
                    seen.add(w)
                    orbit.append(w)
        subgroup=space(u)
        blocks=defaultdict(int)
        for j,x in enumerate(domain):
            blocks[min(x^s for s in subgroup)] |= 1<<j
        yield dict(directions=u,multiplicity=len(orbit)),tuple(blocks[k] for k in sorted(blocks))
    expected=1
    denom=1
    for i in range(dim):
        expected*=256-(1<<i)
        denom*=(1<<dim)-(1<<i)
    assert total==len(seen)==expected//denom


def spread_labels(twist):
    exp=[1]
    for _ in range(14):
        v=exp[-1]<<1
        exp.append(v^0x13 if v&16 else v)
    assert len(set(exp))==15
    labels=[-1]*256
    for x in range(1,16):
        labels[x]=15
        labels[x<<4]=16
    for i in range(15):
        power=4 if (twist>>(i%3))&1 else 1
        for j,x in enumerate(exp):
            xy=x|(exp[(i+power*j)%15]<<4)
            assert labels[xy]<0
            labels[xy]=i
    assert all(labels[x]>=0 for x in range(1,256))
    labels[0]=17
    return labels


def spreads(mask,charts):
    rng=random.Random(14043136)
    domain=points(mask)
    templates=[spread_labels(twist) for twist in (0,1)]
    for chart in range(charts):
        axes=[1<<j for j in range(8)]
        if chart:
            axes=[]
            while len(axes)<8:
                x=rng.randrange(1,256)
                if len(basis([*axes,x]))>len(axes):
                    axes.append(x)
        linear=space(axes)
        for origin in (0,rng.randrange(1,256)):
            for twist,labels in enumerate(templates):
                blocks=defaultdict(int)
                for j,x in enumerate(domain):
                    blocks[labels[linear[x]^origin]] |= 1<<j
                yield dict(chart=chart,axes=axes,origin=origin,twist=twist),tuple(blocks[k] for k in sorted(blocks))


def norm_pencils(mask):
    """All 256 normalized GF(16)-quadratic forms and all 256 relative linear perturbations."""
    residues={i for i in range(15) if mask>>i&1}
    def preserves(a,b):
        return {(a*x+b)%15 for x in residues}==residues
    period=next(b for b in range(1,16) if preserves(1,b))
    frob,shift=next((1<<s,b) for s in range(1,9) for b in range(15) if preserves(1<<s,b))
    domain=points(mask)
    norm=[0 if x==0 else EXP[(17*LOG[x])%255] for x in range(256)]
    tr=[0 if x==0 else x^EXP[(16*LOG[x])%255] for x in range(256)]
    sq=[0 if x==0 else EXP[(2*LOG[x])%255] for x in range(256)]
    lin=[[tr[EXP[(LOG[a]+LOG[x])%255]] if a and x else 0 for x in range(256)] for a in range(256)]
    quad=[[norm[x]^sq[lin[a][x]] for x in range(256)] for a in range(256)]
    assert Counter(q.count(0) for q in quad)=={1:120,31:136}
    actions=[]
    for s,j in ((1,period),(frob,shift)):
        # For T(x)=lambda*x^s, Q_new(Tx) = Norm(lambda)*Q_old(x)^s.
        aa=[0]+[EXP[(s*LOG[x]+8*17*j-j)%255] for x in range(1,256)]
        bb=[0]+[EXP[(s*LOG[x]+17*j-j)%255] for x in range(1,256)]
        for a,b in ((0,0),(71,32),(1,255)):
            for x in domain:
                image=EXP[(j+s*LOG[x])%255]
                old=quad[a][x]^lin[b][x]
                scaled=EXP[(17*j+s*LOG[old])%255] if old else 0
                assert quad[aa[a]][image]^lin[bb[b]][image]==scaled
        actions.append((aa,bb))
    seen=set()
    for a in range(256):
        for b in range(256):
            pair=(a,b)
            if pair in seen:
                continue
            seen.add(pair)
            orbit=[pair]
            for u,v in orbit:
                for aa,bb in actions:
                    w=(aa[u],bb[v])
                    if w not in seen:
                        seen.add(w)
                        orbit.append(w)
            blocks=defaultdict(int)
            for j,x in enumerate(domain):
                blocks[quad[a][x]^lin[b][x]] |= 1<<j
            yield dict(quadratic=a,linear=b,anisotropic=quad[a].count(0)==1,multiplicity=len(orbit)),tuple(
                blocks[k] for k in sorted(blocks))
    assert len(seen)==65536
