"""Build and check GF(8) Construction X matrices and their elementary descendants."""
import argparse
from collections import defaultdict
from functools import lru_cache
import itertools
import json
import math
import os
import subprocess
import tempfile

from gf8_campaign import FIELD, ROOT, connect, initial_bank, lattice, native, proof_method, store
from check_phase3_gf8 import verify_witness
from phase3_xx_combiner import rref, in_span


def digits(values):
    return ''.join(map(str,values))


def publish(path,data):
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=ROOT,delete=False) as f:
        json.dump(data,f,indent=2)
        f.write('\n')
    os.replace(f.name,path)


def tail_lengths(rank):
    # In even characteristic the degree-two evaluations admit one extra
    # column (the nucleus of the conic), giving the [10,3,8] octary code.
    return range(rank,11 if rank==3 else 10)


def packed(poly):
    return list(map(int,poly))


def bank(db):
    previous,baseline=initial_bank()
    codes={(73,g):dict(n=73,k=r['k'],generator=g,d=r['lower_bound'],word=r['attaining_word'],
                        proof='gf8_length73_verified.json' if 'base_mask' not in r else 'gf8_73_neighbor_pilot.json')
           for g,r in previous.items()}
    for n,k,g,f,d,w,method,origin in db.execute("select n,k,generator,floor,value,word,method,origin from checks where status='proven' order by value"):
        if d!=f+1:
            raise ValueError('inconsistent native proof threshold')
        if (n,g) in codes and codes[n,g]['d']>=d:
            continue
        codes[n,g]=dict(n=n,k=k,generator=g,d=d,word=w,proof=method,origin=origin)
    for (n,g),c in codes.items():
        if c['word']=='-':
            saved=db.execute("""select value,word from checks where n=? and generator=?
                                and status='witness' order by value limit 1""",(n,g)).fetchone()
            if saved:
                weight,word=saved
                if weight<c['d']:
                    raise ValueError('saved word below proved bound')
                verify_witness(dict(c,floor=weight),word,weight)
                c['word']=word
    return codes,baseline


def kernel_search(db,tries,seconds,threads):
    # Try kernels even when their own dimension has a better table entry.
    # A table tie or a near miss can still certify a new longer code.
    codes,baseline=bank(db)
    groups=defaultdict(list)
    for c in codes.values():
        if c['n']==73 and c['k']>3:
            groups[c['k']].append(c)
    factors=lattice.factor_xn_minus_lam(73,1,FIELD)
    for k,parents in sorted(groups.items()):
        parents.sort(key=lambda c:(-c['d'],c['generator']))
        for codim in sorted({len(f)-1 for f in factors}):
            tops=parents[0]['d']
            targets={baseline[73+t,k]+1 for t in tail_lengths(codim)
                     if baseline.get((73+t,k),1000)<tops+t-codim+1}
            for target in sorted(targets):
                if any(p['d']>=target for p in parents):
                    continue
                tests=0
                for p in parents:
                    hit=False
                    for f in factors:
                        if len(f)-1!=codim or lattice.p_mod(packed(p['generator']),f,FIELD)==[0]:
                            continue
                        g=digits(lattice.p_mul(packed(p['generator']),f,FIELD))
                        old=codes.get((73,g))
                        if old and old['d']>=target:
                            hit=True
                            break
                        c=dict(n=73,k=k-codim,generator=g,floor=target-1,
                               origin=f"Construction X kernel of {p['generator']}, factor {digits(f)}")
                        existing=db.execute('select status from checks where n=73 and generator=? and floor=?',
                                            (g,target-1)).fetchone()
                        if existing:
                            continue
                        tests+=1
                        (s,v,w),=native([c],3,8,1)
                        method='depth=3 rounds=8'
                        if s=='unresolved':
                            width=min(c['k'],24,73-c['k'])
                            method=proof_method(c['n'],c['k'],width)
                            try:
                                (s,v,w),=native([c],1,1,threads,width,seconds)
                            except subprocess.TimeoutExpired:
                                s='timeout'
                        if s=='proven':
                            (upper,weight,word),=native([dict(c,floor=v)],4,32,1)
                            if upper=='witness':
                                if weight!=v:
                                    raise ValueError('contradictory kernel distance')
                                w=word
                            codes[73,g]=dict(n=73,k=k-codim,generator=g,d=v,word=w,proof=method)
                            hit=True
                        store(db,c,s,v,w,method)
                        db.commit()
                        if hit or tests>=tries:
                            break
                    if hit or tests>=tries:
                        break


def extend_parents(db,tries,seconds,threads,from_cell=None):
    # A parent that only ties its table can still win after appending a tail.
    codes,baseline=bank(db)
    spent=defaultdict(int)
    for sub in sorted(codes.values(),key=lambda c:(-c['k'],c['generator'])):
        n=sub['n']
        if from_cell and ((n,sub['k'])!=tuple(from_cell[:2]) or sub['d']<from_cell[2]):
            continue
        for factor in factors_of(n):
            r=len(factor)-1
            if r>3:
                continue
            parent,rem=lattice.p_divmod(packed(sub['generator']),factor,FIELD)
            if rem!=[0]:
                continue
            k=sub['k']+r
            targets={baseline[n,k]+1}
            for t in tail_lengths(r):
                if (n+t,k) in baseline and sub['d']>baseline[n+t,k]:
                    targets.add(baseline[n+t,k]+1-(t-r+1))
            g=digits(parent)
            for d in sorted(targets,reverse=not from_cell):
                if d>sub['d'] or d<=1 or (n,g) in codes and codes[n,g]['d']>=d:
                    continue
                if spent[n,k]>=tries or db.execute('select 1 from checks where n=? and generator=? and floor=? and status in (?,?,?)',
                    (n,g,d-1,'proven','witness','timeout')).fetchone():
                    continue
                c=dict(n=n,k=k,floor=d-1,generator=g,origin=f"supercode of {sub['generator']}, removed {digits(factor)}")
                (s,v,w),=native([c],3,16,1)
                method='depth=3 rounds=16'
                if s=='unresolved':
                    spent[n,k]+=1
                    width=min(k,n-k,24)
                    method=proof_method(n,k,width)
                    try:
                        (s,v,w),=native([c],1,1,threads,width,seconds)
                    except subprocess.TimeoutExpired:
                        s='timeout'
                if s=='proven':
                    (upper,wgt,wit),=native([dict(c,floor=v)],4,32,1)
                    if upper=='witness':
                        if wgt!=v:
                            raise ValueError('contradictory parent distance')
                        w=wit
                    codes[n,g]=dict(n=n,k=k,generator=g,d=v,word=w,proof=method)
                store(db,c,s,v,w,method)
                db.commit()


def deepen_families(db,tries,seconds,threads):
    """Concentrate several certified sibling kernels inside the same parent for multiple tails."""
    codes,_=bank(db)
    grouped=defaultdict(list)
    for c in codes.values():
        grouped[c['n'],c['k']].append(c)
    for (n,k),parents in sorted(grouped.items()):
        if not 18<=k<=30:
            continue
        factors=[f for f in factors_of(n) if 2<=len(f)<=5]
        known={mask_of(c):c['d'] for c in codes.values() if c['n']==n}
        def score(p):
            pm=mask_of(p)
            return sum(1 for km,d in known.items() if km&pm==pm and d>p['d'])
        spent=0
        for parent in sorted(parents,key=lambda p:(-p['d'],-score(p),p['generator']))[:3]:
            gp=packed(parent['generator'])
            for f in factors:
                if lattice.p_mod(gp,f,FIELD)==[0]:
                    continue
                g=digits(lattice.p_mul(gp,f,FIELD))
                r=len(f)-1
                # A difference of three covers the most productive short RS tails.
                for d in range(parent['d']+r+1,parent['d']+1,-1):
                    old=codes.get((n,g))
                    if spent>=tries or old and old['d']>=d:
                        break
                    failed=db.execute("select min(value) from checks where n=? and generator=? and status='witness'",(n,g)).fetchone()[0]
                    if failed is not None and failed<d:
                        continue
                    if db.execute("select 1 from checks where n=? and generator=? and floor=? and status='timeout'",(n,g,d-1)).fetchone():
                        continue
                    c=dict(n=n,k=k-r,generator=g,floor=d-1,origin=f"sibling kernel of {parent['generator']}, factor {digits(f)}")
                    (st,v,w),=native([c],3,12,1)
                    method='depth=3 rounds=12'
                    if st=='unresolved':
                        spent+=1
                        width=min(24,k-r,n-k+r)
                        method=proof_method(n,k-r,width)
                        try:
                            (st,v,w),=native([c],1,1,threads,width,seconds)
                        except subprocess.TimeoutExpired:
                            st='timeout'
                    if st=='proven':
                        (u,wt,word),=native([dict(c,floor=v)],4,24,1)
                        if u=='witness':
                            if wt!=v:
                                raise ValueError('contradictory sibling distance')
                            w=word
                        codes[n,g]=dict(n=n,k=k-r,generator=g,d=v,word=w,proof=method)
                    store(db,c,st,v,w,method)
                    db.commit()
                    if st=='proven':
                        break


@lru_cache(None)
def factors_of(n):
    return lattice.factor_xn_minus_lam(n,1,FIELD)


def mask_of(c):
    g=packed(c['generator'])
    return sum(1<<i for i,f in enumerate(factors_of(c['n'])) if lattice.p_mod(g,f,FIELD)==[0])


@lru_cache(None)
def multipliers(n):
    """Coordinate i -> a*i mod n sends an irreducible factor to gcd(f(x^a),x^n-1)."""
    fs=factors_of(n)
    index={tuple(f):i for i,f in enumerate(fs)}
    modulus=[1]+[0]*(n-1)+[1]
    seen=set(); actions=[]
    for a in range(1,n):
        if a in seen or math.gcd(a,n)!=1:
            continue
        j=a
        while j not in seen:
            seen.add(j); j=8*j%n
        perm=[]
        for f in fs:
            image=[0]*n
            for j,v in enumerate(f):
                image[j*a%n]^=v
            perm.append(index[tuple(lattice.p_gcd(image,modulus,FIELD))])
        if len(set(perm))!=len(fs):
            raise ValueError('invalid multiplier permutation')
        actions.append((a,perm))
    return actions


def screen_saved_words(db):
    """Check words from equivalent codes and contained cyclic subcodes before exact search."""
    lengths=[n for n, in db.execute("select distinct n from checks where status in ('unresolved','timeout')")]
    orbit_hits=subcode_hits=0
    for n in lengths:
        witnesses={}
        for g,w in db.execute("""select generator,word from checks where n=? and
                                 status in ('proven','witness') and word!='-'""",(n,)):
            weight=sum(v!='0' for v in w)
            if g not in witnesses or weight<witnesses[g][0]:
                witnesses[g]=(weight,w)
        polynomials={}
        fs=factors_of(n)
        pending=db.execute("""select k,generator,floor,origin from checks where n=?
                              and status in ('unresolved','timeout')""",(n,)).fetchall()
        for index,(k,g,floor,origin) in enumerate(pending):
            if index and index%64==0:
                db.commit()
            c=dict(n=n,k=k,generator=g,floor=floor,origin=origin)
            mask=mask_of(c)
            polynomials[mask]=g
            subword_found=False
            for i,f in enumerate(fs):
                if mask&(1<<i):
                    continue
                submask=mask|(1<<i)
                if submask not in polynomials:
                    polynomials[submask]=digits(lattice.p_mul(packed(g),f,FIELD))
                sub=polynomials[submask]
                if sub in witnesses and witnesses[sub][0]<=floor:
                    weight,word=witnesses[sub]
                    verify_witness(c,word,weight)
                    store(db,c,'witness',weight,word,f'contained cyclic subcode {sub}')
                    if g not in witnesses or weight<witnesses[g][0]:
                        witnesses[g]=(weight,word)
                    subcode_hits+=1
                    subword_found=True
                    break
            if subword_found:
                continue
            for a,perm in multipliers(n):
                m=sum(1<<j for i,j in enumerate(perm) if mask>>i&1)
                if m not in polynomials:
                    polynomials[m]=digits(lattice.poly_from_mask(m,fs,FIELD))
                source=polynomials[m]
                if source not in witnesses or witnesses[source][0]>floor:
                    continue
                weight,w=witnesses[source]
                # The chosen permutation maps the candidate to the stored
                # source, so pull its word back through the inverse map.
                word=''.join(w[a*i%n] for i in range(n))
                verify_witness(c,word,weight)
                store(db,c,'witness',weight,word,f'coordinate multiplier {a}, source {source}')
                if g not in witnesses or weight<witnesses[g][0]:
                    witnesses[g]=(weight,word)
                orbit_hits+=1
                break
        db.commit()
    print(f'Eliminated {orbit_hits} thresholds by coordinate permutation and {subcode_hits} by cyclic inclusion',flush=True)


def align_kernels(n,family,limit):
    # Move certified kernels into the coordinate system of promising parents.
    # Permutations preserve distance and do not themselves count as new cells.
    images={}
    for a,perm in multipliers(n):
        for m,c in family.items():
            key=sum(1<<j for i,j in enumerate(perm) if m>>i&1)
            if key not in images or images[key][0]['d']<c['d']:
                images[key]=(c,a)
    groups=defaultdict(list)
    for m,p in family.items():
        eligible=[h for h,(s,_) in images.items() if h&m==m and 1<=p['k']-s['k']<=7 and s['d']>p['d']]
        groups[p['k']].append((len(eligible),m,eligible))
    fs=factors_of(n)
    for group in groups.values():
        for _,_,eligible in sorted(group,reverse=True)[:limit]:
            for h in eligible:
                s,a=images[h]
                if h in family and family[h]['d']>=s['d']:
                    continue
                g=digits(lattice.poly_from_mask(h,fs,FIELD))
                word='-'
                if s['word']!='-':
                    inv=pow(a,-1,n)
                    word=''.join(s['word'][i*inv%n] for i in range(n))
                    verify_witness(dict(n=n,k=s['k'],generator=g,floor=n),word,sum(v!='0' for v in word))
                family[h]=dict(n=n,k=s['k'],generator=g,d=s['d'],word=word,
                               proof='coordinate multiplier',multiplier=a,original=s)


def tail(message,h,t):
    # Evaluate the remainder in GF(8)[x]/h at up to eight field elements,
    # with the leading coefficient as the ninth (infinite) evaluation.
    rem=lattice.p_mod(message,h,FIELD)
    r=len(h)-1
    rem += [0]*(r-len(rem))
    vals=[]
    for a in range(min(t,8)):
        v=0
        for b in reversed(rem):
            v=FIELD.mul[a][v]^b
        vals.append(v)
    if t>=9:
        vals.append(rem[-1])
    if t==10:
        if r!=3:
            raise ValueError('length-ten tail requires dimension three')
        vals.append(rem[1])
    return vals


def matrix_for(parent,kernels,lengths,intersection):
    g=packed(parent['generator'])
    mat=lattice.gen_matrix_from_poly(g,parent['n'],FIELD)
    quotients=[]
    for kernel in kernels:
        h,remain=lattice.p_divmod(packed(kernel['generator']),g,FIELD)
        if remain!=[0] or len(h)-1!=parent['k']-kernel['k']:
            raise ValueError('cyclic inclusion failed')
        quotients.append(h)
    def appendage(message):
        return [x for h,t in zip(quotients,lengths) for x in tail(message,h,t)]
    for i,row in enumerate(mat):
        row.extend(appendage([0]*i+[1]))
    base_bound=construction_bound(parent,kernels,lengths,intersection)
    best=[]
    best_weight=len(mat[0])+1
    for c in proof_sources(parent,kernels,intersection):
        if not c or c['word']=='-':
            continue
        word=packed(c['word'])
        # Rotating a word in a cyclic input can change its appended tail.
        for _ in range(len(word)):
            message,remain=lattice.p_divmod(word,g,FIELD)
            if remain!=[0]:
                raise ValueError('parent witness outside code')
            candidate=word+appendage(message)
            weight=sum(map(bool,candidate))
            if weight<base_bound:
                raise ValueError('constructed word contradicts root bound')
            if weight<best_weight:
                best,best_weight=candidate,weight
            if weight==base_bound:
                return mat,candidate
            word=word[1:]+word[:1]
    return mat,best


def construction_bound(parent,kernels,lengths,intersection):
    ds=[t-(parent['k']-s['k'])+1 for s,t in zip(kernels,lengths,strict=True)]
    if not ds:
        return parent['d']
    if len(ds)==1:
        return min(parent['d']+ds[0],kernels[0]['d'])
    if len(ds)>2:
        bounds=[]
        for subset,source in intersection['subsets'].items():
            mask=mask_of(parent)
            for i,s in enumerate(kernels):
                if subset&(1<<i):
                    mask |= mask_of(s)
            if mask & mask_of(source)!=mask_of(source):
                raise ValueError('intersection is outside its claimed containing code')
            bounds.append(source['d']+sum(d for i,d in enumerate(ds) if not subset&(1<<i)))
        if set(intersection['subsets'])!=set(range(1<<len(ds))):
            raise ValueError('incomplete membership cases')
        return min(bounds)
    if mask_of(intersection)!=(mask_of(kernels[0])|mask_of(kernels[1])):
        raise ValueError('claimed intersection differs from the generator lcm')
    return min(parent['d']+sum(ds),kernels[0]['d']+ds[1],
               kernels[1]['d']+ds[0],intersection['d'])


def proof_sources(parent,kernels,intersection):
    extra=list(intersection['subsets'].values()) if intersection and 'subsets' in intersection else [intersection]
    return [c for c in (parent,*kernels,*extra) if c]


def triple_pass(db,n,family,baseline,roots,consider,budget,seconds,threads):
    """Verify each of the eight kernel-membership cases for three quotient maps."""
    spent=defaultdict(int)
    cached_uppers={}
    for mask,p in list(family.items()):
        inners=[(m,c) for m,c in family.items() if m&mask==mask and
                1<=p['k']-c['k']<=3 and c['d']>p['d']]
        for triple in itertools.combinations(inners,3):
            ms,cs=zip(*triple)
            if any(a&b in (a,b) for a,b in itertools.combinations(ms,2)):
                continue
            ranks=[p['k']-c['k'] for c in cs]
            masks={0:mask}
            cover={0:p}
            for j in range(1,8):
                m=mask
                for i in range(3):
                    if j&(1<<i):
                        m|=ms[i]
                masks[j]=m
                # Any intermediate supercode gives a valid lower bound for its subcode.
                cover[j]=max((s for h,s in family.items() if h&mask==mask and m&h==h),
                             key=lambda s:s['d'])
            choices=[]
            for lengths in itertools.product(*(tail_lengths(r) for r in ranks)):
                ds=[t-r+1 for t,r in zip(lengths,ranks)]
                extra=[sum(d for i,d in enumerate(ds) if not j&(1<<i)) for j in range(8)]
                key=n+sum(lengths),p['k']
                threshold=max(baseline.get(key,1000),roots[key][0] if key in roots else 0)
                # For singles and the parent use the established threshold.
                best=min(cover[j]['d']+extra[j] for j in (0,1,2,4))
                if best>threshold:
                    choices.append((best-threshold,threshold,best,lengths,extra))
            for _,floor,upper,lengths,extra in sorted(choices,reverse=True):
                key=n+sum(lengths),p['k']
                floor=max(floor,roots[key][0] if key in roots else 0)
                for target in range(upper,floor,-1):
                    for j in (3,5,6,7):
                        m=masks[j]
                        need=target-extra[j]
                        if m in family and family[m]['d']>cover[j]['d']:
                            cover[j]=family[m]
                        if cover[j]['d']>=need:
                            continue
                        if cached_uppers.get(m,n)<need or spent[p['k']]>=budget:
                            break
                        g=digits(lattice.poly_from_mask(m,factors_of(n),FIELD))
                        dim=n+1-len(g)
                        if dim<=0:
                            break
                        old=db.execute("select min(value) from checks where n=? and generator=? and status='witness'",(n,g)).fetchone()[0]
                        if old is not None:
                            cached_uppers[m]=old
                            if old<need:
                                break
                        old=db.execute('select status from checks where n=? and generator=? and floor=?',(n,g,need-1)).fetchone()
                        if old:
                            break
                        c=dict(n=n,k=dim,generator=g,floor=need-1,origin=f'three-tail intersection of masks {ms}, subset {j}')
                        width=min(24,dim,n-dim)
                        spent[p['k']]+=1
                        try:
                            (status,v,w),=native([c],1,1,threads,width,seconds)
                        except subprocess.TimeoutExpired:
                            status,v,w='timeout',0,'-'
                        if status=='proven':
                            (s,weight,word),=native([dict(c,floor=v)],3,16,1)
                            if s=='witness':
                                if weight!=v:
                                    raise ValueError('contradictory interval')
                                w=word
                            family[m]=cover[j]=dict(n=n,k=dim,generator=g,d=v,word=w,proof=proof_method(n,dim,width))
                        elif status=='witness':
                            cached_uppers[m]=v
                        store(db,c,status,v,w,proof_method(n,dim,width))
                        db.commit()
                        if status!='proven':
                            break
                    else:
                        bound=min(cover[j]['d']+extra[j] for j in range(8))
                        consider(p,cs,lengths,bound,dict(subsets=cover.copy()))
                        break


def descend(mat,w,n,k):
    # Each shortening on a pivot loses one dimension. Puncturing fewer than
    # the proved distance then preserves the remaining rank.
    ops=[]
    while len(mat)>k and len(mat[0])>n:
        col=next((j for j in range(len(mat[0])) if (not w or not w[j]) and any(r[j] for r in mat)),None)
        if col is None:
            col=next(j for j in range(len(mat[0])) if any(r[j] for r in mat))
        p=next(i for i,r in enumerate(mat) if r[col])
        pivot=mat[p]; iv=FIELD.inv[pivot[col]]
        new=[]
        for i,r in enumerate(mat):
            if i!=p:
                scale=FIELD.mul[FIELD.mul[r[col]][iv]]
                new.append([v^scale[z] for j,(v,z) in enumerate(zip(r,pivot)) if j!=col])
        mat=new
        w=w[:col]+w[col+1:] if w and not w[col] else []
        ops.append(['shorten',col])
    if len(mat)>k:
        if w and not in_span(w,*rref(mat[:k],FIELD),FIELD):
            # w is independent of these rows. Taking w and k-1 of the rows
            # gives a subcode with the same attaining word as its parent.
            mat=[w]+mat
            ops.append(['prepend_word',digits(w)])
        mat=mat[:k]
        ops.append(['take_first_rows',k])
    while len(mat[0])>n:
        col=next((i for i,x in enumerate(w) if x),len(mat[0])-1)
        mat=[r[:col]+r[col+1:] for r in mat]
        w=w[:col]+w[col+1:] if w else []
        ops.append(['puncture',col])
    while len(mat[0])<n:
        col=next((j for j in range(len(mat[0])) if (not w or not w[j]) and any(r[j] for r in mat)),0)
        mat=[r+[r[col]] for r in mat]
        w=w+[w[col]] if w else []
        ops.append(['duplicate',col])
    return mat,w,ops


def build(db,intersection_tries=0,seconds=30,threads=4,triple_tries=0,aligned=0):
    codes,baseline=bank(db)
    floors=lattice.load_floors(8)
    roots={}
    def consider(p,kernels,lengths,d,intersection=None):
        nk=p['n']+sum(lengths),p['k']
        if nk not in roots or d>roots[nk][0]:
            roots[nk]=(d,p,kernels,lengths,intersection)
    families=defaultdict(dict)
    for c in codes.values():
        if c['word']!='-':
            w=sum(ch!='0' for ch in c['word'])
            verify_witness(dict(c,floor=w),c['word'],w)
            if w<c['d']:
                raise ValueError('word below proved lower bound')
        families[c['n']][mask_of(c)]=c
        consider(c,(),(),c['d'])
    for n,family in families.items():
        if aligned:
            align_kernels(n,family,aligned)
        attempts=defaultdict(int)
        for mask,p in list(family.items()):
            inner=[]
            for other,s in list(family.items()):
                r=p['k']-s['k']
                if other&mask!=mask or not 1<=r<=8 or s['d']<=p['d']:
                    continue
                if r<=3:
                    inner.append((other,s,r))
                for t in tail_lengths(r):
                    consider(p,(s,),(t,),min(s['d'],p['d']+t-r+1))
            for (a,A,r),(b,B,u) in itertools.combinations(inner,2):
                common=a|b
                if common in (a,b):
                    continue
                # Four disjoint cases: the word is in both kernels, just A,
                # just B, or neither. Each nonzero quotient buys a tail.
                opts=[]
                for t in tail_lengths(r):
                    for v in tail_lengths(u):
                        da,dbb=t-r+1,v-u+1
                        bound=min(p['d']+da+dbb,A['d']+dbb,B['d']+da)
                        key=n+t+v,p['k']
                        threshold=max(baseline.get(key,1000),roots[key][0] if key in roots else 0)
                        if bound>threshold:
                            opts.append((t,v,bound,threshold))
                if not opts:
                    continue
                I=family.get(common)
                if intersection_tries and attempts[p['k']]<intersection_tries:
                    g=digits(lattice.poly_from_mask(common,factors_of(n),FIELD))
                    dim=n+1-len(g)
                    target=max(x[2] for x in opts)
                    if dim and (not I or I['d']<target):
                        c=dict(n=n,k=dim,generator=g,floor=target-1,
                               origin=f"intersection of {A['generator']} and {B['generator']}")
                        # Reuse counterexamples as upper bounds when choosing thresholds.
                        old=db.execute("select min(value) from checks where n=? and generator=? and status='witness'",(n,g)).fetchone()[0]
                        if old is not None:
                            target=min(target,old)
                        while (not I or I['d']<target) and any(target>x[3] for x in opts):
                            c['floor']=target-1
                            cached=db.execute('select status from checks where n=? and generator=? and floor=?',(n,g,target-1)).fetchone()
                            if cached or attempts[p['k']]>=intersection_tries:
                                break
                            attempts[p['k']]+=1
                            width=min(dim,24,n-dim)
                            method=proof_method(n,dim,width)
                            try:
                                (st,val,word),=native([c],1,1,threads,width,seconds)
                            except subprocess.TimeoutExpired:
                                st,val,word='timeout',0,'-'
                            if st=='proven':
                                (upper,wgt,wit),=native([dict(c,floor=val)],4,32,1)
                                if upper=='witness':
                                    if wgt!=val:
                                        raise ValueError('contradictory intersection distance')
                                    word=wit
                                I=dict(n=n,k=dim,generator=g,d=val,word=word,proof=method)
                                family[common]=I
                            store(db,c,st,val,word,method)
                            db.commit()
                            if st!='witness':
                                break
                            target=val
                if I:
                    for t,v,bound,_ in opts:
                        consider(p,(A,B),(t,v),min(I['d'],bound),I)
        triple_pass(db,n,family,baseline,roots,consider,triple_tries,seconds,threads)
    best={}
    for (N,K),(d,p,kernels,lengths,I) in roots.items():
        for (n,k),floor in baseline.items():
            if k>K:
                continue
            bound=d-max(0,N-n-(K-k))
            if bound<=floor:
                continue
            # Prefer a direct construction over a derived tie, then fewer edits.
            priority=bound,int(not kernels and (n,k)==(N,K)),-abs(n-N)-abs(k-K)
            if (n,k) not in best or priority>best[n,k][0]:
                best[n,k]=priority,p,kernels,lengths,I
    records=[];proofs={}
    for (n,k),((d,_,_),p,kernels,lengths,I) in sorted(best.items()):
        mat,w=matrix_for(p,kernels,lengths,I)
        mat,w,ops=descend(mat,w,n,k)
        basis,pivots=rref(mat,FIELD)
        if len(basis)!=k or any(len(row)!=n for row in mat):
            raise ValueError('derived generator dimension mismatch')
        wt=sum(map(bool,w)) if w else None
        if w and (wt<d or not in_span(w,basis,pivots,FIELD)):
            raise ValueError('invalid derived witness')
        for c in proof_sources(p,kernels,I):
            proofs[f"{c['n']}/{c['generator']}"]=c
        records.append(dict(n=n,k=k,lower_bound=d,exact=wt==d,published_floor=floors[n,k][0],
                            previous_project_floor=baseline[n,k],parent=p['generator'],parent_length=p['n'],
                            kernels=[s['generator'] for s in kernels],tail_lengths=lengths,
                            intersection=I.get('generator') if I else None,
                            subset_proofs={j:c['generator'] for j,c in I['subsets'].items()} if I and 'subsets' in I else {},
                            operations=ops,
                            rows=list(map(digits,mat)),word=digits(w) or None,word_weight=wt))
    path=ROOT/'gf8_campaign_constructions.json'
    # A partial pass, or adding new witnesses, must not remove an existing
    # team result from the live dashboard. Serialize catalog publication
    # against other campaign processes using the existing SQLite checkpoint.
    db.execute('begin immediate')
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        by_cell={(r['n'],r['k']):r for r in records}
        for r in old['cells']:
            key=r['n'],r['k']
            cur=by_cell.get(key)
            if cur is None or (r['lower_bound'],r['exact'])>(cur['lower_bound'],cur['exact']):
                by_cell[key]=r
        records=[by_cell[key] for key in sorted(by_cell)]
        for key,c in old['proofs'].items():
            cur=proofs.get(key)
            if cur is None or (c['d'],c['word']!='-')>(cur['d'],cur['word']!='-'):
                proofs[key]=c
        needed={f"{r['parent_length']}/{g}" for r in records for g in
                (r['parent'],*r['kernels'],r['intersection'],*r.get('subset_proofs',{}).values()) if g}
        proofs={key:proofs[key] for key in sorted(needed)}
    publish(path,dict(field='GF(2)[z]/(z^3+z+1)',proofs=proofs,cells=records))
    # The running dashboard and project floor loaders already read this bank
    # format. Keep a reference to the richer derivation in every row.
    dashboard=[]
    for c in records:
        tails=c['tail_lengths']
        method={0:'cyclic',1:'Construction X',2:'Construction XX'}.get(len(tails),'three quotient tails')
        ops=[op if op[0]!='prepend_word' else ['retain known word'] for op in c['operations']]
        dashboard.append(dict(q=8,n=c['n'],k=c['k'],d=c['lower_bound'],prev_live=c['published_floor'],
                              distance_exact=c['exact'],A_d=None,rows=c['rows'],proof_file=path.name,
                              attaining_word=c['word'] if c['exact'] else None,
                              cert_label='EXACT PROOF (no Magma)' if c['exact'] else 'PROVED LOWER BOUND (no Magma)',
                              provenance=f"Team GF(8) search · {method}, parent length {c['parent_length']}, tails {tails}, operations {ops}"))
    publish(ROOT/'records_phase3_campaign_gf8.json',dashboard)
    db.commit()
    print('additional cells',len(records),'with attaining words',sum(r['exact'] for r in records),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-words','--orbit-screen',action='store_true',help='check saved words from equivalent codes and contained cyclic subcodes')
    parser.add_argument('--kernel-tries',type=int,default=0)
    parser.add_argument('--intersection-tries',type=int,default=0,help='proof attempts per parent dimension')
    parser.add_argument('--parent-tries',type=int,default=0,help='exact supercode attempts per dimension')
    parser.add_argument('--from-cell',nargs=3,type=int,metavar=('N','K','D'),help='restrict parent searches to kernels of this length and dimension with distance at least D')
    parser.add_argument('--triple-tries',type=int,default=0,help='three-tail intersection proof attempts per dimension')
    parser.add_argument('--sibling-tries',type=int,default=0,help='extra exact subcode attempts per length and dimension')
    parser.add_argument('--align',type=int,default=1,help='parents per dimension to pair with coordinate-permuted kernels')
    parser.add_argument('--seconds',type=int,default=30)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    with connect() as db:
        if args.reuse_words:
            screen_saved_words(db)
        if args.kernel_tries:
            kernel_search(db,args.kernel_tries,args.seconds,args.threads)
        if args.parent_tries:
            extend_parents(db,args.parent_tries,args.seconds,args.threads,args.from_cell)
        if args.sibling_tries:
            deepen_families(db,args.sibling_tries,args.seconds,args.threads)
        build(db,args.intersection_tries,args.seconds,args.threads,args.triple_tries,args.align)
