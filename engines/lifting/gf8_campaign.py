"""Reproducible cyclic GF(8) search. See CODEX.md for the run and proof recipes."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess

import phase3_duplichan_lattice as lattice
from check_phase3_gf8 import ROOT, verify_witness

FIELD = lattice.GF(8)
CHECKER = Path(os.environ.get('GF8_CHECKER', ROOT / 'verify_gf8_cyclic.exe')).resolve()
DB = ROOT / 'gf8_campaign.sqlite'


def initial_bank():
    previous = json.loads((ROOT / 'gf8_length73_verified.json').read_text())
    parents = {r['generator']: r for r in previous.values() if r['status'] == 'proven'}
    for r in json.loads((ROOT / 'gf8_73_neighbor_pilot.json').read_text()).values():
        parents[r['generator']] = r
    baseline = {nk: f[2] for nk, f in lattice.load_floors(8).items()}
    for name in ROOT.glob('records*gf8*.json'):
        if name.name == 'records_phase3_campaign_gf8.json':
            continue
        for r in json.loads(name.read_text(encoding='utf-8-sig')):
            if not isinstance(r, dict) or 'd' not in r or r.get('d_is_isd_est'):
                continue
            nk = r['n'], r['k']
            baseline[nk] = max(baseline.get(nk, 0), r['d'])
    for r in json.loads((ROOT / 'gf8_neighbor_constructions.json').read_text())['cells'].values():
        nk = r['n'], r['k']
        baseline[nk] = max(baseline[nk], r['distance'])
    for r in parents.values():
        nk = r['n'], r['k']
        baseline[nk] = max(baseline[nk], r['lower_bound'])
    # Keep credit and run thresholds stable when Agy imports a new matrix
    # into the dashboard. A different campaign can start a fresh database.
    with connect() as db:
        db.execute('create table if not exists inputs (name text primary key, data text)')
        snapshot=json.dumps([[n,k,d] for (n,k),d in sorted(baseline.items())])
        db.execute('insert or ignore into inputs values(?,?)',('baseline',snapshot))
        saved=db.execute("select data from inputs where name='baseline'").fetchone()[0]
    return parents, {(n,k):d for n,k,d in json.loads(saved)}


def seeds(factors, k, count, rng):
    # Sample ranks in the combinatorial family directly. A rejection sampler
    # would almost never reach some of the rare attainable dimensions.
    degrees = [len(f)-1 for f in factors]
    @lru_cache(None)
    def ways(i, left):
        if left < 0:
            return 0
        if i == len(degrees):
            return int(left == 0)
        return ways(i+1, left) + ways(i+1, left-degrees[i])
    size = ways(0, k)
    for rank in rng.sample(range(size), min(size, count)):
        left, mask = k, (1 << len(degrees))-1
        for i, degree in enumerate(degrees):
            stay = ways(i+1, left)
            if rank >= stay:
                rank -= stay
                mask ^= 1 << i
                left -= degree
        yield mask


def proof_method(n,k,width):
    return 'fable_cyclic_check2 T=3' if n-k>64 else f'prefix={width}'


def long_threshold(c,threads,timeout):
    n,k,f=c['n'],c['k'],c['floor']
    run=subprocess.run([str(ROOT/'fable_cyclic_check2.exe'),str(n),str(f),c['generator'],str(threads),'3'],
                       capture_output=True,text=True,check=True,timeout=timeout,
                       creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    lines=run.stdout.splitlines()
    if len(lines)!=2 or not lines[0].startswith(f'n={n} k={k} F={f} T=3 '):
        raise ValueError(f'unexpected long-code checker output: {run.stdout}')
    if lines[1]==f'RESULT: no word of weight <= {f}, so d >= {f+1}':
        return 'proven',f+1,'-'
    hit=re.fullmatch(r'word weight=(\d+) ([0-7]+)',lines[1])
    if not hit:
        raise ValueError(lines[1])
    weight,word=int(hit[1]),hit[2]
    verify_witness(c,word,weight)
    return 'witness',weight,word


def native(cases, depth, rounds, threads, width=0, timeout=None):
    if width and any(c['n']-c['k']>64 for c in cases):
        return [long_threshold(c,threads,timeout) if c['n']-c['k']>64 else
                native([c],depth,rounds,threads,width,timeout)[0] for c in cases]
    command = [str(CHECKER), str(depth), str(rounds), str(threads), 'auto']
    if width:
        command.append(str(width))
    data = ''.join(f"{i} {c['n']} {c['floor']} {c['generator']}\n" for i,c in enumerate(cases))
    p = subprocess.run(command, input=data, text=True, capture_output=True, timeout=timeout,
                       creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
    if p.returncode:
        raise RuntimeError(p.stderr)
    out = []
    for i,(c,line) in enumerate(zip(cases, p.stdout.splitlines(), strict=True)):
        tag,status,raw,word = line.split()
        v = int(raw)
        if int(tag) != i or status not in ('proven','witness','unresolved'):
            raise ValueError(line)
        if status == 'witness':
            verify_witness(c, word, v)
        elif status == 'proven' and v != c['floor']+1:
            raise ValueError(line)
        out.append((status,v,word))
    return out


def connect():
    db = sqlite3.connect(DB, timeout=30)
    db.execute('''create table if not exists checks
        (n integer,k integer,generator text,floor integer,origin text,
         status text,value integer,word text,method text,
         primary key(n,generator,floor))''')
    return db


def store(db,c,status,val,word,method):
    db.execute('''insert into checks values(?,?,?,?,?,?,?,?,?) on conflict(n,generator,floor) do update set
               status=excluded.status,value=excluded.value,word=excluded.word,method=excluded.method
               where checks.status not in ('proven','witness')''',
               (c['n'],c['k'],c['generator'],c['floor'],c['origin'],status,val,word,method))


def screen(db,cases):
    for start in range(0,len(cases),128):
        batch = cases[start:start+128]
        for c,(status,v,w) in zip(batch,native(batch,3,4,1)):
            store(db,c,status,v,w,'depth=3 rounds=4')
        db.commit()


def triage(db,args,baseline):
    winners=set(db.execute("select n,k,floor from checks where status='proven'"))
    cases=[]
    for n,k,g,f,origin in db.execute("select n,k,generator,floor,origin from checks where status='unresolved' and method='depth=3 rounds=4'"):
        if n in args.lengths and args.kmin<=k<=args.kmax and f>=baseline[n,k] and (n,k,f) not in winners:
            cases.append(dict(n=n,k=k,generator=g,floor=f,origin=origin))
    for i in range(0,len(cases),32):
        part=cases[i:i+32]
        for c,(s,v,w) in zip(part,native(part,3,64,1)):
            store(db,c,s,v,w,'depth=3 rounds=64')
        db.commit()
    print('deep-screened',len(cases),flush=True)


def plan(db,n,args,parents,baseline,floors):
    factors = lattice.factor_xn_minus_lam(n,1,FIELD)
    rng = random.Random(args.seed+n*1009)
    perms=lattice.multiplier_perms(n,1,factors,FIELD) if args.orbit_limit else None
    neighbors = defaultdict(dict)
    parent_dims={g:c['k'] for g,c in parents.items() if c['n']==n}
    parent_dims.update(db.execute("select generator,k from checks where n=? and status='proven'",(n,)))
    if parent_dims:
        for g in sorted(parent_dims):
            poly = list(map(int,g))
            mask = sum(1<<i for i,f in enumerate(factors) if lattice.p_mod(poly,f,FIELD)==[0])
            for i,f in enumerate(factors):
                other = mask ^ (1<<i)
                d = len(f)-1
                dim = parent_dims[g] + (d if mask & (1<<i) else -d)
                neighbors[dim].setdefault(other, f'neighbor of {g}; factor {i}')
    cached = set(db.execute('select generator,floor from checks where n=?',(n,)))
    for k in range(args.kmin,min(args.kmax,n-1)+1):
        nk=n,k
        if nk not in floors or baseline[nk]>=floors[nk][1]:
            continue
        choices = list(neighbors[k]); rng.shuffle(choices)
        selected = {m:neighbors[k][m] for m in choices[:args.neighbors]}
        if perms is not None:
            masks=lattice.enumerate_target_masks(factors,perms,n,k,k,limit=args.orbit_limit).get(k,[])
            for m in masks:
                selected.setdefault(m,f'multiplier orbit representative mask={hex(m)}')
            print(f'[{n},{k}] selected {len(masks)} multiplier orbits',flush=True)
        else:
            for m in seeds(factors,k,args.samples,rng):
                selected.setdefault(m,f'factor sample seed={args.seed} mask={hex(m)}')
        batch=[]
        for m,origin in selected.items():
            g=''.join(map(str,lattice.poly_from_mask(m,factors,FIELD)))
            if (g,baseline[nk]) in cached:
                continue
            batch.append(dict(n=n,k=k,floor=baseline[nk],generator=g,origin=origin))
        screen(db,batch)


def certify(db,args,baseline):
    rows = db.execute("""select n,k,generator,floor,origin,status from checks
                       where status in ('unresolved','timeout') order by k,n,generator""").fetchall()
    attempted=Counter()
    wins={(n,k,f) for n,k,f in db.execute("select n,k,floor from checks where status='proven'")}
    for n,k,g,f,origin,old in rows:
        if n not in args.lengths or not args.kmin<=k<=args.kmax:
            continue
        key=n,k,f
        if f<baseline[n,k] or key in wins or attempted[key]>=args.proofs or (old=='timeout' and not args.retry):
            continue
        c=dict(n=n,k=k,generator=g,floor=f,origin=origin)
        (status,v,w),=native([c],4,16,1)
        method='depth=4 rounds=16'
        if status=='unresolved':
            attempted[key]+=1
            width=min(k,args.width,n-k)
            method=proof_method(n,k,width)
            try:
                (status,v,w),=native([c],1,1,args.threads,width,args.seconds)
            except subprocess.TimeoutExpired:
                store(db,c,'timeout',v,'-',method)
                db.commit()
                continue
        if status=='proven':
            wins.add(key)
            upper=dict(c,floor=v)
            (s,weight,word),=native([upper],4,32,1)
            if s=='witness':
                if weight!=v:
                    raise ValueError('contradictory bounds')
                w=word
            print(f'[{n},{k}] lower bound {v}, attaining word {w!="-"}',flush=True)
        store(db,c,status,v,w,method)
        db.commit()


def tighten(db,args,baseline):
    """Try for the exact distance of a winning code whose lower bound is known."""
    rows=db.execute("""select n,k,generator,max(value) from checks where status='proven'
                       group by n,k,generator""").fetchall()
    for n,k,g,d in rows:
        if n not in args.lengths or not args.kmin<=k<=args.kmax or d<=baseline[n,k]:
            continue
        word=db.execute("select word from checks where n=? and generator=? and floor=?",
                        (n,g,d-1)).fetchone()[0]
        if word!='-' and sum(v!='0' for v in word)==d:
            continue
        c=dict(n=n,k=k,generator=g,floor=d,origin='tightening a proved direct bound')
        (status,v,w),=native([c],4,128,1)
        method='depth=4 rounds=128'
        if status=='unresolved':
            width=min(args.width,n-k,k)
            method=proof_method(n,k,width)
            try:
                (status,v,w),=native([c],1,1,args.threads,width,args.seconds)
            except subprocess.TimeoutExpired:
                status='timeout'
        if status=='witness':
            if v!=d:
                raise ValueError('attaining word below proved bound')
            db.execute("update checks set word=? where n=? and generator=? and floor=? and status='proven'",
                       (w,n,g,d-1))
        elif status=='proven':
            (u,weight,word),=native([dict(c,floor=v)],4,32,1)
            if u=='witness' and weight==v:
                w=word
        store(db,c,status,v,w,method)
        db.commit()
        print(f'tighten [{n},{k}] threshold {d}: {status} {v}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lengths',type=int,nargs='+',default=list(range(31,96,2)))
    p.add_argument('--kmin',type=int,default=9)
    p.add_argument('--kmax',type=int,default=30)
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--neighbors',type=int,default=160)
    p.add_argument('--orbit-limit',type=int,default=0,help='screen up to this many multiplier orbit representatives per dimension instead of random factor samples')
    p.add_argument('--seed',type=int,default=20261206)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--width',type=int,choices=range(1,32),default=24,help='maximum exact prefix width')
    p.add_argument('--seconds',type=int,default=45,help='exact search budget per candidate')
    p.add_argument('--proofs',type=int,default=2,help='exact attempts per cell per invocation')
    p.add_argument('--retry',action='store_true',help='retry saved timeouts')
    p.add_argument('--tighten',action='store_true',help='also try one higher exact threshold on direct winners lacking an attaining word')
    p.add_argument('--triage',action='store_true',help='screen every outstanding fresh-cell candidate on additional information sets')
    args=p.parse_args()
    if any(n<3 or n>127 or n%2==0 for n in args.lengths):
        p.error('choose odd lengths from 3 through 127')
    if min(args.samples,args.threads,args.seconds,args.kmin)<1 or args.kmax<args.kmin or min(args.proofs,args.neighbors,args.orbit_limit)<0:
        p.error('invalid search range or budget')
    parents,baseline=initial_bank()
    floors=lattice.load_floors(8)
    with connect() as db:
        for n in dict.fromkeys(args.lengths):
            plan(db,n,args,parents,baseline,floors)
            print('screened',n,flush=True)
        if args.triage:
            triage(db,args,baseline)
        certify(db,args,baseline)
        if args.tighten:
            tighten(db,args,baseline)
        print(list(db.execute('select status,count(*) from checks group by status')),flush=True)


if __name__=='__main__':
    main()
