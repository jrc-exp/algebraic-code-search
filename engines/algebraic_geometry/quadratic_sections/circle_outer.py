"""Select an arbitrary binary linear code of constant signs on the retained norm circles."""
import argparse
from array import array
import hashlib
import json
from math import gcd
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from audit import HERE, ROOT, enumerate_words
from compare import consequences
from extend import solve, space
from run import EXP, combine, domains, generator


def thresholds(h=17, shifted=False):
    grassl = {tuple(map(int,k.split(","))):v for k,v in json.loads(
        (ROOT / "codetables_gf2.json").read_text()).items()}
    local = [tuple(map(int, line.split()[1:])) for line in
             (ROOT/"external_floors_2026.txt").read_text().splitlines() if line.startswith("GF2 ")]
    for name in (("matrices.json", "extensions.json") if h==17 and not shifted else
                 ("matrices.json", "extensions.json", "inversion_cells.json")):
        for c in json.loads((HERE/name).read_text())["cells"]:
            local.append((c["n"],c["k"],c["d"]))
    for c in json.loads((ROOT/"results/tier1_magma_independent.json").read_text()):
        if c["q"]==2:
            local.append((c["n"],c["k"],c["d"]))
    goals = {}
    for b in range((128+h-1)//h,255//h+1):
        n = h*b
        goals[b] = {}
        for r in range(b+1):
            k = 16+r
            floor = max(grassl[n,k][0],consequences(local,n,k))
            if not r or grassl[b,r][1]*h > floor:
                goals[b][r] = floor+1
    return goals


def core_rows(e,pole=0):
    rows=generator((e,),False)
    if pole:
        # Extend the monomial to zero by f(0)=0 and translate only its input.
        rows[8:]=[sum(((w>>(x^pole))&1)<<x for x in range(256)) for w in rows[8:]]
    return rows


def translate_tables(e, cost_solver, masks, circles, cutoffs, pole=0):
    rows = core_rows(e,pole)
    index=len(circles)
    h=255//index
    first = [combine(rows[:8],u) for u in ([0,*EXP] if pole else [0,*EXP[:index]])]
    second = [combine(rows[8:],a) for a in range(256)]
    # For u=0 the multiplicative subgroup acting on a has size h/gcd(e,h).
    zero_linear = EXP if pole else EXP[:index*gcd(e,h)]
    words = [a ^ b for a in first[1:] for b in second] + [second[a] for a in zero_linear]
    weights = bytes((w & h).bit_count() for w in words for h in circles)
    return cost_tables_from_weights(cost_solver, masks, h, cutoffs, weights)


def cost_tables_from_weights(cost_solver, masks, h, cutoffs, weights):
    index = 255 // h
    assert len(weights) % index == 0
    with TemporaryDirectory() as tmp:
        src, dst = (Path(tmp)/f for f in ("words.bin","costs.bin"))
        fmt="<II" if index>16 else "<HH"
        requests = b"".join(struct.pack(fmt,mask,cutoffs[mask.bit_count()]) for mask in masks)
        src.write_bytes(struct.pack("<II",len(weights)//index,len(masks))+weights+requests)
        subprocess.run([str(cost_solver),str(src),str(dst),str(h)],check=True)
        return dst.read_bytes()


def run_exponent(e, cost_solver, kernel_solver, goals, masks, circles, pole=0):
    h=255//len(circles)
    tables = translate_tables(e,cost_solver,masks,circles,{b:min(g.values()) for b,g in goals.items()},pole)
    offset = 0
    jobs, info, found = [], [], []
    def flush():
        if not jobs:
            return
        for (mask, r, target, table), basis in zip(info,solve(kernel_solver,jobs),strict=True):
            if basis is not None:
                distance = min(table[s] for s in space(basis))
                assert distance >= target
                found.append(dict(mask=mask,r=r,d=distance,target=target,basis=basis))
        jobs.clear()
        info.clear()
    for mask in masks:
        b = mask.bit_count()
        size, = struct.unpack_from("<I",tables,offset)
        offset += 4
        table = array("H")
        table.frombytes(tables[offset:offset+2*size])
        offset += 2*size
        if size == 1:
            assert table[0] < min(goals[b].values())
            continue
        assert size == 1<<b
        if not pole and h==17 and mask==15855 and e in (3,9):
            norm_rows=generator((),True)[8:]
            points=[EXP[j] for j in range(15) if mask>>j&1]
            signs=[sum((w>>p&1)<<i for i,p in enumerate(points)) for w in norm_rows]
            assert min(table[s] for s in space(signs)) == 82
        for r, target in goals[b].items():
            if table[0] < target:
                continue
            if r==0:
                found.append(dict(mask=mask,r=0,d=table[0],target=target,basis=[]))
                continue
            forbidden = {s for s in range(1,size) if table[s] < target}
            if size-len(forbidden) < 1<<r:
                continue
            info.append((mask,r,target,table))
            jobs.append((b,r,forbidden))
            if len(jobs)==24:
                flush()
    flush()
    assert offset==len(tables)
    cells = {}
    for hit in found:
        n,k = h*hit["mask"].bit_count(),16+hit["r"]
        current = cells.get((n,k))
        if current is None or hit["d"] > current["d"]:
            cells[n,k] = hit
    matrices = []
    rows = core_rows(e,pole)
    for (n,k), hit in sorted(cells.items()):
        kept=[h for j,h in enumerate(circles) if hit["mask"]>>j&1]
        domain=combine(kept,(1<<len(kept))-1)
        points=[x for x in range(1,256) if domain>>x&1]
        generator_rows=rows+[combine(kept,v) for v in hit["basis"]]
        packed=[sum(((w>>x)&1)<<i for i,x in enumerate(points)) for w in generator_rows]
        result,_=enumerate_words(packed,n)
        assert (result["k"],result["d"]) == (k,hit["d"])
        matrices.append(dict(**result, mask=hit["mask"], sign_basis=hit["basis"], floor=hit["target"]-1))
    report = dict(power=e,domains=len(masks),tables_sha256=hashlib.sha256(tables).hexdigest(),
                  hits=found,cells=matrices)
    prefix="outer" if h==17 else f"outer_h{h}"
    if pole:
        prefix+="_shifted"
        report["pole"]=pole
    census_path = HERE/f"{prefix}_census.json"
    census = json.loads(census_path.read_text()) if census_path.exists() else {}
    key=f"{e}@{pole}" if pole else str(e)
    census[key] = dict(power=e,domains=len(masks),tables_sha256=report["tables_sha256"],
                          hit_count=len(found))
    census_path.write_text(json.dumps(dict(sorted(census.items(),key=lambda item:tuple(map(int,item[0].split("@"))))),indent=1)+"\n")
    if found:
        (HERE/f"{prefix}_{key}.json").write_text(json.dumps(report,indent=1)+"\n")
    print("power",e,"domains",len(masks),"hits",len(found),
          "cells",[(c["n"],c["k"],c["d"]) for c in matrices],flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cost-solver",required=True,type=Path)
    cli.add_argument("--kernel-solver",required=True,type=Path)
    cli.add_argument("--subgroup",type=int,choices=(15,17),default=17)
    cli.add_argument("--poles",type=int,nargs="+",help="nonzero input shifts in polynomial-basis encoding")
    cli.add_argument("powers",nargs="+",type=int)
    args=cli.parse_args()
    goals=thresholds(args.subgroup,bool(args.poles))
    masks=[m for m,o,_,_ in domains(args.subgroup) if o==0]
    index=255//args.subgroup
    circles=[sum(1<<EXP[i] for i in range(j,255,index)) for j in range(index)]
    for e in args.powers:
        assert 1<e<255 and e%17
        for pole in args.poles or [0]:
            assert 0<=pole<=255
            run_exponent(e,args.cost_solver.resolve(),args.kernel_solver.resolve(),goals,masks,circles,pole)


if __name__=="__main__":
    main()
