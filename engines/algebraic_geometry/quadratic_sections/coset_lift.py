"""Try one additional monomial trace, arbitrary circle signs, and arbitrary tail bits."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audit import HERE,enumerate_words
from compare import consequences
from cyclic_constituents import new_floors
from extend import space
from inversion_cells import parent_variants
from run import EXP,combine,generator


def bytes_for(words,groups):
    rows=[]
    for w in words:
        for circle in groups:
            rows.append(sum(((w>>x)&1)<<j for j,x in enumerate(circle)))
    return struct.pack(f"<{len(rows)}I",*rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--powers",nargs="+",type=int)
    args=cli.parse_args()
    exponents=args.powers or [e for e in range(2,127) if e==min((e<<j)%255 for j in range(8))
                              and len({(e<<j)%255 for j in range(8)})==8]
    assert all(e%17 and e!=127 for e in exponents)
    grassl,local=new_floors()
    core=generator((127,),False)
    functions=[0]
    recipes=[(0,0)]
    for e in exponents:
        rows=generator((e,),False)[8:]
        for coef in EXP[:15]:
            functions.append(combine(rows,coef))
            recipes.append((e,coef))
    parents=json.loads((HERE/"outer_127.json").read_text())["cells"]
    summaries,verified,hashes,peaks=[],{},{},{}
    for mask in sorted({p["mask"] for p in parents}):
        groups=[[EXP[i] for i in range(j,255,15)] for j in range(15) if mask>>j&1]
        b=len(groups)
        n0=17*b
        points=sorted(x for group in groups for x in group)
        with TemporaryDirectory() as tmp:
            src,dst=Path(tmp)/"rows.bin",Path(tmp)/"costs.bin"
            src.write_bytes(struct.pack("<III",b,17,len(functions))+bytes_for(core+functions,groups))
            subprocess.run([str(args.solver.resolve()),str(src),str(dst)],check=True)
            raw=dst.read_bytes()
        hashes[mask]=hashlib.sha256(raw).hexdigest()
        costs=np.frombuffer(raw,dtype=np.uint8).reshape(len(functions),1<<b)
        peaks[mask]=[int(x) for x in costs.max(axis=1)]
        assert costs[0,0]==0
        # Check isolated table entries by direct packed-word enumeration, including
        # the untranslated core zero word and a nonconstant monomial offset.
        cols=[sum(1<<x for x in group) for group in groups]
        domain=combine(cols,(1<<b)-1)
        core_words=space([r&domain for r in core])
        for i,s in ((0,1),(1,3),(len(functions)-1,(1<<b)-1)):
            coset=(functions[i]&domain)^combine(cols,s)
            assert costs[i,s]==min((w^coset).bit_count() for w in core_words)
        for p in parents:
            if p["mask"]!=mask:
                continue
            signs=space(p["sign_basis"])
            qs=np.array([q for q in range(1<<b) if q==min(q^s for s in signs)])
            orbit_costs=costs[:,np.bitwise_xor(qs[:,None],signs)]
            assert [int(costs[0,s]) for s in signs[1:]]==next(parent_variants(p))[4]["coset_distances"][1:]
            for n,k,d,matrix,recipe in parent_variants(p):
                goal=1+max(grassl[n,k+1][0],consequences(local,n,k+1))
                if goal>d:
                    continue
                tail_bits=n-n0
                assert all(w>>n0==0 for w in matrix[:16])
                sign_tails=space([w>>n0 for w in matrix[16:]])
                best=-1
                winner=None
                for v in range(1<<tail_bits):
                    weights=np.array([(s^v).bit_count() for s in sign_tails],dtype=np.uint8)
                    ds=np.min(orbit_costs+weights,axis=2)
                    loc=np.unravel_index(ds.argmax(),ds.shape)
                    score=min(int(ds[loc]),d)
                    if score>best:
                        best=score
                        winner=int(loc[0]),int(qs[loc[1]]),v
                    if best==d:
                        break
                index,q,v=winner
                summaries.append(dict(n=n,k=k+1,target=goal,best=best,mask=mask,parent_recipe=recipe,
                                      extra=recipes[index],signs=q,tail=v))
                if best<goal or ((n,k+1) in verified and verified[n,k+1]["d"]>=best):
                    continue
                new=functions[index]^combine(cols,q)
                row=sum(((new>>x)&1)<<j for j,x in enumerate(points)) | (v<<n0)
                cell,_=enumerate_words(matrix+[row],n)
                assert cell["d"]==best and cell["k"]==k+1
                verified[n,k+1]=dict(**cell,recipe=summaries[-1])
    report=dict(exponents=exponents,functions=len(functions),table_hashes=hashes,peak_distances=peaks,
                trials=summaries,cells=list(verified.values()))
    tag="_".join(map(str,exponents)) if args.powers else "all"
    (HERE/f"coset_lift_{tag}.json").write_text(json.dumps(report,indent=1)+"\n")
    print("lift cells",[(c["n"],c["k"],c["d"]) for c in verified.values()],flush=True)


if __name__=="__main__":
    main()
