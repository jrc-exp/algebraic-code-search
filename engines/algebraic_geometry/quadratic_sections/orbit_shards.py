"""Enumerate wide orbit sign spaces in disjoint shards, retaining restartable results."""
import argparse
import json
from pathlib import Path

from audit import HERE, enumerate_words
from compare import consequences
from domain_bank import baseline, rebuild
from orbit_cosets import control,native,partitions


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--mask",type=int,required=True)
    cli.add_argument("--power",type=int,required=True)
    cli.add_argument("--orbits",type=int,default=34)
    cli.add_argument("--bits",type=int,default=8)
    cli.add_argument("--cap",type=int,default=26)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--stop",type=int,default=None)
    args=cli.parse_args()
    stop=args.stop if args.stop is not None else 1<<args.bits
    assert 0<=args.start<stop<=1<<args.bits
    exe=args.solver.resolve()
    control(exe)
    n,rows=rebuild(args.power,args.mask,[])
    core,_=enumerate_words(rows,n)
    _,previous=baseline()
    new=[(c["n"],c["k"],c["d"]) for c in json.loads((HERE/"domains_cells.json").read_text())["cells"]]
    def floor(nn):
        return max(previous(nn,17),consequences(new,nn,17))
    goals=[]
    for t in range(13):
        for parity in (False,True):
            bound=floor(n+t+int(parity))
            need=bound+1-int(parity and bound%2)
            if need<=core["d"]:
                goals.append(need-t)
    target=max(1,min(goals))
    catalog=list(partitions(args.orbits,args.orbits,args.mask))
    assert catalog
    widths=native(exe,rows,[(o,target,1) for _,o in catalog])
    catalog=[(recipe,o,r[0]) for (recipe,o),r in zip(catalog,widths,strict=True)
             if args.bits<=r[0]<=args.bits+args.cap]
    assert catalog
    name=f"orbit_shards_{args.mask}_{args.power}_{args.orbits}_{args.bits}_{args.cap}_{args.start}_{stop}.json"
    path=HERE/name
    report=json.loads(path.read_text()) if path.exists() else dict(
        mask=args.mask,power=args.power,orbits=args.orbits,bits=args.bits,cap=args.cap,
        start=args.start,stop=stop,target=target,partitions=[dict(**r,free=f) for r,_,f in catalog],shards=[],cells=[])
    assert report["target"]==target and report["partitions"]==[dict(**r,free=f) for r,_,f in catalog]
    assert [r["index"] for r in report["shards"]]==list(range(args.start,args.start+len(report["shards"])))
    best={c["n"]:c for c in report["cells"]}
    for i in range(args.start+len(report["shards"]),stop):
        answers=native(exe,rows,[(o,target,args.cap) for _,o,_ in catalog],(args.bits,i))
        counts=[]
        for (recipe,o,expected),(free,checks,d,remaining,found,center) in zip(catalog,answers,strict=True):
            assert expected==free and d==core["d"]
            counts.append([checks,remaining,found])
            if not found:
                continue
            cert,_=enumerate_words([*rows,center],n)
            assert cert["d"]>=target
            for t in range(d-cert["d"]+1):
                aug=[*rows,center | (((1<<t)-1)<<n)]
                for parity in (False,True):
                    nn=n+t+int(parity)
                    matrix=[v|((v.bit_count()%2)<<(n+t)) for v in aug] if parity else aug
                    result,_=enumerate_words(matrix,nn)
                    if result["d"]>floor(nn) and (nn not in best or best[nn]["d"]<result["d"]):
                        best[nn]=dict(**result,floor=floor(nn),recipe=dict(**recipe,center=hex(center),
                                          mask=args.mask,power=args.power,shard=i,tail=t,parity=parity))
        report["shards"].append(dict(index=i,counts=counts))
        report["cells"]=[best[nn] for nn in sorted(best)]
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=1)+"\n")
        tmp.replace(path)
    print(name,len(report["shards"]),[(n,c["d"]) for n,c in best.items()],flush=True)


if __name__=="__main__":
    main()
