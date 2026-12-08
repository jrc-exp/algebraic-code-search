"""Certify partial-circle witnesses, single-column extensions and elementary descendants."""
import argparse
import json
from pathlib import Path

from audit import HERE,enumerate_words,single_column
from inversion_cells import certify


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checker",required=True,type=Path)
    cli.add_argument("--campaign",choices=["partial","neighborhood","domains"],default="partial")
    cli.add_argument("sources",nargs="+")
    args=cli.parse_args()
    seeds=[]
    seen=set()
    for source in args.sources:
        for i,c in enumerate(json.loads((HERE/source).read_text())["cells"]):
            rows=[int(s[::-1],2) for s in c["rows"]]
            n,k,d=c["n"],c["k"],c["d"]
            appended=[]
            while (n,tuple(rows)) not in seen:
                seen.add((n,tuple(rows)))
                data,minimum=enumerate_words(rows,n)
                assert data["d"]==d
                recipe=dict(source=source,index=i,appended=list(appended))
                seeds.append((n,k,d,rows,recipe))
                if d%2:
                    parity=[w | ((w.bit_count()%2)<<n) for w in rows]
                    seeds.append((n+1,k,d+1,parity,dict(recipe,parity=True)))
                column=single_column(minimum,k)
                if column is None:
                    break
                rows=[w | (((column>>j)&1)<<n) for j,w in enumerate(rows)]
                appended.append(column)
                n+=1
                d+=1
    earlier=["matrices.json","extensions.json","inversion_cells.json"]
    if args.campaign in ("neighborhood","domains"):
        earlier.append("partial_cells.json")
    if args.campaign=="domains":
        earlier.append("neighborhood_cells.json")
    certify(seeds,args.checker,earlier,f"{args.campaign}_cells.json")


if __name__=="__main__":
    main()
