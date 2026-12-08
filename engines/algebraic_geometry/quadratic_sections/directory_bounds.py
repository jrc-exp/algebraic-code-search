"""Cache the parameter listings and propagate their shortening and puncturing bounds."""
import argparse
import json
import re
import time

from audit import HERE
from compare import page


def possible(n,k,d):
    """The Singleton bound applies to every nonzero linear code."""
    return 1<=k<=n and 1<=d<=n-k+1


def collect(q):
    url=f"http://databases.cs.hkr.se/qtcodes/searchqc2.php?q={q}&n=&k=&p=&m=&author="
    raw=page(url)
    word="binary" if q==2 else f"{q}-ary"
    items=[list(map(int,m)) for m in re.findall(rf"code\s+(\d+)\s+{word}\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",raw,re.I)]
    assert len(items)==int(re.search(r"(\d+) matches",raw)[1])
    data=dict(field=q,url=url,listings=items)
    tmp=HERE/f"directory_bounds_{q}.tmp"
    tmp.write_text(json.dumps(data,separators=(",",":"))+"\n")
    tmp.replace(HERE/f"directory_bounds_{q}.json")
    print(q,len(items),flush=True)


def apply_directory(q,table):
    path=HERE/f"directory_bounds_{q}.json"
    if not path.exists():
        return
    donor=[(n,k,d) for _,n,k,d in json.loads(path.read_text())["listings"] if possible(n,k,d)]
    if q==2:
        donor.extend([(n+1,k,d+1) for n,k,d in donor if d%2])
    cells={}
    for n,k in table:
        cells.setdefault(k,[]).append(n)
    for k,lengths in cells.items():
        last=max(lengths)
        bounds=[0]*(last+1)
        for n,dim,d in donor:
            if dim<k:
                continue
            m=n-dim+k
            if m>last:
                d-=m-last
                m=last
            bounds[m]=max(bounds[m],d)
        for j in range(last-1,-1,-1):
            bounds[j]=max(bounds[j],bounds[j+1]-1)
        for j in range(1,last+1):
            bounds[j]=max(bounds[j],bounds[j-1])
        for n in lengths:
            table[n,k][0]=max(table[n,k][0],bounds[n])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields",type=int,nargs="+",default=[2,3,4,5,7,8,9])
    a=cli.parse_args()
    for i,q in enumerate(a.fields):
        if i:
            time.sleep(3)
        collect(q)
