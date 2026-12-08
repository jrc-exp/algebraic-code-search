"""Apply bounds on caps and four-general sets to quotient spaces of a parity check."""
import json

from audit import HERE,ROOT
from plane_bounds import propagate


SOURCES={
    "plane_cap":"https://www.mdpi.com/2227-7390/13/9/1489",
    "space_cap":"https://cage.ugent.be/geometry/Files/173/planessolids.pdf",
    "space_arc":"https://doi.org/10.1007/s10801-025-01383-w",
}


def ceiling(q,n,k,d):
    r=n-k
    limits=[(3,3,q+1+(q%2==0),"plane_cap"),(4,3,8 if q==2 else q*q+1,"space_cap"),
            (4,4,5 if q<=3 else q+1,"space_arc")]
    for rank,h,cap,source in limits:
        drop=r-rank
        if 0<=drop and drop+h<d and n-drop>cap:
            return dict(rank=rank,independent_columns=h,quotient_columns=drop,max_points=cap,source=source)
    return None


def main():
    for q in (2,3,4,5,7,8,9):
        table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/f"codetables_gf{q}.json").read_text()).items()}
        baseline=propagate(table,{key:v[1] for key,v in table.items()},q)
        upper=baseline.copy()
        direct=[]
        for (n,k),(lower,_) in table.items():
            d=upper[n,k]
            while d>lower:
                reason=ceiling(q,n,k,d)
                if reason is None:
                    break
                direct.append(dict(n=n,k=k,excluded=d,**reason))
                d-=1
            assert ceiling(q,n,k,lower) is None
            upper[n,k]=d
        upper=propagate(table,upper,q)
        improved=[dict(n=n,k=k,lower=table[n,k][0],upper=v,previous_upper=baseline[n,k])
                  for (n,k),v in sorted(upper.items()) if v<baseline[n,k]]
        data=dict(field=q,sources=SOURCES,direct_exclusions=direct,improvements=improved)
        (HERE/f"check_space_bounds_{q}.json").write_text(json.dumps(data,indent=1)+"\n")
        print(q,len(direct),len(improved),sum(v["upper"]==v["lower"] for v in improved),flush=True)


if __name__=="__main__":
    main()
