"""Combine exact plane-arc maxima with elementary code bounds on the GF(9) snapshot."""
import json

from audit import HERE,ROOT


SOURCE="https://www.moi.math.bas.bg/moiuser/~ACCT2012/b23.pdf"
MAX_ARC={2:10,3:17,4:28,5:37,6:48,7:55,8:65}


def propagate(table,upper,q=9):
    while True:
        changed=False
        for (n,k),(lower,_) in table.items():
            d=upper[n,k]
            if (n-1,k) in upper:
                d=min(d,upper[n-1,k]+1)
            for cell in ((n-1,k-1),(n,k-1),(n+1,k)):
                if cell in upper:
                    d=min(d,upper[cell])
            while d>lower and (n-d,k-1) in upper and upper[n-d,k-1]<(d+q-1)//q:
                d-=1
            assert d>=lower
            if d<upper[n,k]:
                upper[n,k]=d
                changed=True
        if not changed:
            return upper


def main():
    table={tuple(map(int,key.split(","))):v for key,v in json.loads((ROOT/"codetables_gf9.json").read_text()).items()}
    baseline=propagate(table,{key:v[1] for key,v in table.items()})
    upper=baseline.copy()
    direct=[]
    for (n,k),(lower,old) in table.items():
        if k!=3 or lower==old:
            continue
        r=n-(lower+1)
        # If a point has multiplicity >=2, the ten lines through it imply
        # n <= 10*r-18. Above that limit the columns form an ordinary point set.
        if r in MAX_ARC and n>max(10*r-18,MAX_ARC[r]):
            direct.append(dict(n=n,k=k,d=lower,snapshot_upper=old,line_cap=r,
                               repeated_point_ceiling=10*r-18,simple_arc_ceiling=MAX_ARC[r]))
            upper[n,k]=lower
    upper=propagate(table,upper)
    added=[dict(n=n,k=k,lower=table[n,k][0],upper=u,previous_upper=baseline[n,k])
           for (n,k),u in sorted(upper.items()) if u<baseline[n,k] and k!=3]
    out=dict(q=9,source=SOURCE,source_location="Table 1 on printed page 131",arc_maxima=MAX_ARC,
             direct_closures=direct,propagated_improvements=added)
    (HERE/"plane_bounds_9.json").write_text(json.dumps(out,indent=1)+"\n")
    print(len(direct),len(added),sum(c["lower"]==c["upper"] for c in added))


if __name__=="__main__":
    main()
