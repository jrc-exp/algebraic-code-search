"""Cover triple-circle projective positions up to field scaling, translation and Frobenius."""
import argparse
import json
from itertools import combinations_with_replacement
from math import gcd
import subprocess
import sys

from audit import HERE
from relative4_twist import DEGREES


def representatives(modulus,characteristic=2):
    # Independent GF(4) coordinate scalings and a rotation within each circle
    # reduce its linear coefficient to an exponent modulo this modulus.
    for slots in combinations_with_replacement(range(modulus),3):
        if slots[0]:
            continue
        orbit=set()
        multiplier=1
        while True:
            for shift in slots:
                orbit.add(tuple(sorted(multiplier*(j-shift)%modulus for j in slots)))
            multiplier=characteristic*multiplier%modulus
            if multiplier==1 or modulus==1:
                break
        if min(orbit)==slots:
            yield slots


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True)
    cli.add_argument("--subgroup",type=int,choices=sorted(DEGREES),required=True)
    cli.add_argument("--phases",type=int)
    cli.add_argument("--tail",type=int,default=12)
    args=cli.parse_args()
    h=args.subgroup
    degree=DEGREES[h]
    order=4**degree-1
    p=args.phases or order
    # A GF(4)-linear Frobenius change of the second message coefficient
    # identifies powers differing by a factor of four modulo the circle order.
    powers=[e for e in range(1,h) if e==min(e*4**j%h for j in range(degree))]
    # For degree three, exponent zero can contribute three independent constants.
    if degree==3:
        powers.insert(0,0)
    catalog=HERE/"relative4_twist_catalog.json"
    saved={r["file"] for r in json.loads(catalog.read_text())["runs"]} if catalog.exists() else set()
    for slots in representatives(gcd(order//h,order//3)):
        for e in powers:
            name=f"relative4_twist_{h}_{e}_{'_'.join(map(str,slots))}_{p}_{args.tail}.json"
            if name in saved or (HERE/name).exists():
                continue
            subprocess.run([sys.executable,HERE/"relative4_twist.py","--solver",args.solver,
                    "--subgroup",str(h),"--power",str(e),"--slots",*map(str,slots),
                    "--phases",str(p),"--tail",str(args.tail)],check=True)


if __name__=="__main__":
    main()
