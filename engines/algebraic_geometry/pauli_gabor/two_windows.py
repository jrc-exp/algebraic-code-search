"""Prepare exact Gabor incidences, run the two-core screen, verify any hits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

from phase_census import full_window_classes
from phase_plates import HERE, MUL, POW, RADIX, PhaseSearch, plate
from phase_cells import check_native
from verify import columns, enumerate_words


def prepare(path):
    search = PhaseSearch()
    rays = search.rays
    ids = search.ids
    first = np.min([search.owner[np.roll(rays,t,axis=1) @ RADIX] for t in range(7)],axis=0)
    heads,inverse = np.unique(first,return_inverse=True)
    orbit = inverse[search.owner]
    orbit[0] = -1
    sizes = np.bincount(orbit[1:])//7
    assert len(heads)==6121 and list(np.unique(sizes))==[7,49]
    full = heads[sizes==49]
    slopes = np.arange(7)**2
    chirps = np.min([first[search.owner[MUL[rays[full],POW[(a*slopes)%7]] @ RADIX]]
                     for a in range(7)],axis=0)
    second = sorted(int(ids[i]) for i in np.unique(chirps))
    first_seeds = [seed for seed,_ in full_window_classes(search)]
    controls = [37449,38123]
    catalog = sorted(set(first_seeds+second+controls))
    lookup = {s:i for i,s in enumerate(catalog)}

    # Count projective messages perpendicular to one column. Double counting
    # incidences gives the zeros in its full 49-column orbit for each message.
    free = np.concatenate([np.arange(8**p,2*8**p) for p in range(6)])
    digits = (free[:,None]//RADIX[:6])%8
    incidences = []
    for seed in catalog:
        v = (seed//RADIX)%8
        pivot = np.flatnonzero(v)[0]
        coeff = np.delete(MUL[v,POW[-list(POW).index(v[pivot])%7]],pivot)
        solved = np.bitwise_xor.reduce(MUL[digits,coeff],axis=1)
        bottom = 8**pivot-1
        packed = (free&bottom) | ((free&~bottom)<<3) | (solved.astype(np.int32)<<(3*pivot))
        counts = np.bincount(orbit[packed],minlength=len(heads))*49
        assert not np.any(counts%sizes)
        incidences.append(counts//sizes)
    incidence = np.asarray(incidences,dtype=np.uint8)
    # Explicit dot products check the orientation and the message orbit sizes.
    sample = np.linspace(0,len(rays)-1,83,dtype=int)
    for seed in catalog[::37]+controls:
        cols = np.asarray(columns(seed)).T
        words = np.zeros((len(sample),49),dtype=np.uint8)
        for i in range(7):
            words ^= MUL[rays[sample,i,None],cols[i]]
        assert np.array_equal((words==0).sum(axis=1),incidence[lookup[seed],inverse[sample]])

    powers = 7**np.arange(5)
    exponents = np.zeros((7**5,7),dtype=np.int32)
    exponents[:,2:] = (np.arange(7**5)[:,None]//powers)%7
    least = np.arange(7**5)
    for t in range(1,7):
        e = np.roll(exponents,t,axis=1)
        normalized = (e-e[:,0,None]-(e[:,1]-e[:,0])[:,None]*np.arange(7))%7
        least = np.minimum(least,normalized[:,2:] @ powers)
    plates = np.flatnonzero(least==np.arange(7**5))
    blocks = [("u4",catalog),("u4",[lookup[s] for s in first_seeds]),("u4",[lookup[s] for s in second]),
              ("u4",ids),("u2",orbit.clip(0)),("u1",incidence),("u4",plates)]
    with path.open("wb") as out:
        out.write(struct.pack("<8I",len(catalog),len(first_seeds),len(second),len(rays),len(heads),
                              len(plates),*(lookup[s] for s in controls)))
        for fmt,block in blocks:
            np.asarray(block,dtype="<"+fmt).tofile(out)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",required=True,type=Path)
    cli.add_argument("--checker",required=True,type=Path)
    cli.add_argument("--scalar-replay",action="store_true",help="compare exact plate lists for every surviving pair")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"incidence.bin"
        checksum = prepare(path)
        command = [str(args.solver.resolve()),str(path)]
        if args.scalar_replay:
            command.append("--scalar-replay")
        p = subprocess.run(command,text=True,stdout=subprocess.PIPE,check=True)
    report = json.loads(p.stdout)
    report["input_sha256"] = checksum
    report["matrices"] = []
    for a,b,mask in report["hits"]:
        block = MUL[np.asarray(columns(b)).T,plate(mask)[:,None]]
        rows = np.column_stack([np.asarray(columns(a)).T,block]).tolist()
        checked = enumerate_words(rows)
        if checked["distance"]<77:
            raise ValueError("false positive")
        report["matrices"].append(dict(n=98,k=7,seeds=[a,b],plate=mask,
                                       rows=["".join(map(str,row)) for row in rows],**checked))
    control = next(c for c in json.loads((HERE/"cells.json").read_text()) if c["n"]==98)
    rebuilt = ["".join(map(str,r)) for r in zip(*(columns(37449)+columns(38123)))]
    assert rebuilt==control["rows"] and control["distance"]==76
    check_native(args.checker,[control,*report["matrices"]])
    (HERE/"two_windows.json").write_text(json.dumps(report,indent=1)+"\n")
    print({key:v for key,v in report.items() if key not in ("hits","matrices")},flush=True)


if __name__=="__main__":
    main()
