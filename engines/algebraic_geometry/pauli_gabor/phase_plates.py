"""Rotate a complete Gabor block by a diagonal phase mask and choose coordinate axes."""
import json
from pathlib import Path

import numpy as np

from joint_blocks import RADIX, PHASE, digest
from partial_blocks import MUL, matrix_weights, points, rotate
from verify import POWERS, columns, enumerate_words

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POW = np.array(POWERS)


def plate(index):
    return POW[[0,0,*[(index//7**j)%7 for j in range(5)]]]


class PhaseSearch:
    def __init__(self):
        self.rays = points()
        self.ids = self.rays @ RADIX
        self.support = (self.rays!=0) @ (1<<np.arange(7))
        self.owner = np.full(8**7,-1,dtype=np.int32)
        for phase in PHASE:
            shifted = MUL[self.rays,phase]
            for s in range(1,8):
                self.owner[MUL[s,shifted] @ RADIX] = np.arange(len(self.rays))
        assert (self.owner[1:]>=0).all()
        # Coordinate 0 and 1 phases are fixed. Split the remaining five
        # into 3+2 digits so each lookup stays below one MiB.
        self.middle = self.chunk(2,3)
        self.high = self.chunk(5,2)
        self.block_cache = {}
        self.last_window = None

    @staticmethod
    def chunk(start,width):
        phases = POW[(np.arange(7**width)[:,None]//(7**np.arange(width)))%7]
        digits = (np.arange(8**width)[:,None]//(8**np.arange(width)))%8
        return (MUL[digits[:,None,:],phases] @ RADIX[start:start+width]).astype(np.int32)

    def block(self,seed):
        if seed not in self.block_cache:
            matrix = np.array(columns(seed),dtype=np.uint8).T
            weights = matrix_weights(self.rays,matrix)
            self.block_cache[seed] = matrix,weights
        return self.block_cache[seed]

    def screen(self,base,block,min_by_support,target,live):
        # A diagonal plate preserves support, so each support has a rigorous
        # lower bound before choosing the five phases.
        lower = base+min_by_support[self.support]
        possible = np.flatnonzero(lower<target)
        for j in possible[np.argsort(lower[possible],kind="stable")]:
            s = self.ids[j]
            transformed = (s&63) | self.middle[(s>>6)&511,live%343] | self.high[s>>15,live//343]
            live = live[base[j]+block[transformed]>=target]
            if not len(live):
                break
        return live

    def run(self,spinning,rest,floor,control=False):
        matrix,weights = self.block(spinning)
        other = sum((self.block(s)[1] for s in rest),np.zeros(len(weights),dtype=int))
        if self.last_window!=spinning:
            self.lookup = weights.astype(np.uint8)[self.owner]
            self.min_by_support = np.full(128,49,dtype=int)
            np.minimum.at(self.min_by_support,self.support,weights)
            self.last_window = spinning
        lookup,min_by_support = self.lookup,self.min_by_support
        size = 49+sum(self.block(s)[0].shape[1] for s in rest)
        outcomes = []
        axis_masks = [m for m in range(128) if m==min(rotate(m,r) for r in range(7))]
        for mask in ([0] if control else axis_masks):
            n = size+mask.bit_count()
            if n not in floor:
                continue
            axes = [j for j in range(7) if mask>>j&1]
            axis_weight = np.count_nonzero(self.rays[:,axes],axis=1)
            target = 76 if control else floor[n]+1
            base = other+axis_weight
            live = self.screen(base,lookup,min_by_support,target,np.arange(7**5))
            entry = dict(n=n,mask=mask,target=target,passing=len(live))
            if len(live):
                if control:
                    assert 0 in live
                d = target
                while True:
                    better = self.screen(base,lookup,min_by_support,d+1,live)
                    if not len(better):
                        break
                    d,live = d+1,better
                choice = int(live[0])
                rows = np.column_stack([MUL[matrix,plate(choice)[:,None]],*
                                        [self.block(s)[0] for s in rest],np.eye(7,dtype=np.uint8)[:,axes]])
                checked = enumerate_words(rows.tolist())
                if checked["distance"]!=d:
                    raise ValueError("direct phase-plate verification failed")
                entry.update(plate=choice,best_count=len(live),rows=["".join(map(str,r)) for r in rows],**checked)
            outcomes.append(entry)
        return outcomes


def comparison():
    inputs = [HERE/"verified.json",HERE/"cells.json",ROOT/"codetables_gf8.json",
              ROOT/"external_floors_expanded_2026-12-06.txt"]
    bank,cells,table = [json.loads(p.read_text()) for p in inputs[:3]]
    floor = {n:table[f"{n},7"][0] for n in range(7,131)}
    for line in inputs[3].read_text().splitlines():
        q,n,k,d = line.split()
        if q=="GF8" and k=="7":
            floor[int(n)] = max(floor[int(n)],int(d))
    for c in cells:
        floor[c["n"]] = max(floor[c["n"]],c["distance"])
    return inputs,bank,cells,floor


def main():
    inputs,bank,_,floor = comparison()
    search = PhaseSearch()
    jobs = set()
    for p in bank:
        for s in p["seeds"]:
            if search.block(s)[0].shape[1]==49:
                rest = tuple(x for x in p["seeds"] if x not in (s,1))
                if rest:
                    jobs.add((s,rest))
    reports = [dict(spinning=s,rest=r,outcomes=search.run(s,r,floor)) for s,r in sorted(jobs)]
    control = search.run(37449,(38123,),floor,control=True)
    data = dict(input_sha256={p.name:digest(p) for p in inputs},plates_per_mask=7**5,
                jobs=reports,positive_control=control)
    (HERE/"phase_plates.json").write_text(json.dumps(data,indent=1)+"\n")
    cases = [r for job in reports for r in job["outcomes"]]
    print("Plate/mask cases",len(cases)*7**5,"qualified",sum(r["passing"] for r in cases))
    print("Verified representatives",sorted(set((r["n"],r["distance"]) for r in cases if r["passing"])))
    print("Control",control[0]["passing"],control[0]["distance"])


if __name__=="__main__":
    main()
