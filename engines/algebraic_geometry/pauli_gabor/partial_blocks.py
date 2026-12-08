"""Try every subset of one new modulation orbit on each direct GF(8) parent."""
import json
from pathlib import Path

import numpy as np

from verify import POWERS, columns, enumerate_words, times

HERE = Path(__file__).resolve().parent
MUL = np.array([[times(a,b) for b in range(8)] for a in range(8)],dtype=np.uint8)


def rotate(mask,r):
    return ((mask << r) | (mask >> (7-r))) & 127


def points():
    # Normalize the highest nonzero coordinate. A shift of frequency f then
    # multiplies coordinate j by alpha^(f*(j-pivot)).
    ids = np.concatenate([np.arange(8**p,2*8**p,dtype=np.int32) for p in range(7)])
    pivot = np.concatenate([np.full(8**p,p,dtype=int) for p in range(7)])
    rays = ((ids[:,None] >> (3*np.arange(7))) & 7).astype(np.uint8)
    powers = np.array(POWERS)
    weights = 8**np.arange(7)
    keep = np.ones(len(ids),dtype=bool)
    for f in range(1,7):
        factors = powers[(f*(np.arange(7)-pivot[:,None])) % 7]
        keep &= MUL[rays,factors] @ weights >= ids
    return rays[keep]


def matrix_weights(messages, rows):
    codewords = np.zeros((len(messages),rows.shape[1]),dtype=np.uint8)
    for i,row in enumerate(rows):
        codewords ^= MUL[messages[:,i,None],row]
    return np.count_nonzero(codewords,axis=1)


def run(parent,rays,base_floor):
    n,d = parent["n"],parent["distance"]
    rows = np.array([list(map(int,row)) for row in parent["rows"]],dtype=np.uint8)
    weights = matrix_weights(rays,rows)
    assert weights.min() == d
    # Messages and columns have the same orbit partition. Exclude columns
    # already present, so the resulting generator is projective.
    normalized = {tuple(MUL[col,POWERS[-POWERS.index(next(x for x in reversed(col) if x))%7]])
                  for col in rows.T}
    candidates = np.array([i for i,v in enumerate(rays) if tuple(v) not in normalized])
    powers = np.array(POWERS)
    shifts = np.array([MUL[rays,powers[(f*np.arange(7))%7]] for f in range(7)])
    # A dot product needs one lookup from each half followed by equality.
    low = (shifts[:,:,:3] @ (8**np.arange(3))).astype(np.int32)
    high = (shifts[:,:,3:] @ (8**np.arange(4))).astype(np.int32)
    def parts(width):
        return [MUL[:,(np.arange(8**width) >> (3*j)) & 7] for j in range(width)]
    lpart,hpart = parts(3),parts(4)
    fixed = np.count_nonzero(rays,axis=1)==1
    masks = [m for m in range(1,128) if min(rotate(m,r) for r in range(7))==m]
    loss = {m:np.array([max((m & rotate(z,r)).bit_count() for r in range(7))
                         for z in range(128)],dtype=np.uint8) for m in masks}
    live,score = {},{}
    for m in masks:
        active = candidates if m==1 else candidates[~fixed[candidates]]
        live[m] = active
        score[m] = np.full(len(rays),n+7,dtype=np.int16)
    counts = {m:len(live[m]) for m in masks}
    # Rotation of a normalized message preserves its parent weight. For a
    # selected subset, the lightest rotation loses the maximum overlap with
    # its zero mask. Once below the requested floor a candidate stays below.
    zero_masks = np.zeros(len(rays),dtype=np.uint8)
    for i in np.argsort(weights,kind="stable"):
        w = int(weights[i])
        if w>d+7 or not any(len(ids) for ids in live.values()):
            break
        active = np.unique(np.concatenate(list(live.values())))
        msg = rays[i]
        left = lpart[0][msg[0]] ^ lpart[1][msg[1]] ^ lpart[2][msg[2]]
        right = hpart[0][msg[3]] ^ hpart[1][msg[4]] ^ hpart[2][msg[5]] ^ hpart[3][msg[6]]
        same = left[low[:,active]] == right[high[:,active]]
        zero_masks[active] = np.sum(same*(1<<np.arange(7))[:,None],axis=0)
        for m,ids in live.items():
            if not len(ids):
                continue
            h = m.bit_count()
            new = np.minimum(score[m][ids], w+h-loss[m][zero_masks[ids]].astype(np.int16))
            score[m][ids] = new
            live[m] = ids[new>base_floor[n+h]]
    result = []
    for h in range(1,8):
        choices = [m for m in masks if m.bit_count()==h]
        survivors = sum(len(live[m]) for m in choices)
        entry = dict(parent=n,n=n+h,floor=base_floor[n+h],
                     tested=sum(counts[m] for m in choices),survivors=survivors)
        if survivors:
            d_new,m,index = max((int(score[m][i]),m,int(i)) for m in choices for i in live[m])
            extra = shifts[[j for j in range(7) if m>>j&1],index].T
            matrix = np.column_stack((rows,extra)).tolist()
            checked = enumerate_words(matrix)
            assert d_new==checked["distance"]
            entry.update(seed=rays[index].tolist(),mask=m,rows=["".join(map(str,r)) for r in matrix],**checked)
        result.append(entry)
    return result


if __name__=="__main__":
    cells = json.loads((HERE/"cells.json").read_text())
    table = json.loads((HERE.parents[1]/"codetables_gf8.json").read_text())
    floor = {n:table[f"{n},7"][0] for n in range(7,131)}
    for line in (HERE.parents[1]/"external_floors_expanded_2026-12-06.txt").read_text().splitlines():
        q,n,k,d = line.split()
        if q=="GF8" and k=="7":
            floor[int(n)] = max(floor[int(n)],int(d))
    for row in cells:
        floor[row["n"]] = max(floor[row["n"]],row["distance"])
    rays = points()
    assert len(rays)==42805
    outcomes = [r for parent in cells if parent["parent_n"]==parent["n"]
                for r in run(parent,rays,floor)]
    (HERE/"partial_blocks.json").write_text(json.dumps(outcomes,indent=1)+"\n")
    print("Candidates",sum(r["tested"] for r in outcomes),"survivors",sum(r["survivors"] for r in outcomes))
    print([(r["n"],r["distance"],r["floor"]) for r in outcomes if r["survivors"]])
