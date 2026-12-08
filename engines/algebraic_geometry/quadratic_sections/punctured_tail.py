"""Delete one old column and design a five-bit suffix around a four-check space."""
import json
import random

from audit import HERE, enumerate_words, reconstruct
from extend import space


def insert(pivots, mask, rhs):
    while mask:
        i = mask.bit_length() - 1
        if not pivots[i]:
            pivots[i] = mask, rhs
            return True
        row, value = pivots[i]
        mask ^= row
        rhs ^= value
    return not rhs


def solution(pivots):
    x = 0
    for i, eq in enumerate(pivots):
        if eq:
            m, rhs = eq
            x |= (rhs ^ ((x & m).bit_count() % 2)) << i
    return x


def find_units(buckets):
    # z must detect the old zero syndrome. Every new unit (y,b) must be absent
    # on messages whose deleted bit is one: these need a tail of weight >= 2.
    base = [None]*20
    for m in buckets[0]:
        if not insert(base, m, 1):
            return None
    candidates = []
    for unit in range(1, 32):
        eq = base.copy()
        if all(insert(eq, m, 1 ^ (unit >> 4)) for m in buckets[1 + (unit & 15)]):
            candidates.append((unit, [v for v in eq if v]))

    def search(first, units, generated, eq):
        if len(units) == 5:
            return solution(eq), units
        for i in range(first, len(candidates) - (5-len(units)) + 1):
            v, constraints = candidates[i]
            if v in generated:
                continue
            new = eq.copy()
            if all(insert(new, m, b) for m, b in constraints):
                answer = search(i+1, units+[v], generated | {x ^ v for x in generated}, new)
                if answer is not None:
                    return answer
        return None

    return search(0, [], {0}, base)


def encode(columns, m):
    return sum(((c & m).bit_count() % 2) << i for i, c in enumerate(columns))


def controls():
    rng = random.Random(307)
    answers = set()
    for n in (8, 16, 24, 30, 31):
        messages = set(rng.sample(range(1, 32), n)) | {16}
        for j in (1, 9, 23, 31):
            lost = {m for m in messages if (m & j).bit_count() % 2}
            buckets = [[16]] + [[m for m in lost if (m & 15) == y] for y in range(16)]
            possible = False
            for z in range(16, 32):
                present = {(m & 15) | (((z & m).bit_count() % 2) << 4) for m in lost}
                span = {0}
                for x in set(range(1,32)) - present:
                    span |= {x ^ y for y in span}
                possible |= len(span) == 32
            answers.add(possible)
            assert (find_units(buckets) is not None) == possible
    assert answers == {True, False}


def main():
    controls()
    result = []
    source = json.loads((HERE / "fourier_tail_24.json").read_text())
    for case in source:
        power = case["power"]
        rows, _ = reconstruct(power, False)
        _, messages = enumerate_words(rows, 204)
        checks = case["columns"]
        syndromes = [encode(checks, m) for m in messages]
        zeros = [m for m, s in zip(messages, syndromes) if s == 0]
        assert len(zeros) == case["best_within_target"]
        hits = []
        for j in range(204):
            deleted = sum(((r >> j) & 1) << i for i,r in enumerate(rows))
            buckets = [zeros] + [[] for _ in range(16)]
            for m, s in zip(messages, syndromes):
                if (m & deleted).bit_count() % 2:
                    buckets[1+s].append(m)
            found = find_units(buckets)
            if found is None:
                continue
            z, units = found
            lookup = space(units)
            assert len(set(lookup)) == 32
            tail = [lookup.index(encode([*checks, z], 1 << i)) for i in range(20)]
            matrix = [(w & ((1 << j)-1)) | ((w >> (j+1)) << j) | (t << 203)
                      for w, t in zip(rows, tail)]
            data, _ = enumerate_words(matrix, 208)
            assert data["d"] >= 83
            hits.append(dict(deleted=j, fifth=z, units=units, **data))
            break
        result.append(dict(power=power, tested=j+1, hits=hits))
    (HERE / "punctured_tail.json").write_text(json.dumps(result, indent=1) + "\n")
    print([(r["power"], r["tested"], len(r["hits"])) for r in result])


if __name__ == "__main__":
    main()
