"""Reconstruct the norm-deletion matrices, then enumerate all messages in Gray order."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def reconstruct(power, origin):
    # Generate log/antilog tables directly with an LFSR, independently of run.py.
    exp = [1]
    for _ in range(254):
        v = exp[-1] << 1
        exp.append(v ^ (0x11d if v & 256 else 0))
    log = {v: j for j, v in enumerate(exp)}
    assert len(log) == 255
    points = [x for x in range(1, 256) if log[x] % 5 != 4]
    if origin:
        points.insert(0, 0)
    rows = []
    ambient = []
    for exponent, degree, coeff in [(1, 8, range(8)), (power, 8, range(8)), (17, 4, range(0, 68, 17))]:
        for a in coeff:
            row = wide = 0
            for col, x in enumerate(points):
                if x:
                    t = 0
                    for j in range(degree):
                        t ^= exp[((a + log[x] * exponent) << j) % 255]
                    assert t in (0, 1)
                    row |= t << col
                    wide |= t << x
            rows.append(row)
            ambient.append(wide)
    return rows, ambient


def enumerate_words(rows, n):
    histogram = [0] * (n + 1)
    histogram[0] = 1
    word = 0
    minimum = n + 1
    smallest = []
    for i in range(1, 1 << len(rows)):
        word ^= rows[(i & -i).bit_length() - 1]
        weight = word.bit_count()
        histogram[weight] += 1
        if weight < minimum:
            minimum = weight
            smallest = []
        if weight == minimum:
            smallest.append(i ^ (i >> 1))
    assert histogram[0] == 1 and sum(histogram) == 1 << len(rows)
    return dict(n=n, k=len(rows), d=minimum, A_d=len(smallest), witness=smallest[0],
                rows=[format(w, f"0{n}b")[::-1] for w in rows],
                spectrum={w: a for w, a in enumerate(histogram) if a}), smallest


def single_column(messages, k):
    """Solve m dot c = 1 for every minimum-weight message m."""
    basis = {}
    for m in messages:
        rhs = 1
        while m:
            p = m.bit_length() - 1
            if p not in basis:
                basis[p] = (m, rhs)
                break
            v, b = basis[p]
            m ^= v
            rhs ^= b
        if not m and rhs:
            return None
    c = 0
    for pivot in sorted(basis):
        m, rhs = basis[pivot]
        c |= (rhs ^ ((m & c).bit_count() % 2)) << pivot
    assert c < 1 << k and all((m & c).bit_count() % 2 for m in messages)
    return c


def shorten(rows):
    """Shorten at the lowest supported coordinate and eliminate its pivot row."""
    used = 0
    for row in rows:
        used |= row
    bit = used & -used
    pivot = next(i for i, row in enumerate(rows) if row & bit)
    result = []
    for i, row in enumerate(rows):
        if i != pivot:
            if row & bit:
                row ^= rows[pivot]
            result.append((row & (bit - 1)) | ((row >> 1) & -bit))
    return result


def main():
    hits = json.loads((HERE / "results.json").read_text())["hits"]
    parents = []
    for hit in hits:
        power, = hit["powers"]
        rows, ambient = reconstruct(power, hit["origin"])
        assert [int(x, 16) for x in hit["rows"]] == ambient
        data, messages = enumerate_words(rows, hit["n"])
        assert data["d"] == hit["d"]
        data.update(power=power, origin=hit["origin"], improving_column=single_column(messages, len(rows)))
        parents.append(data)
    # Apply a concrete shortening, puncture, or repeat the first column. Repeating
    # coordinates keeps these representatives full-support even at lengths >204.
    rows, _ = reconstruct(3, False)
    cells = []
    for n, k in [(202, 19), (203, 19), (203, 20), (204, 20), (205, 20), (206, 20), (207, 20)]:
        matrix = rows.copy() if k == 20 else shorten(rows)
        length = 204 - (20 - k)
        repeat = max(0, n - length)
        matrix = [(w & ((1 << n) - 1)) | ((w & 1) * ((1 << repeat) - 1) << length) for w in matrix]
        data, _ = enumerate_words(matrix, n)
        assert len(set(''.join(z) for z in zip(*data["rows"]))) >= n - repeat
        cells.append(data)
    result = dict(orientation="rows in increasing point order, message bit i selects row i",
                  scan_hits=parents, cells=cells)
    (HERE / "matrices.json").write_text(json.dumps(result, indent=1) + "\n")
    print([(p["power"], p["n"], p["d"], p["A_d"], p["improving_column"]) for p in parents])
    print([(c["n"], c["k"], c["d"], c["A_d"]) for c in cells])


if __name__ == "__main__":
    main()
