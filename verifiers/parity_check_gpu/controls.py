"""Compare the OpenCL decisions and returned words with full CPU word lists."""
from itertools import combinations, product
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from prove import Field, GPU, combinations_from, prove


def all_words(rows, q):
    field = Field(q)
    words = set()
    for coeff in product(range(q), repeat=len(rows)):
        v = []
        for column in zip(*rows):
            x = 0
            for a, b in zip(coeff, column):
                x = field.sub[x][field.sub[0][field.mul[a][b]]]
            v.append(x)
        words.add("".join(map(str, v)))
    return words - {"0"*len(rows[0])}


def run():
    gpu = GPU()
    rng = random.Random(142)
    tests = 0
    for q in (8, 9):
        examples = [[[1]*7], [[1,0,0,2,3], [0,1,0,0,2], [0,0,1,0,3]],
                    [[1,0,0,0], [0,1,2,3]], [[1,2,3,1,2,3,1]]]
        for _ in range(3):
            examples.append([[1,0]+[rng.randrange(q) for _ in range(6)],
                             [0,1]+[rng.randrange(q) for _ in range(6)]])
        for rows in examples:
            words = all_words(rows, q)
            minimum = min(len(w)-w.count("0") for w in words)
            n = len(rows[0])
            for d in range(1, min(n, minimum+2)+1):
                for use_rotation in (False, True):
                    r = dict(q=q, n=n, k=len(rows), d=d, rows=rows)
                    result = prove(r, gpu, use_rotation=use_rotation)
                    assert (result["status"] == "PASS") == (d <= minimum), result
                    if d > minimum:
                        w = result["counterexample"]
                        assert w in words and n-w.count("0") < d
                    tests += 1
        r = dict(q=q, n=7, k=1, d=6, rows=[[1]*7])
        assert prove(r, gpu, limit=0)["status"] == "DEFERRED"
    for start in (0, 1):
        pool = range(start, 8)
        for width in range(len(pool)+1):
            expected = list(combinations(pool, width))
            for offset in range(len(expected)+1):
                assert list(combinations_from(pool, width, offset)) == expected[offset:]
    with TemporaryDirectory() as tmp:
        r = dict(q=9, n=13, k=1, d=6, rows=[[1]*13])
        part = prove(r, gpu, batch=4, use_rotation=False, resume_dir=Path(tmp), seconds=0.00001)
        assert part["status"] == "PARTIAL" and 0 < part["checked_supports"] < part["expected_supports"]
        again = prove(r, gpu, batch=17, use_rotation=False, resume_dir=Path(tmp))
        assert again["status"] == "PASS" and again["checked_supports"] == part["expected_supports"]
    print(f"{tests} threshold decisions matched full CPU enumeration on {gpu.device.name}")


if __name__ == "__main__":
    run()
