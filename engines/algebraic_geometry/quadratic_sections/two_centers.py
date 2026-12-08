"""Displace one of the three omitted norm circles and test the resulting domains."""
import json
import random

from audit import HERE, ROOT, enumerate_words
from run import ALL, EXP, combine, generator


def main():
    published = json.loads((ROOT / "codetables_gf2.json").read_text())
    incumbents = {c["n"]: c["d"] for c in json.loads((HERE / "matrices.json").read_text())["cells"] if c["k"] == 20}
    circles = [set(EXP[j] for j in range(r, 255, 15)) for r in (4, 9, 14)]
    domains = set()
    for i, moved in enumerate(circles):
        fixed = circles[(i + 1) % 3] | circles[(i + 2) % 3] | {0}
        for center in range(1, 256):
            missing = fixed | {x ^ center for x in moved}
            domains.add(ALL ^ sum(1 << x for x in missing))
    results = []
    for power in (3, 9):
        rows = generator((power,), True)
        rng = random.Random(196619)
        samples = [combine(rows, rng.randrange(1, 1 << 20)) for _ in range(16384)]
        counts = {}
        hits = []
        for dom in sorted(domains):
            n = dom.bit_count()
            floor = max(published[f"{n},20"][0], incumbents.get(n, 0))
            counts[n] = counts.get(n, 0) + 1
            if any((w & dom).bit_count() <= floor for w in samples):
                continue
            points = [x for x in range(256) if dom >> x & 1]
            packed = [sum(((w >> x) & 1) << i for i, x in enumerate(points)) for w in rows]
            data, _ = enumerate_words(packed, n)
            if data["d"] > floor:
                hits.append(dict(domain=hex(dom), floor=floor, **data))
        results.append(dict(power=power, distinct_domains_by_length=counts, hits=hits))
    (HERE / "two_centers.json").write_text(json.dumps(results, indent=1) + "\n")
    print([(r["power"], r["distinct_domains_by_length"], len(r["hits"])) for r in results])


if __name__ == "__main__":
    main()
