"""Screen six exchanges between the 204 retained and 51 omitted field points."""
from itertools import combinations
import json
from math import comb

from audit import HERE, enumerate_words, reconstruct
from run import EXP, generator


def main():
    results = []
    for e in (3, 9):
        _, messages = enumerate_words(reconstruct(e, False)[0], 204)
        full = (1 << len(messages)) - 1
        retained, omitted = [], []
        rows = generator((e,), True)
        for i, x in enumerate(EXP):
            c = sum(((w >> x) & 1) << j for j, w in enumerate(rows))
            hits = sum(((c & m).bit_count() % 2) << j for j, m in enumerate(messages))
            (omitted if i % 5 == 4 else retained).append(hits)
        misses = [full ^ cover for cover in omitted]
        # Multiplication by g^5 is transitive on omitted points. Rotate some
        # member of the six added points to omitted[0]. Stabilizers need no correction.
        covers = candidates = trials = 0
        most_removable = None
        for prefix in combinations(range(1, 50), 4):
            zero = misses[0]
            for j in prefix:
                zero &= misses[j]
            for last in range(prefix[-1] + 1, 51):
                trials += 1
                if zero & misses[last]:
                    continue
                covers += 1
                zero_hits, one_hit = full, 0
                for j in (0, *prefix, last):
                    one_hit = (one_hit & misses[j]) | (zero_hits & omitted[j])
                    zero_hits &= misses[j]
                eligible = sum((mask & one_hit) == 0 for mask in retained)
                most_removable = max(eligible, most_removable or 0)
                candidates += eligible >= 6
        assert trials == comb(50, 5)
        results.append(dict(power=e, anchored_six_sets=trials, cover_all_minimum_words=covers,
                            max_eligible_removals=most_removable, surviving_six_sets=candidates))
    (HERE / "swaps.json").write_text(json.dumps(results, indent=1) + "\n")
    print(results)


if __name__ == "__main__":
    main()
