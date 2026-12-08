"""Compare certified cells with public tables and local binary records."""
import argparse
from html import unescape
import json
from pathlib import Path
import re
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def page(url):
    with urlopen(url, timeout=45) as response:
        html = response.read().decode("utf-8", errors="replace")
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def consequences(records, n, k):
    # Shorten to dimension k, puncture if needed, and pad. For binary linear
    # codes an odd distance also gives an even distance on adding a parity bit.
    best = 0
    for length, dim, distance in records:
        if dim < k:
            continue
        for parity in range(1 + (distance % 2)):
            loss = max(0, length + parity - (dim - k) - n)
            best = max(best, distance + parity - loss)
    return best


def local_records():
    local = [tuple(map(int, line.split()[1:])) for line in
             (ROOT / "external_floors_2026.txt").read_text().splitlines() if line.startswith("GF2 ")]
    for name in ["records_baseline_18.json", "records_phase2_gf2_cpu.json", "records_verified.json",
                 "records_track1.json", "records_track2.json", "results/tier1_magma_independent.json"]:
        for r in json.loads((ROOT / name).read_text()):
            if r.get("q", 2) == 2:
                local.append((r["n"], r["k"], r["d"]))
    return local


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--extensions", action="store_true")
    group.add_argument("--inversion", action="store_true")
    group.add_argument("--campaign", choices=["partial","neighborhood","domains"])
    args = cli.parse_args()
    chen_url = "http://databases.cs.hkr.se/qtcodes/searchqc2.php?q=2&n=&k=&p=&m=&author="
    directory = page(chen_url)
    chen = [tuple(map(int, m)) for m in re.findall(
        r"code\s+\d+\s+binary\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", directory, re.I)]
    assert len(chen) == int(re.search(r"(\d+) matches", directory)[1])
    grassl = [(*map(int, key.split(",")), bounds[0]) for key, bounds in
              json.loads((ROOT / "codetables_gf2.json").read_text()).items()]
    local = local_records()
    source = "inversion_cells.json" if args.inversion else "extensions.json" if args.extensions else "matrices.json"
    earlier = ["matrices.json", "extensions.json"] if args.inversion else ["matrices.json"] if args.extensions else []
    if args.campaign:
        source = f"{args.campaign}_cells.json"
        earlier = ["matrices.json", "extensions.json", "inversion_cells.json"]
        if args.campaign in ("neighborhood","domains"):
            earlier.append("partial_cells.json")
        if args.campaign=="domains":
            earlier.append("neighborhood_cells.json")
    for filename in earlier:
        for parent in json.loads((HERE / filename).read_text())["cells"]:
            local.append((parent["n"], parent["k"], parent["d"]))
    cells = []
    for cell in json.loads((HERE / source).read_text())["cells"]:
        n, k, d = (cell[key] for key in ("n", "k", "d"))
        grassl_url = f"https://www.codetables.de/BKLC/BKLC.php?q=2&n={n}&k={k}"
        body = page(grassl_url)
        lower = int(re.search(r"lower bound:\s*(\d+)", body)[1])
        upper = int(re.search(r"upper bound:\s*(\d+)", body)[1])
        mint_url = f"http://mint.sbg.ac.at/query.php?i=c&de=1&b=2&s={n}&n={k}"
        body = page(mint_url)
        listed = re.findall(rf"Linear \[{n},\s*{k},\s*(\d+)\s*\]-\s*Code over F 2([^\[]*?)Linear OA", body)
        mint = max(int(w) for w, description in listed if "Upper bound" not in description)
        bounds = dict(grassl_live=lower, mint_live=mint, chen_with_derivations=consequences(chen, n, k),
                      grassl_snapshot_with_derivations=consequences(grassl, n, k),
                      local_with_derivations=consequences(local, n, k))
        cells.append(dict(n=n, k=k, d=d, bounds=bounds, improvement=d-max(bounds.values()),
                          grassl_upper=upper, grassl_url=grassl_url, mint_url=mint_url))
    result = dict(chen_url=chen_url, chen_listings=len(chen), cells=cells)
    name = "inversion_comparison.json" if args.inversion else "extension_comparison.json" if args.extensions else "comparison.json"
    if args.campaign:
        name = f"{args.campaign}_comparison.json"
    (HERE / name).write_text(json.dumps(result, indent=1) + "\n")
    print([(c["n"], c["k"], c["improvement"]) for c in cells])


if __name__ == "__main__":
    main()
