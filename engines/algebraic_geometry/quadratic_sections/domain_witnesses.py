"""Independently verify the three trace powers at both length-170 descendants."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from audit import HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, required=True)
    args = parser.parse_args()
    observations, lines, counts = [], [], {}
    for e in (9, 39, 111):
        name = f"domain_bank_{e}_4_3_6.json"
        cells = json.loads((HERE / name).read_text())["cells"]
        assert [(c["n"], c["k"], c["d"]) for c in cells] == [(173, 17, 71), (174, 17, 72)]
        for c in cells:
            counts.setdefault(c["n"], set()).add(c["A_d"])
            lines.extend([f"{c['n']} {c['k']} {c['d']} {c['A_d']}", *c["rows"]])
            observations.append(dict(source=name, power=e, n=c["n"], d=c["d"], A_d=c["A_d"]))
    assert all(len(v) == 3 for v in counts.values())
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "matrices.txt"
        source.write_text("\n".join(lines) + "\n", encoding="ascii")
        log = subprocess.check_output([str(args.checker.resolve()), str(source)], text=True)
    assert "ALL 6 CODES INDEPENDENTLY VERIFIED" in log
    (HERE / "domain_inequivalence.json").write_text(json.dumps(
        dict(witnesses=observations, verification=log.splitlines()), indent=1) + "\n")
    print(log, end="")


if __name__ == "__main__":
    main()
