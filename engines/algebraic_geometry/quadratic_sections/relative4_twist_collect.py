"""Consolidate completed phase scans with shared comparison targets and full winning recipes."""
import json

from audit import HERE
from relative4_twist import DEGREES


def main():
    profiles,indices={},{}
    name="relative4_twist_catalog.json"
    path=HERE/name
    previous=json.loads(path.read_text()) if path.exists() else dict(targets=[],runs=[],cells=[])
    for i,targets in enumerate(previous["targets"]):
        indices[json.dumps(targets,sort_keys=True)]=i
        profiles[i]=targets
    runs={r["file"]:r for r in previous["runs"]}
    cells={(c["run"],c["n"],c["k"]):c for c in previous["cells"]}
    for f in sorted(HERE.glob("relative4_twist_[0-9]*.json")):
        data=json.loads(f.read_text())
        target={k:data[k] for k in ("jobs","prior_cells","min_core")}
        key=json.dumps(target,sort_keys=True)
        ix=indices.setdefault(key,len(indices))
        profiles[ix]=target
        record={k:data[k] for k in ("subgroup","power","slots","phases","pairs","tail","survived")}
        record.update(file=f.name,extension_degree=DEGREES[data["subgroup"]],target=ix)
        runs[f.name]=record
        for old in [k for k in cells if k[0]==f.name]:
            del cells[old]
        for c in data["cells"]:
            cells[f.name,c["n"],c["k"]]=dict(**c,run=f.name)
    # Store each result on its own line to make per-run diffs easy to inspect.
    with path.open("w",encoding="utf8") as stream:
        stream.write('{\n')
        for label,values in (("targets",list(profiles.values())),("runs",[runs[k] for k in sorted(runs)]),
                             ("cells",[cells[k] for k in sorted(cells)])):
            stream.write(f' "{label}": [\n')
            stream.write(",\n".join("  "+json.dumps(v,separators=(",",":")) for v in values))
            stream.write("\n ]"+("\n" if label=="cells" else ",\n"))
        stream.write("}\n")
    print(name,len(runs),sum(r["pairs"] for r in runs.values()),len(cells))


if __name__=="__main__":
    main()
