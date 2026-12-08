"""Recover additional independently checked matrices from the repository's existing experiment outputs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from audit import HERE,ROOT
from field_quotient import native_profile
from projective_lines import bank


def hint(value):
    match=re.search(r"(?:gf\s*\(?|f_)([2345789])(?!\d)",str(value),re.I)
    return int(match[1]) if match else None


def campaign_copy(name,credit=""):
    return (Path(name).name.startswith("records_quadratic_") or
            any(marker in str(credit) for marker in ("ternary_completion_cells.json","/field_cells_")))


def walk(v,field,path=()):
    if isinstance(v,dict):
        q=v.get("q")
        field=q if type(q)==int and q in (2,3,4,5,7,8,9) else hint(v.get("field")) or field
        if field and all(type(v.get(key))==int for key in ("n","k","d")):
            n,k=v["n"],v["k"]
            for key in ("rows","generator_matrix","matrix","G","rows_hex"):
                data=v.get(key)
                if not isinstance(data,list) or len(data)!=k:
                    continue
                rows=[]
                for row in data:
                    if isinstance(row,list) and all(type(x)==int and 0<=x<field for x in row):
                        row="".join(map(str,row))
                    if not isinstance(row,str) or len(row)!=n or not set(row)<=set("012345678"[:field]):
                        break
                    rows.append(row)
                if len(rows)==k and k>=3:
                    yield field,path,rows,v
                    break
        for key,child in v.items():
            if isinstance(child,(list,dict)) and key not in ("rows","rows_hex","generator_matrix","matrix","spectrum"):
                yield from walk(child,field,(*path,key))
    elif isinstance(v,list):
        for i,child in enumerate(v):
            if isinstance(child,(dict,list)):
                yield from walk(child,field,(*path,i))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--solver",type=Path,required=True)
    cli.add_argument("--messages",type=int,default=150000000)
    args=cli.parse_args()
    fs=(2,3,4,5,7,8,9)
    seen={}
    parents={}
    known={}
    for q in fs:
        _,donors=bank(q)
        seen[q]={sha256("".join(rows).encode()).hexdigest() for rows in donors}
        path=HERE/f"extra_parents_gf{q}.json"
        previous=json.loads(path.read_text())["parents"] if path.exists() else []
        parents[q]=[v for v in previous if not campaign_copy(v["source_file"],v.get("credit",""))]
        known[q]={c["sha256"] for c in parents[q]}
    counts=Counter()
    files=subprocess.check_output(["rg","--files","-g","*.json"],cwd=ROOT,text=True).splitlines()
    for filename in sorted(files):
        file=Path(filename)
        name=file.as_posix()
        if name.startswith("experiments/quadratic_sections/") or file.name.startswith("codetables_") or campaign_copy(name):
            continue
        path=ROOT/file
        if path.stat().st_size>65_000_000:
            counts["oversize_files"]+=1
            continue
        implied=hint(name) or (8 if "/gabor8/" in name else 9 if "/pauli9/" in name else None)
        try:
            data=json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError,OSError):
            time.sleep(.2)
            try:
                data=json.loads(path.read_text(encoding="utf-8-sig"))
            except (json.JSONDecodeError,OSError):
                print("Skipped unreadable input",name,flush=True)
                counts["unreadable_files"]+=1
                continue
        for q,pointer,rows,c in walk(data,implied):
            if campaign_copy(name,c.get("provenance","")):
                continue
            sha=sha256("".join(rows).encode()).hexdigest()
            if sha in seen[q] or sha in known[q]:
                continue
            seen[q].add(sha)
            if c["n"]>256 or q**c["k"]>args.messages:
                counts["outside_verifier_range"]+=1
                continue
            g=np.array([list(map(int,row)) for row in rows],dtype=np.uint8)
            actual=int(native_profile(args.solver.resolve(),q,g,1).min())
            if actual!=c["d"]:
                counts["distance_mismatch"]+=1
                continue
            parents[q].append(dict(n=c["n"],k=c["k"],d=actual,rows=rows,sha256=sha,
                source_file=name,source_path=pointer,credit=c.get("provenance") or c.get("credit") or name))
            counts[f"new_gf{q}"]+=1
    for q in fs:
        path=HERE/f"extra_parents_gf{q}.json"
        if parents[q] or path.exists():
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(field=q,parents=parents[q]),indent=1)+"\n")
            tmp.replace(path)
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
