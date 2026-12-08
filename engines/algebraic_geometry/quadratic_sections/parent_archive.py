"""Retain parent witnesses by content digest across updates to shared catalogs."""
from hashlib import sha256
import json
import time

from audit import HERE,ROOT


def digest(rows):
    return sha256("".join(rows).encode()).hexdigest()


def preserve_certificates(path,entries):
    """Carry a separate verifier's evidence forward only for the identical matrix."""
    if not path.exists():
        return
    previous=json.loads(path.read_text(encoding="utf-8-sig"))
    def identity(c):
        return (c["n"],c["k"],c["d"],c["A_d"],digest(c["rows"]))
    verified={identity(c):c for c in previous if c.get("magma_verified") is True}
    for c in entries:
        old=verified.get(identity(c))
        if old:
            c["magma_verified"]=True
            if "cert_label" in old:
                c["cert_label"]=old["cert_label"]


class ParentArchive:
    def __init__(self,q):
        self.path=HERE/f"projective_parent_archive_{q}.json"
        self.rows=json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def resolve(self,file,index,expected=None):
        if expected in self.rows:
            parent=self.rows[expected]
            assert digest(parent["rows"])==expected
            return parent
        path=ROOT/file
        if not path.exists():
            path=HERE/file
        raw=json.loads(path.read_text(encoding="utf-8-sig"))
        entries=raw if isinstance(raw,list) else raw.get("parents",raw.get("cells"))
        def rows(c):
            return c.get("rows",c.get("rows_hex",[]))
        capture=index
        c=entries[index] if index<len(entries) else None
        if expected and (c is None or digest(rows(c))!=expected):
            capture,c=next((i,v) for i,v in enumerate(entries) if digest(rows(v))==expected)
        parent={key:c[key] for key in ("n","k","d","credit","url","provenance","listing") if key in c}
        parent.update(rows=rows(c),source=str(file).replace("\\","/"),source_index=index,index_at_capture=capture)
        self.rows[digest(parent["rows"])]=parent
        return parent

    def save(self):
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows,indent=1,sort_keys=True)+"\n",encoding="utf-8")
        for attempt in range(10):
            try:
                tmp.replace(self.path)
                return
            except PermissionError:
                if attempt==9:
                    raise
                time.sleep(.15*(attempt+1))
