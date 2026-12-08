"""Bank per-source coverage, replay digests and all witnesses from the binary completion runs."""
from collections import Counter
from hashlib import sha256
import json

from audit import HERE


def main():
    catalog=HERE/"doubly_even_catalog.json"
    bank=json.loads(catalog.read_text()) if catalog.exists() else {}
    for f in sorted(HERE.glob("doubly_even_[0-9]*.json")):
        data=f.read_bytes()
        r=json.loads(data)
        counts=Counter()
        for trial in r["trials"]:
            counts.update(trial["attempts"])
        bank[f.name]=dict(parents=len(r["trials"]),tested=sum(counts.values()),counts=counts,
                          sha256=sha256(data).hexdigest(),cells=r["cells"])
    catalog.write_text("{\n"+",\n".join(" "+json.dumps(k)+": "+json.dumps(bank[k],separators=(",",":"))
                                    for k in sorted(bank))+"\n}\n")
    print(len(bank),sum(r["tested"] for r in bank.values()),sum(len(r["cells"]) for r in bank.values()))


if __name__=="__main__":
    main()
