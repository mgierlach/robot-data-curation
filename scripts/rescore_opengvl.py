"""Re-parse stored raw outputs with the current parser (no re-inference)."""
import json, sys
from pathlib import Path
from robot_data_curation.progress import parse, voc
for f in sys.argv[1:] or Path("results/opengvl").glob("*.jsonl"):
    L = [json.loads(l) for l in open(f)]
    for r in L:
        fe = 1 + 15 * r["shots"]
        r["pred"] = parse(r["raw"], fe, len(r["order"])); r["parsed"] = sum(p is not None for p in r["pred"])
        r["voc"] = voc(r["pred"], r["order"])
    Path(f).write_text("".join(json.dumps(r) + "\n" for r in L)); print(f, len(L))
