import json, subprocess, time
from pathlib import Path
out = Path("/tmp/prelim"); idx = json.load(open(out / "index.json"))
for r in reversed(idx):
    p = out / "pdf" / f"{r['year']}-{r['month']:02d}_{r['docid']}.pdf"
    if p.exists(): continue
    tmp = p.with_suffix(".part")
    subprocess.run(["curl", "-sS", "-m", "60", "-o", str(tmp), f"https://data.sca.isr.umich.edu/fetchdoc.php?docid={r['docid']}"], check=False)
    if tmp.exists() and not p.exists(): tmp.rename(p)
    time.sleep(0.4)
