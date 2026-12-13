"""Download the survey's public 'Preliminary Results' reports (one a month) from its reports archive."""
import re, subprocess, time, json, sys
from pathlib import Path
base = "https://data.sca.isr.umich.edu/"
out = Path("/tmp/prelim"); idx = []
MONTHS = "January February March April May June July August September October November December".split()
for year in range(1991, 2027):
    f = out / "years" / f"{year}.html"
    if not f.exists():
        subprocess.run(["curl", "-sS", "-m", "40", "-o", str(f), f"{base}reports.php?year={year}"], check=False); time.sleep(0.4)
    s = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    for h, t in re.findall(r'<a[^>]+href="fetchdoc\.php\?docid=(\d+)"[^>]*>(.*?)</a>', s, flags=re.S):
        t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip()
        m = re.match(r"(\w+) Preliminary Results", t)
        if m and m.group(1) in MONTHS:
            idx.append(dict(year=year, month=MONTHS.index(m.group(1)) + 1, docid=int(h), title=t))
print(len(idx), "preliminary reports listed")
by_year = {}
for r in idx: by_year[r["year"]] = by_year.get(r["year"], 0) + 1
print(by_year)
json.dump(idx, open(out / "index.json", "w"))
if "--download" in sys.argv:
    for r in idx:
        p = out / "pdf" / f"{r['year']}-{r['month']:02d}_{r['docid']}.pdf"
        if p.exists() and p.stat().st_size > 2000: continue
        subprocess.run(["curl", "-sS", "-m", "60", "-o", str(p), f"{base}fetchdoc.php?docid={r['docid']}"], check=False)
        time.sleep(0.4)
    print("downloaded", len(list((out / "pdf").glob("*.pdf"))))
