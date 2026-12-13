"""Read the preliminary inflation expectations out of the text of the survey's preliminary reports.

Rule-based, no use of the final value in choosing among numbers. Every sentence
that mentions inflation or prices with a percentage is kept in the output so
that the extraction can be checked by reading.
"""
import re, subprocess, json, sys
from pathlib import Path
import pandas as pd

MONTHS = "January February March April May June July August September October November December".split()
ABBR = [m[:3] for m in MONTHS]
SHORT = r"year[- ]?ahead|next year|next 12 months|next twelve months|coming year|near[- ]?term|short[- ]?term|short[- ]?run|\bone[- ]year|\b12[- ]month|during the year"
LONG = r"\bfive[- ]years?|\b5[- ]years?|long[- ]?term|long[- ]?run|longer[- ]?term|longer[- ]?run|\bfive to ten|\b5 to 10|\b5-10|next decade"
OTHER = (r"last month|a month ago|month ago|prior month|previous month|month earlier|last year|a year ago|year ago|year earlier|"
         r"prior year|previous year|months ago|years ago|last (?:%s)|since|average|averaged|peak|quarter|"
         r"in (?:late |early |mid-?)?(?:%s)\b" % ("|".join(MONTHS), "|".join(MONTHS)))


def text_of(pdf):
    t = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, errors="replace").stdout
    t = t.replace("’", "'").replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", " - ")
    t = re.sub(r"-\n(?=[a-z])", "", t)
    return re.sub(r"\s+", " ", t)


def sentences(t):
    # split on a full stop followed by a space and a capital; keeps decimals whole
    return re.split(r"(?<=[a-z%\)\d])\.\s+(?=[A-Z\"])", t)


def numbers(sentence, month):
    """Percentages in a sentence with a verdict: current reading or another period's."""
    cur = MONTHS[month - 1]
    out = []
    for m in re.finditer(r"(\d{1,2}\.\d)\s?%", sentence):
        v = float(m.group(1))
        before = sentence[max(0, m.start() - 45):m.start()]
        after = sentence[m.end():m.end() + 45]
        after_clause = re.split(r"[,;()]| and | but | to \d| from | above | below | between | than | versus | compared | after | before | following | although | while | which | as ", after)[0]
        before_clause = re.split(r"[,;()]", before)[-1]
        other_after = re.search(OTHER, after_clause, flags=re.I)
        if other_after and re.search(r"\b%s\b" % cur, re.split(r"[,;()]", after)[0]):   # "in early January", "in August and September" = current
            other_after = None
        if other_after and other_after.group(0).lower() in ("since",):
            other_after = None                                    # "highest since ..." describes the current reading
        from_before = re.search(r"\b(from|above|below|than|versus|vs\.?|compared (?:to|with)|exceed(?:s|ed|ing)?|the)\s*$", before_clause.strip() + " ", flags=re.I) \
            and re.search(r"\b(from|above|below|than|versus|compared (?:to|with)|exceed(?:s|ed|ing)?)\s+(?:the\s+)?(?:\w+\s+)?$", before_clause, flags=re.I)
        context = re.sub(r"inflation[- ]adjusted", "", sentence[max(0, m.start() - 70):m.start()], flags=re.I)
        OFF = r"income|wage|expenditure|consumption|spending|CPI|interest rate|mortgage|unemployment|growth rate|at that time|top third|bottom third|households with|among those"
        last_off = [x.end() for x in re.finditer(OFF, context, flags=re.I)]
        last_on = [x.end() for x in re.finditer(r"inflation|price", context, flags=re.I)]
        ahead = re.split(r"[,;]", re.sub(r"inflation[- ]adjusted", "X", sentence[m.end():m.end() + 60], flags=re.I))[0]
        off_topic = (last_off and (not last_on or last_off[-1] > last_on[-1])) or re.search(r"income|consumption|expenditure|among (?:upper|lower|those|households)|in inflation", ahead, flags=re.I)
        possessive = re.search(r"(?:(?:last|prior|previous|past) (?:\w+ )?(?:month|year|%s)s?'s?|(?:%s)'s|recorded|peak of|lows? of|highs? of|average of|range of)\s+(?:\w+\s+){0,3}$" % ("|".join(MONTHS), "|".join(MONTHS)),
                               before_clause + " ", flags=re.I)
        role = "other" if (other_after or from_before or possessive) else ("off" if off_topic else "current")
        out.append((m.start(), v, role))
    return out


def horizon_at(sentence, pos, default=None):
    """Horizon phrase right after the number ("2.9% over the next five years"); else the keyword
    nearest before it in the same clause; else the first one after it; else the default."""
    start = max(sentence.rfind(";", 0, pos), 0)
    end = sentence.find(";", pos); end = len(sentence) if end < 0 else end
    after = re.split(r",", sentence[pos:min(end, pos + 60)])[0]
    m = re.search(r"%\s*(?:\([^)]*\)\s*)?(?:annual |median )?(?:inflation rate |rate )?(?:over|during|for|in|across) (?:the )?(?:next |coming )?(?:(year ahead|year|12 months|twelve months)|(five years|5 years|long term|long run|five to ten|5 to 10|5-10))", after, flags=re.I)
    if m:
        return "short" if m.group(1) else "long"
    sentence, pos = sentence[start:end], pos - start
    last = None
    for m in re.finditer("(%s)|(%s)" % (SHORT, LONG), sentence, flags=re.I):
        if m.start() < pos:
            last = "short" if m.group(1) else "long"
        elif last is None:
            return "short" if m.group(1) else "long"
    return last or default


def parse(pdf, year, month):
    t = text_of(pdf)
    found = {"short": [], "long": []}
    kept = []
    for s in sentences(t):
        if not re.search(r"inflation|price", s, flags=re.I) or not re.search(r"\d\.\d\s?%", s):
            continue
        if not re.search(r"inflation|prices? (?:increase|expectation|rise|change)|expected (?:rate|change)", s, flags=re.I):
            continue
        nums = numbers(s, month)
        kept.append(s.strip())
        for pos, v, role in nums:
            if role != "current":
                continue
            h = horizon_at(s, pos, default="short" if re.search(r"inflation", s, flags=re.I) else None)
            if h:
                found[h].append(v)
    return found, kept, len(t)


if __name__ == "__main__":
    idx = json.load(open("/tmp/prelim/index.json"))
    rows = []
    for r in idx:
        pdf = Path(f"/tmp/prelim/pdf/{r['year']}-{r['month']:02d}_{r['docid']}.pdf")
        if not pdf.exists() or pdf.stat().st_size < 2000:
            continue
        found, kept, n = parse(pdf, r["year"], r["month"])
        rows.append(dict(month=f"{r['year']}-{r['month']:02d}", docid=r["docid"], chars=n,
                         prelim_1yr=found["short"][0] if found["short"] else None, n_1yr=len(set(found["short"])),
                         prelim_5yr=found["long"][0] if found["long"] else None, n_5yr=len(set(found["long"])),
                         sentences=" || ".join(kept)))
    d = pd.DataFrame(rows)
    d.to_csv("/tmp/prelim/parsed.csv", index=False)
    print(len(d), d.prelim_1yr.notna().sum(), d.prelim_5yr.notna().sum(), (d.chars < 500).sum())
