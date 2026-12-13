"""The survey's preliminary mid-month reading, and what it says about the final one.

The Surveys of Consumers publish a preliminary reading in the middle of the
month and a final one at its end. The public reports archive
(data.sca.isr.umich.edu/reports.php) holds every "Preliminary Results" report
since 1991, and each report states the preliminary inflation expectations in
its text. This module

  - lists and downloads those reports (`list_reports`, `download_reports`),
  - reads the one-year and five-year readings out of the text with rules that
    never look at the final value (`parse_report`, `parse_all`), keeping the
    source sentences so that the reading can be audited,
  - forecasts the final reading from the preliminary one and a filter's
    estimate of the signal (`combine`).

If the monthly median is a signal plus sampling error with variance r, and the
preliminary holds a share phi of the month's respondents, the rest of the
sample is a fresh draw around the signal. With a prior for the signal of mean
m and variance P (the filter's forecast before any answer of the month), the
forecast of the final reading is

    preliminary + (1 - phi) * (1 - K) * (m - preliminary),   K = P / (P + r / phi).

No coefficient is estimated. The survey's data are under CC BY-NC-ND for
researchers: keep the extracted series out of anything redistributed.
"""

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE = "https://data.sca.isr.umich.edu/"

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


def parse_text(t, month):
    """Readings stated for the current month, by horizon, and the sentences read."""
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
    return found, kept


def list_reports(cache_dir: Path, first_year: int = 1991, last_year: Optional[int] = None,
                 pause: float = 0.4) -> List[Dict]:
    """The archive's "<Month> Preliminary Results" entries: year, month, document id."""
    cache_dir = Path(cache_dir); (cache_dir / "years").mkdir(parents=True, exist_ok=True)
    last_year = last_year or pd.Timestamp.today().year
    found = []
    for year in range(first_year, last_year + 1):
        page = cache_dir / "years" / f"{year}.html"
        if not page.exists():
            subprocess.run(["curl", "-sS", "-m", "40", "-o", str(page), f"{BASE}reports.php?year={year}"], check=False)
            time.sleep(pause)
        html = page.read_text(encoding="utf-8", errors="replace") if page.exists() else ""
        found += entries_of(html, year)
    return found


def entries_of(html: str, year: int) -> List[Dict]:
    out = []
    for docid, title in re.findall(r'<a[^>]+href="fetchdoc\.php\?docid=(\d+)"[^>]*>(.*?)</a>', html, flags=re.S):
        title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", title)).strip()
        m = re.match(r"(\w+) Preliminary Results", title)
        if m and m.group(1) in MONTHS:
            out.append(dict(year=year, month=MONTHS.index(m.group(1)) + 1, docid=int(docid)))
    return out


def report_path(cache_dir: Path, entry: Dict) -> Path:
    return Path(cache_dir) / "pdf" / f"{entry['year']}-{entry['month']:02d}_{entry['docid']}.pdf"


def download_reports(cache_dir: Path, entries: List[Dict], pause: float = 0.4) -> int:
    """Fetch the reports not yet in the cache, one at a time."""
    (Path(cache_dir) / "pdf").mkdir(parents=True, exist_ok=True)
    n = 0
    for e in entries:
        p = report_path(cache_dir, e)
        if p.exists() and p.stat().st_size > 2000:
            continue
        subprocess.run(["curl", "-sS", "-m", "60", "-o", str(p), f"{BASE}fetchdoc.php?docid={e['docid']}"], check=False)
        time.sleep(pause); n += 1
    return n


# Readings set after reading the report, where the rules pick another period's
# number or none. None removes a value the rules got wrong and the report does not give.
BY_HAND = {
    ("2006-02", "prelim_1yr"): 3.0,    # "fell to 3.0% in January and remained at that same level in early February"
    ("2011-12", "prelim_1yr"): 3.1,    # the rules took the 10.2% of March 1980
    ("2021-02", "prelim_5yr"): 2.7,    # "matched January's 2.7%"
    ("2014-08", "prelim_5yr"): None,   # the 1.2% is expected home price appreciation
}


def release_day(text: str, year: int, month: int) -> float:
    """Day of the month on the report's date line (the first date of the report's own month and year)."""
    days = re.findall(r"\b%s\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+%d\b" % (MONTHS[month - 1], year), text)
    days = [int(d) for d in days if 1 <= int(d) <= 31]
    return float(days[0]) if days else np.nan


def parse_all(cache_dir: Path, entries: List[Dict]) -> pd.DataFrame:
    """One row per report: the two readings, how they were set, and the sentences they came from."""
    rows = []
    for e in entries:
        pdf = report_path(cache_dir, e)
        if not pdf.exists() or pdf.stat().st_size < 2000:
            continue
        text = text_of(pdf)
        found, kept = parse_text(text, e["month"])
        rows.append(dict(month=f"{e['year']}-{e['month']:02d}", docid=e["docid"],
                         release_day=release_day(text, e["year"], e["month"]),
                         prelim_1yr=found["short"][0] if found["short"] else np.nan,
                         prelim_5yr=found["long"][0] if found["long"] else np.nan,
                         source="report text, by rule", sentences=" || ".join(kept)))
    d = pd.DataFrame(rows).set_index("month")
    for (month, column), value in BY_HAND.items():
        if month in d.index:
            d.loc[month, column] = np.nan if value is None else value
            d.loc[month, "source"] = "report text, read by hand"
    return d


def load_preliminary(raw_dir: Path) -> pd.DataFrame:
    """The parsed readings, indexed by month."""
    d = pd.read_csv(Path(raw_dir) / "surveys" / "michigan" / "michigan_preliminary_readings.csv", index_col=0)
    d.index = pd.PeriodIndex(d.index, freq="M")
    return d[["prelim_1yr", "prelim_5yr", "release_day"]]


def combine(preliminary, prior_mean, prior_gain, sampling_variance, phi=0.6):
    """Forecast of the final reading, and the weight put on the prior.

    prior_gain is the filter's gain for a full month's sample, K = P / (P + r),
    from which the prior variance P of the signal is recovered.
    """
    P = prior_gain * sampling_variance / (1 - prior_gain)
    K = P / (P + sampling_variance / phi)
    weight = (1 - phi) * (1 - K)
    return preliminary + weight * (prior_mean - preliminary), weight
