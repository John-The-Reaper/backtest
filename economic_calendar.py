"""Public official schedules. Dates only; no inferred hours or consensus."""

import asyncio
import calendar
import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.request import Request, urlopen

FOMC_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
ISM_URL = "https://www.ismworld.org/supply-management-news-and-reports/reports/rob-report-calendar"
MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): number for number, name in enumerate(calendar.month_abbr) if name})


def _text(html: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def parse_fomc(html: str, *, start: date, end: date) -> list[dict]:
    headings = list(re.finditer(r"<h4\b[^>]*>(.*?)</h4>", html, flags=re.IGNORECASE | re.DOTALL))
    years = set()
    rows = []
    for index, heading in enumerate(headings):
        year_match = re.fullmatch(r"(\d{4}) FOMC Meetings", _text(heading[1]))
        if not year_match:
            continue
        year = int(year_match[1])
        if year not in range(start.year, end.year + 1):
            continue
        section = html[heading.end():headings[index + 1].start() if index + 1 < len(headings) else len(html)]
        months = re.findall(r'<div\b[^>]*class="[^"]*fomc-meeting__month[^\"]*"[^>]*>(.*?)</div>', section, re.IGNORECASE | re.DOTALL)
        dates = re.findall(r'<div\b[^>]*class="[^"]*fomc-meeting__date[^\"]*"[^>]*>(.*?)</div>', section, re.IGNORECASE | re.DOTALL)
        if len(months) != len(dates) or not dates:
            raise ValueError("FOMC schedule structure changed")
        for month_html, days_html in zip(months, dates, strict=True):
            month = _text(month_html).split("/")[-1].lower()
            date_text = _text(days_html).replace("–", "-")
            if "notation vote" in date_text.lower():
                continue
            days = re.fullmatch(r"\d{1,2}(?:-(\d{1,2}))?\*?", date_text)
            if month not in MONTHS or days is None:
                raise ValueError("FOMC meeting-date format changed")
            day = int(days[1] or date_text.rstrip("*"))
            scheduled = date(year, MONTHS[month], day)
            years.add(year)
            if start <= scheduled <= end:
                rows.append({"key": f"fomc:{scheduled}", "date": scheduled, "name": "FOMC · meeting final day",
                             "source": "Federal Reserve schedule", "source_url": FOMC_URL})
    if not set(range(start.year, end.year + 1)) <= years:
        raise ValueError("Requested FOMC year is not covered by the published schedule")
    return sorted({row["key"]: row for row in rows}.values(), key=lambda row: row["date"])


class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
        elif tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.cells:
            self.rows.append(self.cells)


def parse_ism(html: str, *, start: date, end: date) -> list[dict]:
    parser = _Table()
    parser.feed(html)
    years = set()
    result = []
    for cells in parser.rows:
        if len(cells) != 3:
            continue
        match = re.fullmatch(r"([A-Za-z]+) (\d{4})", cells[0])
        if not match or match[1].lower() not in MONTHS:
            continue
        year = int(match[2])
        for cell, name in zip(cells[1:], ("Manufacturing", "Services"), strict=True):
            days = re.fullmatch(r"(\d{1,2})\s*\*{0,3}", cell)
            if not days:
                raise ValueError("ISM release-date table changed")
            scheduled = date(year, MONTHS[match[1].lower()], int(days[1]))
            if start <= scheduled <= end:
                result.append({"key": f"ism_{name.lower()}:{scheduled}", "date": scheduled,
                               "name": f"ISM {name} PMI", "source": "ISM published schedule", "source_url": ISM_URL})
        years.add(year)
    if not set(range(start.year, end.year + 1)) <= years:
        raise ValueError("Requested ISM year is not covered by the published schedule")
    return sorted(result, key=lambda row: (row["date"], row["name"]))


def _fetch_html(url: str) -> str:
    request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1", "Accept": "text/html"})
    with urlopen(request, timeout=15) as response:
        html = response.read(2_000_001)
        if len(html) > 2_000_000:
            raise ValueError("Official schedule exceeds expected size")
        return html.decode("utf-8")


class OfficialCalendarClient:
    def __init__(self, *, transport: Callable[[str], str] = _fetch_html):
        self.transport = transport

    async def fetch(self, source: str, *, start: date, end: date) -> list[dict]:
        if start > end or (end - start).days > 366:
            raise ValueError("Invalid calendar window")
        url, parser = {"fomc": (FOMC_URL, parse_fomc), "ism": (ISM_URL, parse_ism)}[source]
        html = await asyncio.to_thread(self.transport, url)
        rows = parser(html, start=start, end=end)
        fetched_at = datetime.now(UTC)
        return [{**row, "fetched_at": fetched_at} for row in rows]
