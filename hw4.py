"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================


# V8 student region. The experiment driver places these definitions into the starter.
from itertools import groupby
from statistics import quantiles

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


SPLITTER_OPTIONS = {
    "chunk_size": 1500,
    "chunk_overlap": 200,
    "separators": ["\n\n", "\n", " ", ""],
    "keep_separator": True,
    "is_separator_regex": False,
    "add_start_index": False,
    "strip_whitespace": True,
}
BM25_OPTIONS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
B0_SPLITTER = RecursiveCharacterTextSplitter(**SPLITTER_OPTIONS, length_function=len)
TYPE_WEIGHTS = {"annual_report": 1/16, "earnings_call": 1/8, "research_report": 1/8}
YEAR_WEIGHT = 1/8
EXPERIMENT_CONFIG = {
    "version": "V8", "parent": "V7", "parser": "lxml",
    "text": "DOM tables replaced by caption and row/column-labelled original values; get_text() elsewhere",
    "splitter": {"class": "RecursiveCharacterTextSplitter", **SPLITTER_OPTIONS, "length_function": "len"},
    "index": {"class": "BM25Okapi", **BM25_OPTIONS, "scope": "all chunk bodies"},
    "tokenizer": "lower().split()", "tie_break": "original corpus/chunk order",
    "top_k": 5, "parse_enabled": True, "abstention": True, "abstention_policy": "conservative full-corpus availability gate",
    "two_issuer_selection": "reserve two per matched issuer, fill by V5 order",
    "row_preference": {"weight": 0.25, "aggregation": "one qualifying cell per chunk"},
    "year_preference": {"weight": YEAR_WEIGHT, "table": 1.0, "prose": 0.5, "aggregation": "maximum",
                        "scale": "same candidate raw BM25 P90 minus P10", "report_year_used": False},
    "type_preference": {"weights": TYPE_WEIGHTS, "scale": "candidate P90 minus P10, inclusive deciles",
                        "missing_type_or_subject": "zero bonus"},
    "metadata_filters": ["exact issuer identity; global fallback on incomplete or ambiguous match"], "query_expansion": False,
}


def _cell_text(cell) -> str:
    # Folding HTML layout whitespace preserves non-breaking numeric separators.
    return re.sub(r"[ \t\r\n\f]+", " ", cell.get_text()).strip()


def _span(cell, attribute, default=1) -> int:
    try:
        value = int(cell.get(attribute, default))
    except (ValueError, TypeError):
        return 1
    return max(0, value)


def _group_grid(rows):
    """Resolve cell spans inside one HTML row group. Slots retain the original Tag."""
    grid = [{} for _ in rows]
    for i, row in enumerate(rows):
        column = 0
        for cell in row.find_all(["td", "th"], recursive=False):
            while column in grid[i]:
                column += 1
            width = min(1000, max(1, _span(cell, "colspan")))
            height = _span(cell, "rowspan") or len(rows) - i
            for slots in grid[i:min(len(rows), i + height)]:
                for j in range(column, column + width):
                    slots[j] = cell
            column += width
    return grid


def _row_lines(label, fields):
    """Wrap between cells only. Preserve an indivisible overlength field verbatim."""
    line = label
    has_field = False
    for field in fields:
        candidate = " | ".join(part for part in (line, field) if part)
        if has_field and len(candidate) > MAX_LINE_CHARS:
            yield line
            candidate = " | ".join(part for part in (label, field) if part)
        line = candidate
        has_field = True
    if line:
        yield line


def table_to_text(table_html: str) -> str:
    table = BeautifulSoup(table_html, "lxml").find("table")
    if table is None:
        return ""
    for br in table.find_all("br"):
        br.replace_with(" ")
    caption = table.find("caption", recursive=False)
    lines = [_cell_text(caption)] if caption else []
    rows = [row for row in table.find_all("tr") if row.find_parent("table") is table]
    headers = {}
    seen_body = False
    for _, group in groupby(rows, key=lambda row: id(row.parent)):
        group_rows = list(group)
        for row, slots in zip(group_rows, _group_grid(group_rows)):
            cells = row.find_all(["td", "th"], recursive=False)
            if not cells:
                continue
            implicit_header = (not seen_body and len(cells) > 1 and
                               all(c.name == "th" and c.get("scope") != "row" for c in cells))
            if row.parent.name == "thead" or implicit_header:
                lines.append(" | ".join(_cell_text(c) for c in cells if _cell_text(c)))
                for col, cell in slots.items():
                    name = _cell_text(cell)
                    path = headers.setdefault(col, [])
                    if name and (not path or path[-1] != name):
                        path.append(name)
                continue

            seen_body = True
            # A colspan group title appears once. For a merged value, attach the
            # covered column headings to that one value without inventing others.
            row_labels, fields = [], []
            for _, indexes in groupby(sorted(slots), key=lambda c: id(slots[c])):
                columns = list(indexes)
                cell = slots[columns[0]]
                value = _cell_text(cell)
                if columns[0] == 0 or cell.get("scope") in ("row", "rowgroup"):
                    row_labels.append(value)
                    continue
                names = list(dict.fromkeys(" / ".join(headers.get(c, [])) for c in columns))
                header = " / ".join(n for n in names if n)
                fields.append(f"{header}: {value}".rstrip() if header else value)
            lines.extend(_row_lines(" / ".join(label for label in row_labels if label), fields))
    return "\n".join(line for line in lines if line)


def report_metadata(file_name: str, soup: BeautifulSoup) -> dict:
    heading = soup.find("h1")
    if heading is None:
        raise ValueError(f"Missing company heading in {file_name}")
    company = heading.get_text(" ", strip=True)
    # The call and review headings put the listing/ticker in a final parenthesis.
    company = re.sub(r"\s+\((?:[A-Z0-9.\-]+:\s*)?[A-Z0-9.\-]+\)$", "", company)
    next_heading = heading.find_next(["p", "h2"])
    candidates = [tag.get_text(" ", strip=True) for tag in (next_heading, soup.title) if tag]
    patterns = (
        ("annual_report", r"\bannual\s+report\s+(?:FY\s*)?(\d{4})\b"),
        ("earnings_call", r"\b(?:full\s+year\s+|FY\s*)(\d{4})\s+earnings\s+(?:conference\s+)?call\b"),
        ("research_report", r"\bFY\s*(\d{4})\s+results\s+review\b"),
    )
    for title in candidates:
        for doc_type, pattern in patterns:
            match = re.search(pattern, title, flags=re.I)
            if match:
                return {"source": file_name, "company": company,
                        "fiscal_year": int(match[1]), "doc_type": doc_type}
    raise ValueError(f"Unrecognised report heading in {file_name}")


def chunk_document(file_name: str, html: str) -> list[Document]:
    soup = BeautifulSoup(html, "lxml")
    metadata = report_metadata(file_name, soup)
    for table in soup.find_all("table"):
        if table.parent is not None and table.find_parent("table") is None:
            table.replace_with("\n" + table_to_text(str(table)) + "\n")
    return [Document(page_content=part, metadata=metadata)
            for part in B0_SPLITTER.split_text(soup.get_text())]


# Names are read from grammatical roles in the question, including unseen issuers.
# Preserve spelling inside a name; case and legal suffixes are handled by the caller.
_NAME_WORD = r"[\w]+(?:[.’'&-][\w]+)*\.?"
_NAME_TOKEN = re.compile(rf"{_NAME_WORD}|&")
_ROLE_END = set("""at in on as for from during under per than versus vs by with to according
    reported report reporting generate generated hold held have has had announce announced
    record recorded disclose disclosed spend spent pay paid earn earned post posted show
    deliver delivered incur incurred issue issued achieve achieved forecast forecasts estimate
    estimates expect expects provide provided recommend recommends rate rated headquartered
    based listed located founded audited compared versus which who whose when what how was were is are
    its their the a an fiscal year did does do give gave set say said book booked""".split())
_NOT_NAMES = set("""how what who where when which whose why between compare according during
    at on in as for by from the a an of did does do is are was were has have had
    usd eur gbp hk hkd fy q1 q2 q3 q4 ceo cfo chief executive financial officer
    december january february march april may june july august september october november
    revenue net operating income earnings annual report consolidated balance sheet""".split())


def _leading_issuer(fragment):
    fragment = re.sub(r"^\s*(?:the\s+)?", "", fragment, flags=re.I)
    words = []
    end = 0
    for m in _NAME_TOKEN.finditer(fragment):
        gap = fragment[end:m.start()]
        word = m.group()
        if gap.strip() and not (gap.strip() == "," and word.rstrip(".").lower() in LEGAL_SUFFIXES):
            break
        token = re.sub(r"'s$", "", word, flags=re.I)
        folded = token.rstrip(".").casefold()
        if (folded in _ROLE_END or re.fullmatch(r"(?:fy|q)?\d{1,4}", folded)
                or (not words and (folded in _NOT_NAMES or folded in {"&", "and"}))):
            break
        words.append(token)
        end = m.end()
        if word != token or fragment[end:end+1] == "'":
            break
    return " ".join(words).strip(" .") if words else ""


def _proper_names(text):
    # Capitalization is a fallback for single names when no reliable syntactic slot exists.
    token = r"[A-Z][\w]*(?:[-.'’&][\w]+)*\.?"
    pattern = rf"(?<![\w'-]){token}(?:\s+(?:(?:of|the|&|and)\s+)?{token})*"
    names = []
    for match in re.finditer(pattern, text):
        words = match.group().split()
        while words and words[0].strip(".").lower() in _NOT_NAMES:
            words.pop(0)
        if not words:
            continue
        candidate = _leading_issuer(" ".join(words))
        if candidate and not re.fullmatch(r"(?:FY|Q)\d+", candidate, re.I):
            names.append(candidate)
    return names


def _comparison_marker(text):
    return re.search(r"\b(?:or|versus|vs\.?)\s+|\b(?:between|compare|of the two)\b.+?\band\s+", text, re.I)


def _question_companies(text):
    marker = _comparison_marker(text)
    if marker or re.search(r"^of .+? and .+?, which\b", text, re.I):
        parts = re.split(r"\s+\b(?:or|versus|vs\.?)\s+|\s+and\s+", text, flags=re.I)
        if len(parts) >= 2:
            # Prefer the choice after a colon, or the explicit comparison construction.
            left = re.split(r":|\b(?:between|compare|of the two|of)\s+", parts[-2], flags=re.I)[-1].strip()
            candidates = _proper_names(left)
            first = _leading_issuer(left) if left != parts[-2].strip() else ""
            first = first or (candidates[-1] if candidates else "")
            second = _leading_issuer(parts[-1])
            if first or second:
                return [n for n in (first, second) if n]

    # A named source can be the speaker, broker, or auditor rather than the issuer.
    text = re.sub(r"\baccording to\s+[^,;]+[,;]\s*", "", text, flags=re.I)
    patterns = (
        r"\b(?:forecast(?:s|ed)?|estimat(?:e|es|ed)|target price|price target|rating|recommendation|results review|coverage)\b[^,;?!]{0,100}?\b(?:for|on|of)\s+",
        r"\b(?:assign(?:s|ed)?|giv(?:e|es)|gave|issued?)\b[^,;?!]{0,60}?\bto\s+",
        r"\b(?:audited|auditing|auditor (?:of|for)|audit opinion (?:on|for)|coverage of)\s+",
    )
    if re.search(r"\b(?:rating|price target|target price)\b", text, re.I):
        patterns += (r"\b(?:give|gave|rate[ds]?)\s+",)
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            name = _leading_issuer(text[match.end():])
            if name:
                return [name]
    # Possessive noun phrase. A clause boundary also supports lower-case names.
    for m in re.finditer(r"(?<=\w)'s\b|(?<=s)'(?=\s)", text, re.I):
        left = text[:m.start()]
        slot = re.split(r"[,;:?]|\b(?:was|were|is|are|did|does|at|about|on|by|for|of|to|from)\s+", left, flags=re.I)[-1]
        props = _proper_names(slot)
        name = props[-1] if props else _leading_issuer(slot.strip())
        if name and name.lower() not in {"it", "company", "broker", "analyst", "management"}:
            return [name]
    for pattern in (r"\b(?:did|does|has|had)\s+", r"\b(?:at|for|of|about|by|to)\s+",
                    r"\b(?:is|was|were|are)\s+"):
        for m in re.finditer(pattern, text, re.I):
            rest = text[m.end():]
            name = _leading_issuer(rest)
            if name and (name[0].isupper() or re.search(
                    r"\b(?:report|generate|hold|disclose|headquartered|based|located|founded)\b",rest,re.I)):
                return [name]
    names = _proper_names(text)
    return names if len(names) == 1 else []


def parse_query(question: str) -> dict:
    text = unicodedata.normalize("NFKC", question).strip() if isinstance(question, str) else ""
    text = text.replace("’", "'").replace("‘", "'")
    years = set(re.findall(r"(?<![\w])(?:FY\s*[-']?\s*)?((?:19|20)\d{2})(?!\d)", text, re.I))
    year = int(next(iter(years))) if len(years) == 1 else None
    if re.search(r"\b(?:earnings|conference|results|investor|analyst)\s+call\b|\b(?:call transcript|on (?:its|the|their) (?:quarterly )?call)\b", text, re.I):
        kind = "earnings_call"
    elif re.search(r"\b(?:broker(?:age)?|sell.side|analyst(?:s|'s)?|research report|results review|"
                   r"price target|target price|investment rating|rating|recommendation|"
                   r"(?:revis(?:ed|ion)|previous|consensus) (?:forecast|estimate)|"
                   r"forecast(?:s|ed)? (?:for|by)|(?:equity research|securities) forecast)\b", text, re.I):
        # A credit rating is an issuer fact unless the question explicitly requests a broker view.
        credit = re.search(r"\bcredit rating\b", text, re.I)
        kind = "annual_report" if credit and not re.search(r"\b(?:broker|analyst|research)\b",text,re.I) else "research_report"
    else:
        kind = "annual_report"
    return {"companies": _question_companies(text), "fiscal_year": year, "doc_type": kind}


def build_index(chunks: list[Document]) -> tuple:
    tokens = [chunk.page_content.lower().split() for chunk in chunks]
    model = BM25Okapi(tokens, **BM25_OPTIONS) if any(tokens) else None
    return chunks, model


# Keep legal form separate from the substantive words. Only terminal legal forms
# may be removed; internal words such as "Corporation" stay part of the identity.
_LEGAL_ENDING = re.compile(r"(?:^|[\s,]+)(incorporated|inc|corporation|corp|limited|ltd|"
                           r"company|co|p\.?l\.?c|l\.?l\.?c|l\.?l\.?p)\.?\s*$")
_LEGAL_ALIASES = {"incorporated":"inc", "corporation":"corp", "limited":"ltd", "company":"co"}


def _issuer_identity(name):
    base = unicodedata.normalize("NFKC", name).casefold().strip()
    base = re.sub(r"[‐‑–—]", "-", base).replace("’", "'")
    forms = []
    while match := _LEGAL_ENDING.search(base):
        suffix = match[1].replace(".", "")
        forms.insert(0, _LEGAL_ALIASES.get(suffix, suffix))
        base = base[:match.start()].rstrip(" ,")
    spelling = " ".join(base.strip(" .,").split())
    words = tuple(re.findall(r"[^\W_]+|[&+]", spelling))
    return words, spelling, tuple(forms)


def _issuer_scope(chunks, question):
    names = parse_query(question)["companies"]
    if not names:
        return None, "unparsed"
    # Do not turn one recognized mention in a comparison into a single-issuer query.
    if len(names) < 2 and (_comparison_marker(question) or
                           re.search(r"\b(?:between|compare|compared with|compared to)\b", question, re.I)):
        return None, "incomplete_comparison"
    subjects = {c.metadata.get("company") for c in chunks if c.metadata.get("company")}
    identities = {s: _issuer_identity(s) for s in subjects}
    scope = set()
    for name in names:
        words, spelling, form = _issuer_identity(name)
        if not words:
            return None, "unparsed"
        matches = {s for s, identity in identities.items() if identity[0] == words}
        if not matches:
            return None, "unknown_or_partial"
        # Distinct spellings can collapse under punctuation removal. If both occur,
        # require an explicit spelling to resolve them. Handle conflicting legal forms similarly.
        if len({identities[s][1] for s in matches}) > 1:
            matches = {s for s in matches if identities[s][1] == spelling}
            if not matches:
                return None, "ambiguous"
        forms = {identities[s][2] for s in matches if identities[s][2]}
        if len(forms) > 1:
            if form not in forms:
                return None, "ambiguous"
            matches = {s for s in matches if identities[s][2] == form}
        elif form and forms and form not in forms:
            return None, "unmatched_legal_form"
        if scope.intersection(matches):
            return None, "ambiguous"
        scope.update(matches)
    return scope, "single" if len(names) == 1 else "union"


# Local period evidence is read from the body, never inferred from the report cover.
_PERIOD = r"(?:19|20)\d{2}"
_PERIOD_MARK = re.compile(rf"(?<![\w.,])(?:FY\s*)?(?P<year>{_PERIOD})(?P<flag>[AE])?(?![\w.,]\d|[\w])", re.I)
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE_PREFIX = re.compile(rf"(?:\b\d{{1,2}}\s+{_MONTH}|\b{_MONTH}\s+\d{{1,2}},?|\b{_MONTH})\s+$", re.I)
_PERIOD_PREFIX = re.compile(r"\b(?:in|for|during|through|since|as of|year ended|fiscal year)\s+$", re.I)
_NON_PERIOD = re.compile(r"©|\b(?:copyright|all rights reserved|founded|established in|incorporated in|inception|history of|anniversary|"
                         r"published|publication|release date|report date|date of issue|issued on|announced on|dated|appointed|joined|director since|served since|tenure|born|acquired in)\b", re.I)
_FORECAST = re.compile(r"\b(?:forecast\w*|estimat\w*|guidance|guid\w*|outlook|expect\w*|project(?:ed|ions?)|anticipat\w*)\b", re.I)
_PRIOR = re.compile(r"\b(?:previous(?:ly)?|prior|former|old|original(?:ly)?|before (?:the )?revision)\b", re.I)
_REVISED = re.compile(r"\b(?:revis\w*|rais\w*|lower\w*|updat\w*|new|current)\b", re.I)
_VALUE = re.compile(r"(?:[$€£(+-]|USD\s*|EUR\s*|HKD\s*)*\s*\d", re.I)
_FACT_ANCHOR = re.compile(r"\b(?:revenue|sales|income|margin|profit|loss|cash|asset\w*|liabilit\w*|"
                          r"equity|expense\w*|cost\w*|earning\w*|eps|dividend\w*|borrow\w*|inventory|"
                          r"inventories|capex|repurchas\w*|employee\w*|audited|auditor|guidance|forecast\w*)\b", re.I)
# These words describe the question or units rather than the local line item.
_YEAR_STOP = set("""a an the of to for from at by with and or as in on its was were is are be been
    what which who how much many did does do had has have held hold higher more less than
    company companies report reports reported reporting consolidated financial statements
    year years ended end fiscal quarter december january february march april may june july
    august september october november fy usd hkd eur million millions billion billions
    dollars amount value totalled according during annual call earnings-call conference
    segment generate generated old previous prior new revised forecast estimate guidance""".split())


def _period_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w)>1 and w not in _YEAR_STOP}


def _year_request(question, parsed):
    year = parsed.get("fiscal_year")
    if type(year) is not int:
        return None
    terms = _period_words(_PERIOD_MARK.sub(" ", question))
    for name in parsed.get("companies") or ():
        terms.difference_update(_period_words(name))
    if not terms:
        return None
    outlook = bool(_FORECAST.search(question))
    mode = "prior" if outlook and _PRIOR.search(question) else "forecast" if outlook else "actual"
    return year, mode, terms


def _modes(text, flag, paired_revision=False):
    if flag == "A":
        return ("actual",)
    if flag != "E" and not _FORECAST.search(text):
        return ("actual",)
    if paired_revision:
        return ("forecast", "prior")
    return ("prior",) if _PRIOR.search(text) else ("forecast",)


def _local_periods(text):
    """Yield (year, value regime, lexical terms, strength, original passage)."""
    for line in text.splitlines():
        if "|" in line:
            cells = line.split("|")
            label = cells[0].strip()
            if not label or _NON_PERIOD.search(label):
                continue
            terms = _period_words(label)
            for cell in cells[1:]:
                header, colon, value = cell.partition(":")
                if not colon or not _VALUE.match(value.strip()) or _NON_PERIOD.search(header):
                    continue
                marks = list(_PERIOD_MARK.finditer(header))
                if len(marks) != 1:
                    continue
                m = marks[0]
                # Accept a bare numeric year only as the column label or as part of a period/date.
                prefix, tail = header[:m.start()], header[m.end():]
                plain = not m[0].upper().startswith("FY") and not m["flag"]
                if plain and not (_DATE_PREFIX.search(prefix) or _PERIOD_PREFIX.search(prefix) or
                                  re.fullmatch(r"\s*(?:(?:FY|fiscal year|year|actual|forecast|estimate|prior|current|new)\s*)*",prefix,re.I)):
                    continue
                if plain and re.match(r"\s*(?:%|million\b|billion\b|thousand\b)",tail,re.I):
                    continue
                for mode in _modes(label+" "+header, (m["flag"] or "").upper()):
                    yield int(m["year"]), mode, terms, 1.0, label+" |"+cell
            continue

        for sentence in re.split(r"(?<=[.!?])\s+|;|\b(?:whereas|while)\b|,?\s+and\s+(?=(?:in FY|(?:our |the )?(?:revenue|profit|earnings|margin|income|expenses|sales)\b))", line, flags=re.I):
            if _NON_PERIOD.search(sentence) or not _FACT_ANCHOR.search(sentence):
                continue
            marks = []
            for m in _PERIOD_MARK.finditer(sentence):
                before, after = sentence[:m.start()], sentence[m.end():]
                explicit = m[0].upper().startswith("FY") or bool(m["flag"])
                if not (explicit or _DATE_PREFIX.search(before) or _PERIOD_PREFIX.search(before)):
                    continue
                if re.match(r"\s*(?:%|million\b|billion\b|thousand\b)", after, re.I):
                    continue
                marks.append(m)
            if not marks or len({int(m["year"]) for m in marks}) != 1:
                continue
            # A date alone is not a quantitative statement. Audit opinions may name a firm instead.
            without_dates = sentence
            for mark in reversed(marks):
                without_dates = without_dates[:mark.start()] + " " + without_dates[mark.end():]
            without_dates = re.sub(rf"\b\d{{1,2}}\s+{_MONTH}\b|\b{_MONTH}\s+\d{{1,2}}\b", " ", without_dates, flags=re.I)
            if not re.search(r"(?<!\w)\d", without_dates) and not re.search(r"\baudited\b", sentence, re.I):
                continue
            pair = bool(_REVISED.search(sentence) and re.search(r"\b(?:to\b.+?\bfrom|from\b.+?\bto)\b", sentence, re.I))
            modes = {mode for m in marks for mode in _modes(sentence,(m["flag"] or "").upper(),pair)}
            # Mixed actual/estimate statements with one calendar year are ambiguous in prose.
            if "actual" in modes and len(modes)>1:
                continue
            for mode in sorted(modes):
                yield int(marks[0]["year"]), mode, _period_words(sentence), 0.5, sentence


def _year_match(text, request):
    if request is None:
        return 0.0, ""
    year, mode, asked = request
    best = (0.0, "")
    for found, regime, terms, strength, original in _local_periods(text):
        if found != year or regime != mode:
            continue
        overlap = asked & terms
        if strength == 1.0:
            relevant = bool(terms) and terms <= asked
        else:
            relevant = len(overlap) >= min(2,len(asked)) and 2*len(overlap) >= len(asked)
        if relevant and strength > best[0]:
            best = strength, original
            if strength == 1.0:
                break
    return best


# Local financial vocabulary for the row feature only. BM25 and the parser use their original text.
_ROW_METRICS = {
    "revenue": ("money", ("total revenue", "total sales", "sales revenue", "revenue", "sales")),
    "revenue share": ("percent", ("revenue share", "share of revenue", "percentage of revenue")),
    "revenue growth": ("percent", ("revenue growth rate", "sales growth rate", "revenue growth", "sales growth")),
    "gross profit": ("money", ("gross profit",)),
    "gross margin": ("percent", ("gross profit margin", "gross margin")),
    "operating profit": ("money", ("operating income", "operating profit")),
    "operating margin": ("percent", ("operating profit margin", "operating margin")),
    "net profit": ("money", ("net profit", "net income")),
    "total assets": ("money", ("total assets",)),
    "total liabilities": ("money", ("total liabilities",)),
    "total equity": ("money", ("total equity",)),
    "inventory": ("money", ("inventory", "inventories")),
    "cash balance": ("money", ("cash and cash equivalents", "cash balance")),
    "operating cash flow": ("money", ("net cash from operating activities", "net cash provided by operating activities",
                                      "operating cash flow")),
    "receivables": ("money", ("accounts receivable",)),
    "net receivables": ("money", ("net accounts receivable", "accounts receivable net")),
    "borrowings": ("money", ("total borrowings", "borrowings")),
    "capital expenditure": ("money", ("capital expenditure", "capital expenditures", "capex")),
    "employees": ("count", ("employee headcount", "number of employees", "employees", "headcount")),
    "basic eps": ("per_share", ("basic earnings per share", "basic eps")),
    "diluted eps": ("per_share", ("diluted earnings per share", "diluted eps")),
}
_ROW_ALIAS = {alias:key for key, (_, aliases) in _ROW_METRICS.items() for alias in aliases}
_ROW_PHRASE = re.compile(r"\b(?:" + "|".join(sorted(_ROW_ALIAS, key=len, reverse=True)) + r")\b")
_ROW_UNIT = re.compile(r"\b(?:usd|hkd|eur|gbp|jpy|cny|cad|aud|thousand|million|billion)s?\b")
_ROW_AXIS = {"segment":"segment", "division":"segment", "region":"region", "geography":"region",
             "product":"product", "customer":"customer", "business line":"segment", "function":"function"}
_ROW_SECTIONS = {"assets","current assets","non-current assets","liabilities","equity","liabilities and equity",
                 "non-current liabilities","current liabilities","operating activities","investing activities",
                 "financing activities"}
_ROW_WEIGHT = 0.25


def _row_words(text):
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC",text).lower()))


def _row_intent(question, parsed):
    text = unicodedata.normalize("NFKC", question).casefold().replace("’","'")
    for name in sorted(parsed["companies"], key=len, reverse=True):
        text = re.sub(r"(?<!\w)"+re.escape(name.casefold())+r"(?:'s|'|)(?!\w)", " ", text)
    if re.search(r"\b(?:who|where|why|cfo|auditor|guidance range|change in|adjusted|excluding|before revision)\b",text):
        return None
    year = parsed["fiscal_year"]
    if year is None and _PERIOD_MARK.search(text):
        return None
    # Retain potentially substantive modifiers; only consume explicit dates, units and question syntax.
    text = re.sub(rf"\b(?:\d{{1,2}}\s+{_MONTH}|{_MONTH}\s+\d{{1,2}},?)\s+(?=(?:19|20)\d\d)", " ",text,flags=re.I)
    text = _PERIOD_MARK.sub(" ",text)
    words = _row_words(text)
    matches = list(_ROW_PHRASE.finditer(words))
    if len(matches)!=1:
        return None
    m = matches[0]
    key = _ROW_ALIAS[m[0]]
    measure = _ROW_METRICS[key][0]
    units = {_u.rstrip("s") for _u in _ROW_UNIT.findall(words)}
    if (("percent" in words or "%" in text) and measure!="percent") or (units and measure in {"percent","count"} and any(u in {"usd","hkd","eur","gbp","cny","jpy","cad","aud"} for u in units)):
        return None
    remainder = words[:m.start()]+" "+words[m.end():]
    axis = ""
    for term,kind in _ROW_AXIS.items():
        if re.search(r"\b"+term+r"\b",remainder):
            if axis and axis!=kind:
                return None
            axis = kind
            remainder = re.sub(r"\b"+term+r"\b"," ",remainder)
    geographic = re.search(r"\bin\s+(?!fy\b|usd\b|hkd\b|eur\b|gbp\b)([a-z]+)",remainder)
    remainder = _ROW_UNIT.sub(" ",remainder)
    remainder = re.sub(r"\b(?:what|was|were|is|are|how|much|many|did|does|the|a|an|of|value|amount|which|company|had|has|have|higher|more|less|held|hold|at|as|on|in|for|from|its|generate|generated|earn|report|reported|or|versus|vs|between|compare|forecast|estimate|previous|prior|updated|revised|fiscal|year|ended|end|percent|dollars)\b"," ",remainder)
    scope = " ".join(remainder.split()).strip()
    if scope=="and":
        scope=""
    if scope and not axis:
        axis = "region" if geographic else ""
    if bool(scope)!=bool(axis):
        return None
    regime = "prior" if _FORECAST.search(question) and _PRIOR.search(question) else "forecast" if _FORECAST.search(question) else "actual"
    return key, axis, scope, units, year, regime


def _caption_frame(caption):
    # Do not let a prose sentence mentioning a metric become a table caption.
    title = caption.split("(")[0].strip().casefold()
    dim = re.fullmatch(r"([a-z ]+) by ([a-z ]+)",title)
    if dim and dim[1] in _ROW_ALIAS and dim[2] in _ROW_AXIS:
        return _ROW_ALIAS[dim[1]],_ROW_AXIS[dim[2]]
    if re.fullmatch(r"(?:consolidated |group )?(?:balance sheet|income statement|cash flow statement|statement of financial position|statement of cash flows)(?: (?:at|for) [\w ,/-]+)?", title):
        return "", ""
    if re.fullmatch(r"financial summary(?: and [\w .&'-]+ estimates)?", title):
        return "", ""
    label = re.split(r"\s+(?:at|as of|for the year)\s+",title)[0]
    if label in _ROW_ALIAS:
        return _ROW_ALIAS[label],""
    return None


def _matching_cell(header, value, caption, intent):
    key, _, _, units, year, regime = intent
    measure = _ROW_METRICS[key][0]
    # One original cell, one fiscal period and no unbound product or region in the header path.
    dates = list(_PERIOD_MARK.finditer(header))
    if len(dates)!=1 or (year is not None and int(dates[0]["year"])!=year):
        return False
    if regime not in _modes(header, (dates[0]["flag"] or "").upper()):
        return False
    residual = _PERIOD_MARK.sub(" ",header)
    residual = re.sub(_MONTH," ",residual,flags=re.I)
    residual = _ROW_UNIT.sub(" ",residual.casefold())
    if re.sub(r"\b(?:prior|previous|actual|forecast|revised|estimate|current|as|of|at|ended|year|fiscal|percent)\b|[\d\s/(),.%:-]","",residual):
        return False
    if not re.fullmatch(r"\(?[-+−]?\s*(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?\s*%?\)?",value.strip()):
        return False
    local = (header+" "+value).casefold()
    percent = "%" in local or "percent" in local
    caption_percent = bool(re.search(r"%|\b(?:percent(?:ages?)?|basis points|bps)\b",caption,re.I))
    if (percent or caption_percent) and measure!="percent":
        return False
    if measure=="percent" and not (percent or re.search(r"\bpercent(?:ages?)?\b|%",caption,re.I)):
        return False
    unit_context = set(u.rstrip("s") for u in _ROW_UNIT.findall((caption+" "+header).casefold()))
    currencies = {"usd","hkd","eur","gbp","cny","jpy","cad","aud"}
    if measure=="count" and unit_context & currencies:
        return False
    for family in (currencies,{"thousand","million","billion"}):
        requested = units & family
        if requested and (unit_context & family)!=requested:
            return False
    return not ((value.strip().startswith("€") and units & currencies - {"eur"}) or
                (value.strip().startswith("£") and units & currencies - {"gbp"}))


def _row_witness(text, intent):
    if not intent:
        return None
    key, axis, scope, _, _, _ = intent
    caption = ""
    frame = None
    headers = set()
    in_body = False
    for raw in text.splitlines():
        line = raw.strip()
        if " | " not in line:
            if frame == ("", "") and headers and line.casefold() in _ROW_SECTIONS:
                in_body = True
                continue
            frame = _caption_frame(line) if line else None
            caption = line
            headers = set()
            in_body = False
            continue
        fields = [s.strip() for s in line.split(" | ")]
        if not any(":" in s for s in fields[1:]):
            if in_body:
                frame = None
            headers.update(fields)
            continue
        in_body = True
        if frame is None or not headers or frame[1]!=axis:
            continue
        title = caption.casefold()
        if "cash flow" in title:
            balance_items = {"inventory","receivables","net receivables","total assets","total liabilities",
                             "total equity","borrowings","revenue","gross profit"}
            if key in balance_items:
                continue
            if key=="cash balance" and not re.search(r"at (?:the )?end of (?:the )?year$",fields[0],re.I):
                continue
        if axis and any(_ROW_AXIS.get(h.casefold(),axis)!=axis for h in headers):
            continue
        label = _row_words(fields[0])
        if axis:
            if frame[0]!=key or label!=scope:
                continue
        else:
            if frame[0] and frame[0]!=key:
                continue
            if key=="cash balance":
                label = re.sub(r" at (?:the )?end of (?:the )?year$","",label)
            if _ROW_ALIAS.get(label)!=key:
                continue
        for field in fields[1:]:
            head, sep, value = field.partition(":")
            if sep and all(p.strip() in headers for p in head.split(" / ")) and _matching_cell(head,value,caption,intent):
                return (caption, fields[0], head, value.strip())
    return None


def _type_order(chunks, candidates, scores, parsed, strengths=None, row_matches=None):
    """Rank a fixed issuer scope; express the prior in units of this query's score spread."""
    kind = parsed.get("doc_type")
    weight = TYPE_WEIGHTS.get(kind, 0.0) if isinstance(kind, str) and parsed.get("companies") else 0.0
    spread = 0.0
    if (weight or strengths or row_matches) and len(candidates) > 1:
        deciles = quantiles((float(scores[i]) for i in candidates), n=10, method="inclusive")
        spread = deciles[-1] - deciles[0]
    bonus = weight * spread

    def adjusted(i):
        score = scores[i]
        base = score + bonus if chunks[i].metadata.get("doc_type") == kind else score
        adjusted_year = base + YEAR_WEIGHT * spread * strengths[i] if strengths else base
        return adjusted_year + _ROW_WEIGHT * spread if row_matches and i in row_matches else adjusted_year

    return sorted(candidates, key=adjusted, reverse=True)


def _two_issuer_choice(question, names):
    """V5 can return just two names from a longer list. Only reserve seats for a clear pair."""
    if len(names) != 2:
        return False
    text = unicodedata.normalize("NFKC", question).replace("’", "'")
    spans = []
    for name in names:
        match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)
        if match is None:
            return False
        spans.append(match.span())
    first, last = sorted(spans)
    between = text[first[1]:last[0]].strip()
    if not re.fullmatch(r"\.?\s*,?\s*(?:and|or|versus|vs\.?)", between, re.I):
        return False
    # A conjunction or list delimiter touching the pair can introduce a third operand.
    before = text[:first[0]].rstrip()
    after = text[last[1]:].lstrip(". ")
    return not (re.search(r"(?:[,;/&]|\b(?:and|or|versus|vs\.?))$", before, re.I)
                or re.match(r"(?:[,;/&]\s*(?!\s*(?:which|who|what|in|for|as|at|during|according)\b)|(?:and|or|versus|vs)\b)", after, re.I))


def _allocate_pair(chunks, ranked):
    """Reserve two positions per issuer, then fill unused positions in the same global order."""
    distinct = []
    seen = set()
    seats = {}
    reserved = set()
    for i in ranked:
        identity = id(chunks[i])
        if identity in seen:
            continue
        seen.add(identity)
        distinct.append(i)
        issuer = chunks[i].metadata["company"]
        if seats.get(issuer, 0) < 2:
            reserved.add(i)
            seats[issuer] = seats.get(issuer, 0) + 1
    for i in distinct:
        if len(reserved) >= MAX_RETRIEVED:
            break
        reserved.add(i)
    return [i for i in distinct if i in reserved]


# Only this gate may return an empty retrieval. All keep paths delegate to frozen V6.
def _issuer_pattern(name):
    words = _issuer_identity(name)[0]
    return re.compile(r"(?<!\w)" + r"[\W_]*".join(
        r"(?:and|&)" if w in {"and", "&"} else re.escape(w) for w in words) + r"(?!\w)", re.I)


def _explicit_targets(question, names):
    if len(names) == 2:
        return _two_issuer_choice(question, names)
    if len(names) != 1:
        return False
    match = re.search(r"(?<!\w)" + re.escape(names[0]) + r"(?!\w)", question, re.I)
    if not match:
        return False
    return bool(re.match(r"(?:['’]s?\b|['’]\s)", question[match.end():], re.I)
                or re.search(r"\b(?:did|does|for|of|by|audited)\s+$", question[:match.start()], re.I))


def _clear_absent_name(name, question, chunks):
    # Short forms, truncations, case errors and explicit aliases are insufficient for rejection.
    words, _, _ = _issuer_identity(name)
    if len(words) < 2 or not re.search(re.escape(name), question) or not all(
            w[0].isupper() for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in {"and", "of", "the"}):
        return False
    pattern = _issuer_pattern(name)
    acronym = "".join(w[0] for w in words if w not in {"and","of","the"}).upper()
    for c in chunks:
        subject = c.metadata.get("company")
        if not subject:
            return False
        # Give possible short names, differently punctuated spellings and peers the benefit of the doubt.
        if pattern.search(subject) or _issuer_pattern(subject).search(name) or pattern.search(c.page_content):
            return False
        if len(acronym) >= 2 and re.search(r"(?<!\w)" + re.escape(acronym) + r"(?!\w)", c.page_content):
            return False
    return True


_GATE_DENIAL = re.compile(
    r"(?im)(?:^|(?<=[.!?])\s+)we (?:do|did) not (?:separately )?(?:report|disclose) "
    r"(?P<metric>[a-z][a-z -]{1,80}?) (?:for|in) (?:FY\s*|fiscal year )(?P<year>\d{4})\s*[.]"
)
_GATE_RELATIVE = re.compile(
    r"\b(?:last|previous|preceding|prior|following|next|earlier|subsequent) (?:fiscal )?years?\b|"
    r"\b(?:previous|prior|preceding|last|corresponding) (?:comparative )?period\b|\byears? (?:earlier|later|ago|before|after|prior|previously)\b|\b(?:year [+-]\s*\d+|FY\s*[’']?\d{2}(?!\d))\b|"
    r"\b(?:since|throughout|onwards|annually since)\s+(?:FY\s*)?\d{4}|"
    r"\b\d{4}\s*(?:[-–—/]|to|through)\s*(?:FY\s*)?\d{2,4}\b", re.I)
_GATE_BACKGROUND = re.compile(
    r"(?:founded (?:in )?\d{4}|(?:copyright|©)\s*\d{4}|(?:report date|published on|publication date)"
    rf"\s*[: ]\s*(?:\d{{1,2}} {_MONTH} \d{{4}}|{_MONTH} \d{{1,2}},? \d{{4}}|\d{{4}}(?:-\d{{2}}-\d{{2}})?))[.]?", re.I)


def _explicit_nondisclosure(question, name, year, own, relevant):
    # Exact metric identity for a negative decision. Synonymous or qualified requests stay open.
    text = _issuer_pattern(name).sub(" ", question.lower())
    text = re.sub(r"(?:['’]s\b|['’])", " ", text)
    text = re.sub(r"^\s*what (?:is|was|are|were)\s+(?:the\s+)?", "", text)
    text = re.sub(rf"\s+(?:in|for)\s+(?:fy\s*|fiscal year\s*)?{year}\s*\?$", "", text)
    metric = " ".join(text.strip(" ?").split())
    if not metric or not re.fullmatch(r"[a-z][a-z -]{1,80}", metric):
        return False
    # A percent request and a bare monetary label can have different meanings.
    if re.search(r"%|\b(?:percent|percentage|margin|rate|ratio)\b", question, re.I) and not re.search(
            r"\b(?:percent|percentage|margin|rate|ratio)\b", metric):
        return False
    if not any(m["metric"].casefold() == metric and int(m["year"]) == year
               for c in own for m in _GATE_DENIAL.finditer(c.page_content)):
        return False
    # A conflicting tabulated amount, shorthand label or another quantitative disclosure may
    # use an unanticipated synonym. If another numeric passage exists, defer to the generator.
    quantity = re.compile(r"\d|[$£€%]|\b(?:zero|nil|none|one|two|three|four|five|six|seven|eight|nine|ten|"
                          r"hundred|thousand|million|billion|percent|half|double)\b", re.I)
    return not any(quantity.search(_GATE_DENIAL.sub("", c.page_content)) for c in relevant)


def _abstention(chunks, question):
    parsed = parse_query(question)
    names = parsed["companies"]
    if not chunks or not names or not _explicit_targets(question, names):
        return "UNCERTAIN"
    scope, mode = _issuer_scope(chunks, question)
    if mode == "unknown_or_partial":
        known = {_issuer_identity(c.metadata.get("company") or "")[0] for c in chunks}
        for name in names:
            if _issuer_identity(name)[0] not in known and _clear_absent_name(name, question, chunks):
                return "UNKNOWN_COMPANY"
        return "UNCERTAIN"
    year = parsed["fiscal_year"]
    if mode != "single" or not isinstance(year, int) or len(scope) != 1:
        return "UNCERTAIN"
    own = [c for c in chunks if c.metadata.get("company") in scope]
    # Include whole peer documents even if the peer name and its data land in different chunks.
    pattern = _issuer_pattern(names[0])
    peers = {c.metadata.get("source") for c in chunks if c.metadata.get("company") not in scope
             and pattern.search(c.page_content)}
    relevant = [c for c in chunks if c.metadata.get("company") in scope or c.metadata.get("source") in peers]
    request = _year_request(question, parsed)
    if not request:
        return "UNCERTAIN"
    if any(_year_match(c.page_content,request)[0] for c in relevant):
        return "KEEP"
    if _explicit_nondisclosure(question, names[0], year, own, relevant):
        return "UNDISCLOSED_METRIC"
    if (request[1] != "actual" or not _FACT_ANCHOR.search(question)
            or not re.search(r"\b(?:how much|how many|millions?|billions?|dollars?|percent|amount|value)\b", question, re.I)):
        return "UNCERTAIN"
    if any(type(c.metadata.get("fiscal_year")) is not int or c.metadata["fiscal_year"] <= year for c in relevant):
        return "UNCERTAIN"
    # A bare occurrence conservatively vetoes the rejection, except an isolated background line.
    mention = re.compile(rf"(?<!\d){year}(?!\d)")
    for c in relevant:
        if _GATE_RELATIVE.search(c.page_content):
            return "UNCERTAIN"
        if any(mention.search(line) and not _GATE_BACKGROUND.fullmatch(line.strip()) for line in c.page_content.splitlines()):
            return "UNCERTAIN"
    # Require a printed multiyear actual series for the requested item, not just report years.
    series = {}
    earliest = None
    for c in own:
        for observed, regime, terms, strength, passage in _local_periods(c.page_content):
            if regime != "actual" or strength != 1:
                continue
            earliest = observed if earliest is None else min(earliest, observed)
            if terms and terms <= request[2]:
                label = passage.partition("|")[0].strip().casefold()
                series.setdefault(label, set()).add(observed)
    if earliest is not None and year < earliest and any(len(periods) >= 2 for periods in series.values()):
        return "MISSING_EVIDENCE_YEAR"
    return "UNCERTAIN"


def retrieve(index: tuple, question: str) -> list[Document]:
    chunks, model = index
    if _abstention(chunks, question) in {"UNKNOWN_COMPANY", "MISSING_EVIDENCE_YEAR", "UNDISCLOSED_METRIC"}:
        return []
    subjects, mode = _issuer_scope(chunks, question)
    candidates = [i for i,c in enumerate(chunks) if subjects is None or c.metadata.get("company") in subjects]
    parsed = parse_query(question)
    if model is not None:
        # The model was built on all chunks. Stable sorting preserves original
        # corpus/chunk order on ties, including when the candidate set is restricted.
        scores = model.get_scores(question.lower().split())
        request = _year_request(question, parsed)
        strengths = {i: _year_match(chunks[i].page_content, request)[0] for i in candidates} if request else None
        intent = _row_intent(question, parsed) if subjects else None
        matches = {i for i in candidates if _row_witness(chunks[i].page_content, intent)} if intent else None
        candidates = _type_order(chunks, candidates, scores, parsed, strengths, matches)
    if mode == "union" and len(subjects) == 2 and _two_issuer_choice(question, parsed["companies"]):
        candidates = _allocate_pair(chunks, candidates)
    return [chunks[i] for i in candidates[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
