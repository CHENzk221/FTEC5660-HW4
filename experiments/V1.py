# V1 student region. The experiment driver places these definitions into the starter.
from itertools import groupby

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
EXPERIMENT_CONFIG = {
    "version": "V1", "parent": "B0", "parser": "lxml",
    "text": "DOM tables replaced by caption and row/column-labelled original values; get_text() elsewhere",
    "splitter": {"class": "RecursiveCharacterTextSplitter", **SPLITTER_OPTIONS, "length_function": "len"},
    "index": {"class": "BM25Okapi", **BM25_OPTIONS, "scope": "all chunk bodies"},
    "tokenizer": "lower().split()", "tie_break": "original corpus/chunk order",
    "top_k": 5, "parse_enabled": False, "abstention": False,
    "metadata_filters": [], "query_expansion": False,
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


def parse_query(question: str) -> dict:
    """The runner requests a JSON-serializable value even for this parser-free version."""
    return {}


def build_index(chunks: list[Document]) -> tuple:
    tokens = [chunk.page_content.lower().split() for chunk in chunks]
    model = BM25Okapi(tokens, **BM25_OPTIONS) if any(tokens) else None
    return chunks, model


def retrieve(index: tuple, question: str) -> list[Document]:
    chunks, model = index
    if model is None:
        return chunks[:MAX_RETRIEVED]
    scores = model.get_scores(question.lower().split())
    order = sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)
    return [chunks[i] for i in order[:MAX_RETRIEVED]]


