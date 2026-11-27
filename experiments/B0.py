# B0 student region. The experiment driver places these definitions into the starter.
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
    "version": "B0", "parent": None, "parser": "lxml",
    "text": "BeautifulSoup.get_text() on entire HTML (separator='', strip=False, default types)",
    "splitter": {"class": "RecursiveCharacterTextSplitter", **SPLITTER_OPTIONS, "length_function": "len"},
    "index": {"class": "BM25Okapi", **BM25_OPTIONS, "scope": "all chunk bodies"},
    "tokenizer": "lower().split()", "tie_break": "original corpus/chunk order",
    "top_k": 5, "parse_enabled": False, "abstention": False,
    "metadata_filters": [], "query_expansion": False,
}


def table_to_text(table_html: str) -> str:
    """Naive extraction for the isolated table test. No row/column reconstruction."""
    return BeautifulSoup(table_html, "lxml").get_text()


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


