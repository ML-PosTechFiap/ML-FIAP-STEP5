"""Loads every PDF in manuals/ with LangChain's PyPDFLoader: one Document per page, 1-based page numbers."""

import re
import warnings
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)  # langchain-community announces its sunset on import
    from langchain_community.document_loaders import PyPDFLoader

_SPACES = re.compile(r"[ \t]+")


def _repeated_lines(pages: list[Document], share: float = 0.6) -> set[str]:
    """Header/footer lines: the same line (digits ignored) on most pages. They add noise to every chunk."""
    counts = Counter()
    for page in pages:
        counts.update({re.sub(r"\d+", "#", line.strip()) for line in page.page_content.splitlines() if line.strip()})
    return {line for line, count in counts.items() if len(pages) > 2 and count >= share * len(pages)}


def load_pdf(path: Path) -> list[Document]:
    pages = PyPDFLoader(str(path)).load()
    noise = _repeated_lines(pages)
    documents = []
    for page in pages:
        lines = [
            _SPACES.sub(" ", line).strip()
            for line in page.page_content.splitlines()
            if line.strip() and re.sub(r"\d+", "#", line.strip()) not in noise
        ]
        text = "\n".join(lines)
        if text:
            documents.append(
                Document(page_content=text, metadata={"source": path.name, "page": int(page.metadata["page"]) + 1})
            )
    return documents


def load_manuals(folder: Path) -> list[Document]:
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Nenhum PDF em {folder}. Gere o manual: uv run python scripts/generate_manual.py")
    return [document for pdf in pdfs for document in load_pdf(pdf)]
