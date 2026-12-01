"""Chunking with RecursiveCharacterTextSplitter: splits on paragraphs, then lines, then sentences, then words, so
chunks keep whole instructions whenever they fit. Page and source stay in each chunk's metadata (for citations)."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for number, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = number
    return chunks
