from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document


@dataclass(frozen=True)
class IngestionResult:
    documents: List[Document]
    empty_txt_files: List[str]
    loaded_txt_files: List[str]

    # Backward-compatible aliases cho code cũ (PDF naming)
    @property
    def loaded_pdf_files(self) -> List[str]:
        return self.loaded_txt_files

    @property
    def scanned_pdf_files(self) -> List[str]:
        return self.empty_txt_files


class TextIngestionService:
    """Ingest TXT files using DirectoryLoader + TextLoader."""

    def __init__(
        self,
        txt_dir: Path | None = None,
        pattern: str = "*.txt",
        use_multithreading: bool = True,
        encoding: str = "utf-8",
        # Backward-compatible arg name used by old pipeline:
        pdf_dir: Path | None = None,
    ):
        chosen_dir = txt_dir if txt_dir is not None else pdf_dir
        if chosen_dir is None:
            raise ValueError("Cần truyền txt_dir (hoặc pdf_dir để tương thích code cũ).")

        self.txt_dir = Path(chosen_dir)
        self.pattern = pattern
        self.use_multithreading = use_multithreading
        self.encoding = encoding

    @staticmethod
    def clean_text(text: str) -> str:
        normalized = unicodedata.normalize("NFC", text or "")
        return re.sub(r"\s+", " ", normalized).strip()

    def _build_loader(self) -> DirectoryLoader:
        return DirectoryLoader(
            str(self.txt_dir),
            glob=self.pattern,
            loader_cls=TextLoader,
            show_progress=True,
            use_multithreading=self.use_multithreading,
            loader_kwargs={
                "encoding": self.encoding,
                "autodetect_encoding": True,
            },
        )

    def ingest(self) -> IngestionResult:
        if not self.txt_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục TXT: {self.txt_dir}")

        txt_files = sorted(self.txt_dir.glob(self.pattern))
        if not txt_files:
            raise FileNotFoundError(
                f"Không tìm thấy file TXT theo pattern '{self.pattern}' trong {self.txt_dir}"
            )

        raw_docs = self._build_loader().load()
        source_stats: Dict[str, Dict[str, int]] = {}
        cleaned_docs: List[Document] = []

        for doc in raw_docs:
            metadata = dict(doc.metadata or {})
            source_value = str(metadata.get("source") or "unknown.txt").strip()
            source_name = Path(source_value).name or "unknown.txt"

            if source_name not in source_stats:
                source_stats[source_name] = {"total_chunks": 0, "non_empty_chunks": 0}

            source_stats[source_name]["total_chunks"] += 1

            cleaned_content = self.clean_text(str(doc.page_content or ""))
            if not cleaned_content:
                continue

            source_stats[source_name]["non_empty_chunks"] += 1
            metadata["source"] = source_value
            cleaned_docs.append(Document(page_content=cleaned_content, metadata=metadata))

        loaded_txt_files = sorted(source_stats.keys())
        empty_txt_files = sorted(
            file_name
            for file_name, stats in source_stats.items()
            if stats["non_empty_chunks"] == 0
        )

        if not cleaned_docs:
            details = ", ".join(empty_txt_files) if empty_txt_files else "không rõ tên file"
            raise ValueError(
                "Không đọc được nội dung từ TXT. "
                f"Các file rỗng/không hợp lệ: {details}."
            )

        return IngestionResult(
            documents=cleaned_docs,
            empty_txt_files=empty_txt_files,
            loaded_txt_files=loaded_txt_files,
        )


# Nếu code cũ đang gọi PDFIngestionService, giữ alias để tránh vỡ import:
PDFIngestionService = TextIngestionService
