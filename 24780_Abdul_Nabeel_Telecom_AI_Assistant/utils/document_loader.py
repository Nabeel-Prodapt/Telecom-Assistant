# utils/document_loader.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

import os


BASE_DIR = Path(__file__).parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"


class DocumentLoader:
    """
    Simple loader for admin-uploaded documents.

    - Saves uploaded files (from Streamlit) into data/documents/
    - Our LlamaIndex + FAISS knowledge agent will read from this folder.
    """

    def __init__(self, documents: List[Any]):
        """
        :param documents: list of Streamlit UploadedFile objects
        """
        self.documents = documents

    def _save_files(self) -> list[Path]:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for doc in self.documents:
            dest = DOCS_DIR / doc.name
            with open(dest, "wb") as f:
                f.write(doc.getbuffer())
            saved_paths.append(dest)
        return saved_paths

    def upload_files(self) -> Dict[str, Any]:
        if not self.documents:
            return {"status": "error", "message": "no files uploaded"}

        try:
            saved_paths = self._save_files()
            return {
                "status": "success",
                "message": f"Uploaded {len(saved_paths)} file(s) to {DOCS_DIR}",
                "paths": [str(p) for p in saved_paths],
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"unable to upload: {e}",
            }
