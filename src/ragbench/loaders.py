"""Document loaders: pdf/md/txt -> plain text, behind a pluggable interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


@dataclass
class LoadedDocument:
    source_path: str
    raw_text: str


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    import pdfplumber

    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n\n".join(pages)


_LOADERS: dict[str, Callable[[Path], str]] = {
    ".txt": _load_txt,
    ".md": _load_md,
    ".pdf": _load_pdf,
}


def register_loader(suffix: str, loader: Callable[[Path], str]) -> None:
    """Register a loader for a new file extension (pluggable interface)."""
    _LOADERS[suffix.lower()] = loader
    SUPPORTED_SUFFIXES.add(suffix.lower())


def iter_documents(root: str | Path) -> Iterator[LoadedDocument]:
    """Walk `root` and yield a LoadedDocument for every supported file.

    Files that fail to parse (corrupt PDF, etc.) are skipped with a warning
    printed to stderr rather than crashing the whole ingest run.
    """
    root = Path(root)
    if root.is_file():
        candidates = [root]
    else:
        candidates = sorted(p for p in root.rglob("*") if p.is_file())

    for path in candidates:
        suffix = path.suffix.lower()
        loader = _LOADERS.get(suffix)
        if loader is None:
            continue
        try:
            text = loader(path)
        except Exception as exc:  # noqa: BLE001 - loader failures are per-file, non-fatal
            import sys

            print(f"[ragbench] WARNING: failed to load {path}: {exc}", file=sys.stderr)
            continue
        yield LoadedDocument(source_path=str(path), raw_text=text)
