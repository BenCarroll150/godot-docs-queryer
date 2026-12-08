import json
import logging
import os
import tempfile
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Optional
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag

from app_config import GodotDocsSettings


logger = logging.getLogger(__name__)


def docs_page_path(url: str, base_url: str) -> Optional[Path]:
    """Map a same-version Godot HTML page URL to a safe relative cache path."""
    base = urlsplit(base_url)
    page = urlsplit(url)
    base_path = base.path
    if (
        page.scheme != base.scheme
        or page.netloc != base.netloc
        or not page.path.startswith(base_path)
    ):
        return None

    relative_path = unquote(page.path[len(base_path):])
    if not relative_path or relative_path.endswith("/"):
        relative_path += "index.html"

    path = PurePosixPath(relative_path)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".html":
        return None
    return Path(*path.parts)


def _canonical_page_url(url: str) -> str:
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def download_documentation(
    config: GodotDocsSettings,
    destination: Optional[Path] = None,
) -> Path:
    """Download all linked HTML pages for the configured Godot version."""
    destination = Path(destination or config.version_cache_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    base_url = config.base_url
    root_url = base_url
    queue = deque([root_url])
    queued = {root_url}
    visited: set[str] = set()

    with tempfile.TemporaryDirectory(
        prefix=f".godot-docs-{config.version}-",
        dir=destination.parent,
    ) as temporary_directory:
        staging_dir = Path(temporary_directory)
        session = requests.Session()
        session.headers.update({"User-Agent": "Godot-Docs-Queryer/1.0"})

        while queue:
            page_url = _canonical_page_url(queue.popleft())
            if page_url in visited:
                continue
            relative_path = docs_page_path(page_url, base_url)
            if relative_path is None:
                continue
            visited.add(page_url)

            response = session.get(
                page_url,
                timeout=config.download_timeout_seconds,
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")
            if not soup.find("div", class_="document"):
                raise ValueError(f"Godot docs page has no expected document content: {page_url}")

            page_file = staging_dir / relative_path
            page_file.parent.mkdir(parents=True, exist_ok=True)
            page_file.write_bytes(response.content)

            for anchor in soup.find_all("a", href=True):
                if not isinstance(anchor, Tag):
                    continue
                href = anchor.get("href")
                if not isinstance(href, str):
                    continue
                linked_url = _canonical_page_url(urljoin(page_url, href))
                if (
                    linked_url not in visited
                    and linked_url not in queued
                    and docs_page_path(linked_url, base_url) is not None
                ):
                    queue.append(linked_url)
                    queued.add(linked_url)

            if len(visited) % 100 == 0:
                logger.info("Downloaded %d Godot documentation pages", len(visited))

        downloaded_pages = {
            path.relative_to(staging_dir).as_posix()
            for path in staging_dir.rglob("*.html")
        }
        if not downloaded_pages:
            raise ValueError(f"No HTML pages were downloaded from {base_url}")

        destination.mkdir(parents=True, exist_ok=True)
        manifest_path = destination / ".godot-docs-manifest.json"
        previous_pages: set[str] = set()
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, list) or not all(
                isinstance(page, str) for page in manifest
            ):
                raise ValueError(f"Invalid Godot docs cache manifest: {manifest_path}")
            previous_pages = set(manifest)

        for stale_page in previous_pages - downloaded_pages:
            safe_path = PurePosixPath(stale_page)
            if (
                safe_path.is_absolute()
                or ".." in safe_path.parts
                or safe_path.suffix.lower() != ".html"
            ):
                raise ValueError(f"Unsafe path in Godot docs cache manifest: {stale_page}")
            stale_path = destination / Path(*safe_path.parts)
            if stale_path.is_file():
                stale_path.unlink()

        for relative_page in downloaded_pages:
            staged_page = staging_dir / Path(*PurePosixPath(relative_page).parts)
            destination_page = destination / Path(*PurePosixPath(relative_page).parts)
            destination_page.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_page, destination_page)

        manifest_path.write_text(
            json.dumps(sorted(downloaded_pages), indent=2),
            encoding="utf-8",
        )
        (destination / ".godot-docs-version").write_text(config.version, encoding="utf-8")
        (destination / ".godot-docs-language").write_text(config.language, encoding="utf-8")

    logger.info(
        "Downloaded %d Godot %s documentation pages to %s",
        len(downloaded_pages),
        config.version,
        destination,
    )
    return destination


def detect_docs_version(docs_dir: Path) -> Optional[str]:
    """Read the Sphinx version marker from a local documentation tree."""
    version_marker = docs_dir / ".godot-docs-version"
    if version_marker.is_file():
        return version_marker.read_text(encoding="utf-8").strip()

    index_file = docs_dir / "index.html"
    if not index_file.is_file():
        return None
    soup = BeautifulSoup(index_file.read_text(encoding="utf-8"), "html.parser")
    version_meta = soup.find("meta", attrs={"name": "doc_version"})
    if not isinstance(version_meta, Tag):
        return None
    content = version_meta.get("content")
    return content if isinstance(content, str) else None


def detect_docs_language(docs_dir: Path) -> Optional[str]:
    language_marker = docs_dir / ".godot-docs-language"
    if language_marker.is_file():
        return language_marker.read_text(encoding="utf-8").strip()

    index_file = docs_dir / "index.html"
    if not index_file.is_file():
        return None
    soup = BeautifulSoup(index_file.read_text(encoding="utf-8"), "html.parser")
    html = soup.find("html")
    if not isinstance(html, Tag):
        return None
    language = html.get("lang")
    return language if isinstance(language, str) else None


def resolve_docs_dir(config: GodotDocsSettings, refresh: bool = False) -> Path:
    """Select a matching local/cache tree, downloading it when necessary."""
    cached_docs = config.version_cache_dir
    if (
        not refresh
        and detect_docs_version(cached_docs) == config.version
        and detect_docs_language(cached_docs) == config.language
    ):
        logger.info(
            "Using cached Godot %s (%s) documentation at %s",
            config.version,
            config.language,
            cached_docs,
        )
        return cached_docs

    if (
        not refresh
        and detect_docs_version(config.local_dir) == config.version
        and detect_docs_language(config.local_dir) == config.language
    ):
        logger.info(
            "Using local Godot %s (%s) documentation at %s",
            config.version,
            config.language,
            config.local_dir,
        )
        return config.local_dir

    return download_documentation(config)
