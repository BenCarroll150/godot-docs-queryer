import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app_config import GodotDocsSettings
from godot_docs_source import (
    docs_page_path,
    download_documentation,
)
from docs_processor import GodotDocsProcessor


class GodotDocsSourceTests(unittest.TestCase):
    def test_processor_stores_version_independent_docs_source_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            docs_dir = Path(temporary_directory)
            page = docs_dir / "classes" / "Node.html"
            page.parent.mkdir()
            page.write_text(
                '<div class="document"><h1>Node</h1><p>Base class</p></div>',
                encoding="utf-8",
            )

            chunks = GodotDocsProcessor(
                docs_dir=str(docs_dir),
                output_dir=str(docs_dir / "processed"),
            ).process_html(page)

            self.assertEqual(chunks[0]["source"], "godot-docs/classes/Node.html")

    def test_docs_page_path_accepts_only_html_inside_selected_version(self):
        base_url = "https://docs.godotengine.org/en/4.4/"

        self.assertEqual(
            docs_page_path("https://docs.godotengine.org/en/4.4/classes/Node.html", base_url),
            Path("classes/Node.html"),
        )
        self.assertIsNone(
            docs_page_path("https://docs.godotengine.org/en/4.5/classes/Node.html", base_url)
        )
        self.assertIsNone(
            docs_page_path("https://docs.godotengine.org/en/4.4/../latest/index.html", base_url)
        )
        self.assertIsNone(
            docs_page_path("https://docs.godotengine.org/en/4.4/_static/theme.css", base_url)
        )

    @patch("godot_docs_source.requests.Session")
    def test_download_crawls_and_caches_linked_pages(self, session_factory):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = GodotDocsSettings(
                version="4.4",
                language="en",
                local_dir=root / "local",
                cache_dir=root / "cache",
                download_timeout_seconds=30.0,
            )
            root_html = (
                '<div class="document"><a href="tutorials/intro.html">Intro</a></div>'
            ).encode()
            tutorial_html = b'<div class="document"><p>Godot tutorial</p></div>'

            def response_for(url, timeout):
                self.assertEqual(timeout, config.download_timeout_seconds)
                response = Mock()
                response.raise_for_status.return_value = None
                response.content = (
                    root_html
                    if url == config.base_url
                    else tutorial_html
                )
                return response

            session = session_factory.return_value
            session.get.side_effect = response_for

            docs_dir = download_documentation(config)

            self.assertEqual(session.get.call_count, 2)
            self.assertTrue((docs_dir / "index.html").is_file())
            self.assertTrue((docs_dir / "tutorials" / "intro.html").is_file())
            self.assertEqual((docs_dir / ".godot-docs-version").read_text(), "4.4")


if __name__ == "__main__":
    unittest.main()
