import os
import json
from pathlib import Path
from typing import List, Dict, Optional
import logging
from bs4 import BeautifulSoup
from multiprocessing import Pool, cpu_count
from functools import partial
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GodotDocsProcessor:
    def __init__(self, docs_dir: str = "godot-docs", output_dir: str = "processed_docs"):
        """
        Initialize the Godot documentation processor for HTML files.
        Args:
            docs_dir: Directory containing the Godot HTML documentation
            output_dir: Directory where processed chunks will be stored
        """
        self.docs_dir = Path(docs_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.chunks_file = self.output_dir / "processed_chunks.json"

    def clean_text(self, text: str) -> str:
        """
        Clean up text by removing special characters and normalizing whitespace.
        Args:
            text: Text to clean
        Returns:
            Cleaned text
        """
        # Remove Unicode control characters and other special characters
        text = re.sub(r'[\uf0c1\uf0b7]', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text

    def process_html(self, html_file: Path) -> List[Dict[str, str]]:
        """
        Process an HTML file and extract relevant content.
        Args:
            html_file: Path to the HTML file
        Returns:
            List of dictionaries containing processed content and metadata
        """
        try:
            with open(html_file, "r", encoding="utf-8") as f:
                content = f.read()
            soup = BeautifulSoup(content, "html.parser")
            main_content = soup.find("div", class_="document")
            if not main_content:
                return []
            chunks = []
            current_chunk = []
            current_heading = None
            for element in main_content.find_all(["h1", "h2", "h3", "p", "pre", "code"]):
                if element.name in ["h1", "h2", "h3"]:
                    if current_chunk:
                        chunks.append({
                            "heading": self.clean_text(current_heading) if current_heading else "",
                            "content": "\n".join(current_chunk),
                            "source": str(html_file),
                            "type": "documentation"
                        })
                        current_chunk = []
                    current_heading = element.get_text()
                elif element.name in ["p", "pre", "code"]:
                    text = element.get_text()
                    if text:
                        current_chunk.append(text)
            if current_chunk:
                chunks.append({
                    "heading": self.clean_text(current_heading) if current_heading else "",
                    "content": "\n".join(current_chunk),
                    "source": str(html_file),
                    "type": "documentation"
                })
            logger.info(f"Processed {html_file} - {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error processing {html_file}: {str(e)}")
            return []

    def process_all_docs(self) -> None:
        """Process all HTML documentation files in parallel and save chunks to a single JSON file."""
        html_files = list(self.docs_dir.rglob("*.html"))
        total_files = len(html_files)
        logger.info(f"Found {total_files} HTML files to process")

        # Use 75% of available CPU cores to leave some resources for other tasks
        num_processes = max(1, int(cpu_count() * 0.75))
        logger.info(f"Using {num_processes} processes for parallel processing")

        # Process files in parallel
        with Pool(num_processes) as pool:
            all_chunks = []
            for chunks in pool.imap_unordered(self.process_html, html_files):
                all_chunks.extend(chunks)

        # Save all chunks to a single JSON file
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, indent=2)
        
        logger.info(f"Total chunks processed: {len(all_chunks)}")
        logger.info(f"All chunks saved to: {self.chunks_file}")

if __name__ == "__main__":
    processor = GodotDocsProcessor()
    processor.process_all_docs() 