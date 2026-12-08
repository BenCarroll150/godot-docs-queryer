#!/usr/bin/env python3
"""
Incremental update script for code embeddings.
Only processes changed files instead of regenerating everything.
"""

import json
import hashlib
import numpy as np
from pathlib import Path
from typing import Dict, List, Set
import logging
from datetime import datetime
from docs_processor import GodotDocsProcessor
from embeddings_generator import EmbeddingsGenerator
from app_config import load_app_settings

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)
APP_SETTINGS = load_app_settings()

class IncrementalEmbeddingsUpdater:
    def __init__(self, 
                 project_dir: str,
                 processed_dir: str = str(APP_SETTINGS.paths.processed_docs),
                 hash_file: str = str(APP_SETTINGS.paths.processed_docs / "file_hashes.json")):
        self.project_dir = Path(project_dir)
        self.processed_dir = Path(processed_dir)
        self.hash_file = Path(hash_file)
        self.current_hashes = {}
        self.stored_hashes = {}
        
        # Load existing hashes
        self.load_stored_hashes()
        
    def load_stored_hashes(self):
        """Load previously stored file hashes."""
        if self.hash_file.exists():
            try:
                with open(self.hash_file, 'r') as f:
                    self.stored_hashes = json.load(f)
                    logger.info(f"Loaded {len(self.stored_hashes)} file hashes")
            except Exception as e:
                logger.warning(f"Could not load hash file: {e}")
                self.stored_hashes = {}
        else:
            self.stored_hashes = {}
    
    def save_hashes(self):
        """Save current file hashes."""
        self.hash_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.hash_file, 'w') as f:
            json.dump(self.current_hashes, f, indent=2)
        logger.info(f"Saved {len(self.current_hashes)} file hashes")
    
    def get_file_hash(self, file_path: Path) -> str:
        """Get MD5 hash of a file."""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception as e:
            logger.warning(f"Could not hash file {file_path}: {e}")
            return ""
    
    def scan_project_files(self) -> Set[str]:
        """Scan project for code files and return their relative paths."""
        code_extensions = ['.gd', '.cs', '.tscn', '.tres']
        code_files = set()
        
        for ext in code_extensions:
            for file_path in self.project_dir.rglob(f"*{ext}"):
                if file_path.is_file():
                    rel_path = str(file_path.relative_to(self.project_dir))
                    code_files.add(rel_path)
        
        return code_files
    
    def find_changed_files(self) -> tuple[Set[str], Set[str], Set[str]]:
        """
        Find changed, new, and deleted files.
        Returns: (changed_files, new_files, deleted_files)
        """
        current_files = self.scan_project_files()
        
        # Calculate current hashes
        for rel_path in current_files:
            full_path = self.project_dir / rel_path
            self.current_hashes[rel_path] = self.get_file_hash(full_path)
        
        # Find changes
        changed_files = set()
        new_files = set()
        deleted_files = set()
        
        # Find new and changed files
        for rel_path in current_files:
            if rel_path not in self.stored_hashes:
                new_files.add(rel_path)
            elif self.stored_hashes[rel_path] != self.current_hashes[rel_path]:
                changed_files.add(rel_path)
        
        # Find deleted files
        for rel_path in self.stored_hashes:
            if rel_path not in current_files:
                deleted_files.add(rel_path)
        
        return changed_files, new_files, deleted_files
    
    def update_embeddings(self, force_full_rebuild: bool = False):
        """Update embeddings for changed code files."""
        if force_full_rebuild:
            logger.info("Forcing full rebuild of embeddings...")
            self.full_rebuild()
            return
        
        changed_files, new_files, deleted_files = self.find_changed_files()
        
        if not changed_files and not new_files and not deleted_files:
            logger.info("No changes detected. Embeddings are up to date.")
            return
        
        logger.info(f"Found {len(changed_files)} changed, {len(new_files)} new, {len(deleted_files)} deleted files")
        
        # If too many files changed, do a full rebuild
        if len(changed_files) + len(new_files) + len(deleted_files) > 50:
            logger.info("Many files changed, doing full rebuild...")
            self.full_rebuild()
            return
        
        # For incremental updates, we'll do a selective rebuild
        self.incremental_rebuild(changed_files | new_files)
        
        # Save updated hashes
        self.save_hashes()
    
    def incremental_rebuild(self, files_to_update: Set[str]):
        """Rebuild embeddings for specific files."""
        logger.info(f"Incrementally updating embeddings for {len(files_to_update)} files")
        
        # Load existing chunks and metadata
        chunks_file = self.processed_dir / "processed_chunks.json"
        metadata_file = self.processed_dir / "chunk_metadata.json"
        embeddings_file = self.processed_dir / "chunk_embeddings.npz"
        
        if not all(f.exists() for f in [chunks_file, metadata_file, embeddings_file]):
            logger.warning("Missing embedding files, doing full rebuild...")
            self.full_rebuild()
            return
        
        # Load existing data
        with open(chunks_file, 'r') as f:
            existing_chunks = json.load(f)
        
        with open(metadata_file, 'r') as f:
            existing_metadata = json.load(f)
        
        embeddings_data = np.load(embeddings_file)
        existing_embeddings = embeddings_data['embeddings']
        
        # Process updated files
        processor = GodotDocsProcessor(
            output_dir=str(self.processed_dir),
            code_dir=str(self.project_dir),
        )
        updated_chunks = processor.process_code_files(list(files_to_update))
        
        # Remove old chunks for these files
        files_to_update_set = set(files_to_update)
        filtered_chunks = []
        filtered_metadata = []
        keep_indices = []
        
        for i, chunk in enumerate(existing_chunks):
            source = chunk.get('source', '')
            # Keep chunks that are not from the updated files
            if source not in files_to_update_set:
                filtered_chunks.append(chunk)
                if i < len(existing_metadata):
                    filtered_metadata.append(existing_metadata[i])
                    keep_indices.append(i)
        
        # Add new chunks
        filtered_chunks.extend(updated_chunks)
        
        # Generate embeddings for new chunks only
        temp_chunks_file = self.processed_dir / "temp_chunks.json"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        generator = EmbeddingsGenerator(
            chunks_file=str(temp_chunks_file),
            output_dir=str(self.processed_dir),
        )

        with open(temp_chunks_file, 'w') as f:
            json.dump(updated_chunks, f, indent=2)
        
        # Generate embeddings for new chunks
        generator.generate_embeddings()
        
        # Load new embeddings and metadata
        new_embeddings_data = np.load(self.processed_dir / "chunk_embeddings.npz")
        new_embeddings = new_embeddings_data['embeddings']
        
        with open(metadata_file, 'r') as f:
            new_metadata = json.load(f)
        
        # Combine old and new embeddings
        if keep_indices:
            old_embeddings = existing_embeddings[keep_indices]
            combined_embeddings = np.vstack([old_embeddings, new_embeddings])
        else:
            combined_embeddings = new_embeddings
        
        combined_metadata = filtered_metadata + new_metadata
        
        # Save combined results
        np.savez(
            embeddings_file,
            embeddings=combined_embeddings,
            metadata=new_embeddings_data['metadata']
        )
        
        with open(chunks_file, 'w') as f:
            json.dump(filtered_chunks, f, indent=2)
        
        with open(metadata_file, 'w') as f:
            json.dump(combined_metadata, f, indent=2)
        
        # Clean up temporary file
        temp_chunks_file.unlink()
        
        logger.info(f"Updated embeddings: {len(combined_embeddings)} total chunks")
    
    def full_rebuild(self):
        """Do a complete rebuild of all embeddings."""
        logger.info("Performing full rebuild of embeddings...")
        
        # Use the existing setup
        processor = GodotDocsProcessor(
            output_dir=str(self.processed_dir),
            code_dir=str(self.project_dir),
        )
        processor.process_documents()
        
        generator = EmbeddingsGenerator(
            chunks_file=str(self.processed_dir / "processed_chunks.json"),
            output_dir=str(self.processed_dir),
        )
        generator.generate_embeddings()
        
        # Update hashes after successful rebuild
        self.save_hashes()
        
        logger.info("Full rebuild completed")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Update code embeddings incrementally")
    parser.add_argument("--project-dir", type=str, required=True,
                       help="Path to your Godot project directory")
    parser.add_argument("--force-rebuild", action="store_true",
                       help="Force a complete rebuild instead of incremental update")
    parser.add_argument("--check-only", action="store_true",
                       help="Only check what files have changed, don't update")
    
    args = parser.parse_args()
    
    updater = IncrementalEmbeddingsUpdater(args.project_dir)
    
    if args.check_only:
        changed, new, deleted = updater.find_changed_files()
        print(f"Changed files: {len(changed)}")
        print(f"New files: {len(new)}")
        print(f"Deleted files: {len(deleted)}")
        
        if changed:
            print("\nChanged files:")
            for f in sorted(changed):
                print(f"  {f}")
        
        if new:
            print("\nNew files:")
            for f in sorted(new):
                print(f"  {f}")
        
        if deleted:
            print("\nDeleted files:")
            for f in sorted(deleted):
                print(f"  {f}")
    else:
        updater.update_embeddings(args.force_rebuild)

if __name__ == "__main__":
    main() 