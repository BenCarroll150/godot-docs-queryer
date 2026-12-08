#!/usr/bin/env python3
"""
Setup script for adding Godot project code to the RAG system.
This script helps you configure and process your Godot project files.
"""

import os
import sys
import json
from pathlib import Path
import argparse
import logging
from docs_processor import GodotDocsProcessor
from embeddings_generator import EmbeddingsGenerator
from app_config import load_app_settings
from godot_docs_source import resolve_docs_dir

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def find_godot_projects(search_dir: str = ".") -> list:
    """Find potential Godot projects by looking for project.godot files."""
    search_path = Path(search_dir)
    godot_projects = []
    
    for project_file in search_path.rglob("project.godot"):
        project_dir = project_file.parent
        # Skip if it's in a hidden directory or build directory
        if any(part.startswith('.') or part in ['build', 'dist', '__pycache__'] for part in project_dir.parts):
            continue
        godot_projects.append(project_dir)
    
    return godot_projects

def analyze_project(project_dir: Path) -> dict:
    """Analyze a Godot project directory and return file counts."""
    gd_files = list(project_dir.rglob("*.gd"))
    cs_files = list(project_dir.rglob("*.cs"))
    scene_files = list(project_dir.rglob("*.tscn"))
    
    return {
        "gdscript": len(gd_files),
        "csharp": len(cs_files),
        "scenes": len(scene_files),
        "total": len(gd_files) + len(cs_files) + len(scene_files)
    }

def main():
    parser = argparse.ArgumentParser(description="Set up Godot code for RAG system")
    parser.add_argument("--project-dir", type=str, help="Path to your Godot project directory")
    parser.add_argument("--search-dir", type=str, default=".", help="Directory to search for Godot projects")
    parser.add_argument("--docs-only", action="store_true", help="Only process documentation (no code)")
    parser.add_argument("--force", action="store_true", help="Force reprocessing even if files exist")
    parser.add_argument(
        "--refresh-docs",
        action="store_true",
        help="Download the configured Godot docs version and rebuild its index",
    )
    
    args = parser.parse_args()
    
    print("🎮 Godot Code RAG Setup")
    print("=" * 50)
    
    app_settings = load_app_settings()
    docs_config = app_settings.godot_docs

    # Determine project directory
    project_dir = None
    if args.docs_only:
        pass
    elif args.project_dir:
        project_dir = Path(args.project_dir)
        if not project_dir.exists():
            logger.error(f"Project directory doesn't exist: {project_dir}")
            return 1
        if not (project_dir / "project.godot").exists():
            logger.error(f"No project.godot found in: {project_dir}")
            return 1
    else:
        # Search for Godot projects
        print("🔍 Searching for Godot projects...")
        projects = find_godot_projects(args.search_dir)
        
        if not projects:
            print("❌ No Godot projects found.")
            print("   Please specify --project-dir or run from a directory containing Godot projects.")
            return 1
        
        if len(projects) == 1:
            project_dir = projects[0]
            print(f"✅ Found Godot project: {project_dir}")
        else:
            print(f"📂 Found {len(projects)} Godot projects:")
            for i, proj in enumerate(projects, 1):
                stats = analyze_project(proj)
                print(f"   {i}. {proj} ({stats['total']} files: {stats['gdscript']} .gd, {stats['csharp']} .cs, {stats['scenes']} .tscn)")
            
            while True:
                try:
                    choice = input(f"\nSelect project (1-{len(projects)}): ").strip()
                    idx = int(choice) - 1
                    if 0 <= idx < len(projects):
                        project_dir = projects[idx]
                        break
                    else:
                        print("Invalid choice. Please try again.")
                except (ValueError, KeyboardInterrupt):
                    print("\nOperation cancelled.")
                    return 1
    
    # Analyze the selected project
    stats = {"gdscript": 0, "csharp": 0, "scenes": 0, "total": 0}
    if project_dir:
        print(f"\n📊 Analyzing project: {project_dir}")
        stats = analyze_project(project_dir)
        print(f"   📝 GDScript files: {stats['gdscript']}")
        print(f"   🔷 C# files: {stats['csharp']}")
        print(f"   🎬 Scene files: {stats['scenes']}")
        print(f"   📁 Total code files: {stats['total']}")
    
    if stats['total'] == 0 and not args.docs_only:
        print("⚠️  No code files found. Will process documentation only.")
        args.docs_only = True
    
    # Check existing files
    processed_dir = app_settings.paths.processed_docs
    processed_chunks = processed_dir / "processed_chunks.json"
    chunk_embeddings = processed_dir / "chunk_embeddings.npz"
    chunk_metadata = processed_dir / "chunk_metadata.json"
    index_config_file = processed_dir / "index_config.json"
    index_config = {
        "documentation": {
            "version": docs_config.version,
            "language": docs_config.language,
            "local_dir": str(docs_config.local_dir),
        },
        "embeddings": {
            "model": app_settings.embeddings.model,
            "max_chunk_length": app_settings.embeddings.max_chunk_length,
            "overlap_tokens": app_settings.embeddings.overlap_tokens,
        },
    }
    try:
        indexed_config = json.loads(index_config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        indexed_config = None
    if not isinstance(indexed_config, dict):
        indexed_config = {}
    documentation_changed = (
        indexed_config.get("documentation") != index_config["documentation"]
    )
    embeddings_changed = indexed_config.get("embeddings") != index_config["embeddings"]
    needs_processing = (
        args.force
        or args.refresh_docs
        or documentation_changed
        or not processed_chunks.exists()
    )
    needs_embeddings = (
        args.force
        or args.refresh_docs
        or documentation_changed
        or embeddings_changed
        or needs_processing
        or not chunk_embeddings.exists()
        or not chunk_metadata.exists()
    )
    
    if not needs_processing and not needs_embeddings:
        print("\n✅ All files are up to date. Use --force to reprocess.")
        return 0
    
    # Process documents and code
    if needs_processing:
        print(f"\n🔄 Processing {'documentation only' if args.docs_only else 'documentation and code'}...")
        
        try:
            docs_dir = resolve_docs_dir(docs_config, refresh=args.refresh_docs)
            if args.docs_only:
                processor = GodotDocsProcessor(
                    docs_dir=str(docs_dir),
                    output_dir=str(processed_dir),
                )
            else:
                processor = GodotDocsProcessor(
                    docs_dir=str(docs_dir),
                    output_dir=str(processed_dir),
                    code_dir=str(project_dir),
                )
            
            processor.process_all_docs()
            print("✅ Document processing completed!")
            
        except Exception as e:
            logger.error(f"Error during document processing: {e}")
            return 1
    
    # Generate embeddings
    if needs_embeddings:
        print("\n🧠 Generating embeddings...")
        
        try:
            generator = EmbeddingsGenerator(
                chunks_file=str(processed_chunks),
                output_dir=str(processed_dir),
                model_name=app_settings.embeddings.model,
                max_chunk_length=app_settings.embeddings.max_chunk_length,
                overlap_tokens=app_settings.embeddings.overlap_tokens,
            )
            generator.generate_embeddings()
            print("✅ Embedding generation completed!")
            
        except Exception as e:
            logger.error(f"Error during embedding generation: {e}")
            return 1

    if needs_processing or needs_embeddings:
        processed_dir.mkdir(parents=True, exist_ok=True)
        index_config_file.write_text(json.dumps(index_config, indent=2), encoding="utf-8")
    
    print(f"\n🎉 Setup complete!")
    if project_dir:
        print(f"   📂 Project analyzed: {project_dir}")
    print(f"   📊 Code files processed: {stats['total']}")
    print(f"   🤖 Ready for RAG queries!")
    print(f"\n💡 You can now run your GUI and ask questions about:")
    print(f"   • Godot documentation")
    if not args.docs_only:
        print(f"   • Your project's code structure")
        print(f"   • Specific functions and classes")
        print(f"   • Scene configurations")
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 