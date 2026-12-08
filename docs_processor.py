import os
import json
from pathlib import Path
from typing import List, Dict, Optional
import logging
from bs4 import BeautifulSoup, Tag
from multiprocessing import Pool, cpu_count
from functools import partial
import re
from app_config import load_app_settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
APP_SETTINGS = load_app_settings()

class GodotDocsProcessor:
    def __init__(
        self,
        docs_dir: str = str(APP_SETTINGS.godot_docs.local_dir),
        output_dir: str = str(APP_SETTINGS.paths.processed_docs),
        code_dir: Optional[str] = None,
    ):
        """
        Initialize the Godot documentation processor for HTML files and optionally code files.
        Args:
            docs_dir: Directory containing the Godot HTML documentation
            output_dir: Directory where processed chunks will be stored
            code_dir: Optional directory containing your Godot project code
        """
        self.docs_dir = Path(docs_dir)
        self.output_dir = Path(output_dir)
        self.code_dir = Path(code_dir) if code_dir else None
        self.output_dir.mkdir(parents=True, exist_ok=True)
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
            if not isinstance(main_content, Tag):
                return []
            chunks = []
            current_chunk = []
            current_heading = None
            for element in main_content.find_all(["h1", "h2", "h3", "p", "pre", "code"]):
                if not isinstance(element, Tag):
                    continue
                if element.name in ["h1", "h2", "h3"]:
                    if current_chunk:
                        chunks.append({
                            "heading": self.clean_text(current_heading) if current_heading else "",
                            "content": "\n".join(current_chunk),
                            "source": f"godot-docs/{html_file.relative_to(self.docs_dir).as_posix()}",
                            "type": "documentation"
                        })
                        current_chunk = []
                    current_heading = element.get_text()
                elif element.name in ["p", "pre", "code"]:
                    text = element.get_text()
                    if text:
                        current_chunk.append(self.clean_text(text))
            if current_chunk:
                chunks.append({
                    "heading": self.clean_text(current_heading) if current_heading else "",
                    "content": "\n".join(self.clean_text(part) for part in current_chunk),
                    "source": f"godot-docs/{html_file.relative_to(self.docs_dir).as_posix()}",
                    "type": "documentation"
                })
            logger.info(f"Processed {html_file} - {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error processing {html_file}: {str(e)}")
            return []

    def process_gdscript_file(self, gd_file: Path) -> List[Dict[str, str]]:
        """
        Process a GDScript file and extract functions, classes, and other meaningful chunks.
        Args:
            gd_file: Path to the .gd file
        Returns:
            List of dictionaries containing processed content and metadata
        """
        try:
            with open(gd_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            chunks = []
            lines = content.split('\n')
            current_chunk = []
            current_heading = None
            current_indent = 0
            
            # Add file overview chunk
            relative_path = gd_file.relative_to(self.code_dir) if self.code_dir else gd_file
            file_info = f"File: {relative_path}"
            
            # Extract class name and extends if present
            class_info = []
            for line in lines[:20]:  # Check first 20 lines for class info
                line = line.strip()
                if line.startswith('class_name '):
                    class_info.append(line)
                elif line.startswith('extends '):
                    class_info.append(line)
                elif line.startswith('@tool') or line.startswith('@export'):
                    class_info.append(line)
            
            if class_info:
                file_info += "\n" + "\n".join(class_info)
            
            i = 0
            while i < len(lines):
                line = lines[i].rstrip()
                stripped = line.strip()
                
                # Skip empty lines and comments (but keep them in chunks)
                if not stripped or stripped.startswith('#'):
                    if current_chunk:
                        current_chunk.append(line)
                    i += 1
                    continue
                
                # Detect functions, signals, variables, and classes
                if (stripped.startswith('func ') or 
                    stripped.startswith('signal ') or 
                    stripped.startswith('var ') or 
                    stripped.startswith('@export') or
                    stripped.startswith('const ') or
                    stripped.startswith('enum ') or
                    stripped.startswith('class ')):
                    
                    # Save previous chunk if exists
                    if current_chunk and current_heading:
                        chunks.append({
                            "heading": current_heading,
                            "content": "\n".join(current_chunk),
                            "source": str(gd_file),
                            "type": "code_gdscript"
                        })
                        current_chunk = []
                    
                    # Start new chunk
                    if stripped.startswith('func '):
                        func_name = stripped.split('(')[0].replace('func ', '')
                        current_heading = f"Function: {func_name}"
                    elif stripped.startswith('signal '):
                        signal_name = stripped.split('(')[0].replace('signal ', '')
                        current_heading = f"Signal: {signal_name}"
                    elif stripped.startswith('var ') or stripped.startswith('@export'):
                        # Handle export vars and regular vars
                        if stripped.startswith('@export'):
                            current_chunk.append(line)
                            i += 1
                            if i < len(lines):
                                next_line = lines[i].strip()
                                if next_line.startswith('var '):
                                    var_name = next_line.split(':')[0].split('=')[0].replace('var ', '').strip()
                                    current_heading = f"Variable: {var_name} (exported)"
                                    line = lines[i]
                                else:
                                    current_heading = "Export annotation"
                            else:
                                current_heading = "Export annotation"
                        else:
                            var_name = stripped.split(':')[0].split('=')[0].replace('var ', '').strip()
                            current_heading = f"Variable: {var_name}"
                    elif stripped.startswith('const '):
                        const_name = stripped.split(':')[0].split('=')[0].replace('const ', '').strip()
                        current_heading = f"Constant: {const_name}"
                    elif stripped.startswith('enum '):
                        enum_name = stripped.split('{')[0].replace('enum ', '').strip()
                        current_heading = f"Enum: {enum_name}"
                    elif stripped.startswith('class '):
                        class_name = stripped.split(':')[0].replace('class ', '').strip()
                        current_heading = f"Class: {class_name}"
                    
                    current_chunk.append(line)
                    current_indent = len(line) - len(line.lstrip())
                    
                    # For functions, collect the entire function body
                    if stripped.startswith('func '):
                        i += 1
                        while i < len(lines):
                            next_line = lines[i].rstrip()
                            next_stripped = next_line.strip()
                            next_indent = len(next_line) - len(next_line.lstrip()) if next_line.strip() else current_indent + 1
                            
                            # Continue until we reach a line with same or less indentation (and not empty/comment)
                            if (next_stripped and 
                                not next_stripped.startswith('#') and 
                                next_indent <= current_indent and
                                not next_stripped.startswith('func ') and
                                not next_stripped.startswith('signal ') and
                                not next_stripped.startswith('var ') and
                                not next_stripped.startswith('@export') and
                                not next_stripped.startswith('const ') and
                                not next_stripped.startswith('enum ') and
                                not next_stripped.startswith('class ')):
                                break
                            
                            current_chunk.append(next_line)
                            i += 1
                        continue
                
                else:
                    # Regular code line
                    if current_chunk:
                        current_chunk.append(line)
                    elif not current_heading:
                        # Start file overview chunk
                        current_heading = f"File Overview: {relative_path}"
                        current_chunk = [file_info, "", line]
                
                i += 1
            
            # Add final chunk
            if current_chunk and current_heading:
                chunks.append({
                    "heading": current_heading,
                    "content": "\n".join(current_chunk),
                    "source": str(gd_file),
                    "type": "code_gdscript"
                })
            
            logger.info(f"Processed {gd_file} - {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing {gd_file}: {str(e)}")
            return []

    def process_csharp_file(self, cs_file: Path) -> List[Dict[str, str]]:
        """
        Process a C# file and extract classes, methods, and other meaningful chunks.
        Args:
            cs_file: Path to the .cs file
        Returns:
            List of dictionaries containing processed content and metadata
        """
        try:
            with open(cs_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            chunks = []
            lines = content.split('\n')
            current_chunk = []
            current_heading = None
            brace_count = 0
            in_method = False
            
            relative_path = cs_file.relative_to(self.code_dir) if self.code_dir else cs_file
            
            for i, line in enumerate(lines):
                stripped = line.strip()
                
                # Skip empty lines and comments in detection (but keep in chunks)
                if not stripped or stripped.startswith('//') or stripped.startswith('/*'):
                    if current_chunk:
                        current_chunk.append(line)
                    continue
                
                # Detect classes, methods, properties
                if (any(keyword in stripped for keyword in ['class ', 'interface ', 'struct ']) and 
                    not stripped.startswith('//') and '{' not in stripped[:stripped.find('class')] if 'class' in stripped else True):
                    
                    # Save previous chunk
                    if current_chunk and current_heading:
                        chunks.append({
                            "heading": current_heading,
                            "content": "\n".join(current_chunk),
                            "source": str(cs_file),
                            "type": "code_csharp"
                        })
                        current_chunk = []
                    
                    # Extract class name
                    for keyword in ['class ', 'interface ', 'struct ']:
                        if keyword in stripped:
                            class_name = stripped.split(keyword)[1].split(':')[0].split('{')[0].strip()
                            current_heading = f"{keyword.strip().title()}: {class_name}"
                            break
                    
                    current_chunk = [line]
                    brace_count = line.count('{') - line.count('}')
                
                elif any(keyword in stripped for keyword in ['public ', 'private ', 'protected ', 'internal ']) and ('(' in stripped or '=>' in stripped or 'get;' in stripped):
                    
                    # This might be a method or property
                    if current_chunk and current_heading and not in_method:
                        chunks.append({
                            "heading": current_heading,
                            "content": "\n".join(current_chunk),
                            "source": str(cs_file),
                            "type": "code_csharp"
                        })
                        current_chunk = []
                    
                    # Extract method/property name
                    if '(' in stripped:  # Method
                        method_parts = stripped.split('(')[0].split()
                        method_name = method_parts[-1] if method_parts else "Unknown"
                        current_heading = f"Method: {method_name}"
                    elif 'get;' in stripped or 'set;' in stripped:  # Property
                        prop_parts = stripped.split('{')[0].split()
                        prop_name = prop_parts[-1] if prop_parts else "Unknown"
                        current_heading = f"Property: {prop_name}"
                    
                    current_chunk = [line]
                    brace_count = line.count('{') - line.count('}')
                    in_method = True
                
                else:
                    if current_chunk:
                        current_chunk.append(line)
                        brace_count += line.count('{') - line.count('}')
                        
                        # If we're in a method and braces are balanced, end the chunk
                        if in_method and brace_count <= 0:
                            chunks.append({
                                "heading": current_heading,
                                "content": "\n".join(current_chunk),
                                "source": str(cs_file),
                                "type": "code_csharp"
                            })
                            current_chunk = []
                            current_heading = None
                            in_method = False
                            brace_count = 0
                    elif not current_heading:
                        # Start file overview
                        current_heading = f"File Overview: {relative_path}"
                        current_chunk = [line]
            
            # Add final chunk
            if current_chunk and current_heading:
                chunks.append({
                    "heading": current_heading,
                    "content": "\n".join(current_chunk),
                    "source": str(cs_file),
                    "type": "code_csharp"
                })
            
            logger.info(f"Processed {cs_file} - {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing {cs_file}: {str(e)}")
            return []

    def process_scene_file(self, scene_file: Path) -> List[Dict[str, str]]:
        """
        Process a .tscn scene file and extract meaningful information.
        Args:
            scene_file: Path to the .tscn file
        Returns:
            List of dictionaries containing processed content and metadata
        """
        try:
            with open(scene_file, "r", encoding="utf-8") as f:
                content = f.read()
            
            relative_path = scene_file.relative_to(self.code_dir) if self.code_dir else scene_file
            
            # Extract key information from scene file
            lines = content.split('\n')
            scene_info = []
            nodes = []
            current_node = None
            
            for line in lines:
                line = line.strip()
                if line.startswith('[node'):
                    if current_node:
                        nodes.append(current_node)
                    current_node = {'definition': line, 'properties': []}
                elif line.startswith('[') and current_node:
                    # End of current node
                    nodes.append(current_node)
                    current_node = None
                elif current_node and '=' in line:
                    current_node['properties'].append(line)
                elif line.startswith('[gd_scene') or line.startswith('[sub_resource'):
                    scene_info.append(line)
            
            if current_node:
                nodes.append(current_node)
            
            chunks = []
            
            # Scene overview chunk
            overview = f"Scene File: {relative_path}\n\n"
            if scene_info:
                overview += "Scene Configuration:\n" + "\n".join(scene_info[:5])  # First 5 lines
            
            chunks.append({
                "heading": f"Scene: {scene_file.stem}",
                "content": overview,
                "source": str(scene_file),
                "type": "code_scene"
            })
            
            # Node chunks (group multiple small nodes together)
            current_nodes_chunk = []
            for node in nodes:
                node_text = node['definition']
                if node['properties']:
                    node_text += "\n" + "\n".join(node['properties'][:10])  # First 10 properties
                
                current_nodes_chunk.append(node_text)
                
                # Create chunk every 3 nodes or if chunk is getting long
                if len(current_nodes_chunk) >= 3 or len("\n".join(current_nodes_chunk)) > 1000:
                    chunks.append({
                        "heading": f"Scene Nodes: {scene_file.stem}",
                        "content": "\n\n".join(current_nodes_chunk),
                        "source": str(scene_file),
                        "type": "code_scene"
                    })
                    current_nodes_chunk = []
            
            # Add remaining nodes
            if current_nodes_chunk:
                chunks.append({
                    "heading": f"Scene Nodes: {scene_file.stem}",
                    "content": "\n\n".join(current_nodes_chunk),
                    "source": str(scene_file),
                    "type": "code_scene"
                })
            
            logger.info(f"Processed {scene_file} - {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing {scene_file}: {str(e)}")
            return []

    def process_code_files(self) -> List[Dict[str, str]]:
        """
        Process all code files in the code directory.
        Returns:
            List of all code chunks
        """
        if not self.code_dir or not self.code_dir.exists():
            logger.info("No code directory specified or directory doesn't exist. Skipping code processing.")
            return []
        
        all_code_chunks = []
        
        # Process GDScript files
        gd_files = list(self.code_dir.rglob("*.gd"))
        logger.info(f"Found {len(gd_files)} GDScript files")
        for gd_file in gd_files:
            chunks = self.process_gdscript_file(gd_file)
            all_code_chunks.extend(chunks)
        
        # Process C# files
        cs_files = list(self.code_dir.rglob("*.cs"))
        logger.info(f"Found {len(cs_files)} C# files")
        for cs_file in cs_files:
            chunks = self.process_csharp_file(cs_file)
            all_code_chunks.extend(chunks)
        
        # Process scene files
        scene_files = list(self.code_dir.rglob("*.tscn"))
        logger.info(f"Found {len(scene_files)} scene files")
        for scene_file in scene_files:
            chunks = self.process_scene_file(scene_file)
            all_code_chunks.extend(chunks)
        
        logger.info(f"Total code chunks processed: {len(all_code_chunks)}")
        return all_code_chunks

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

        # Process code files if code directory is specified
        code_chunks = self.process_code_files()
        all_chunks.extend(code_chunks)

        # Save all chunks to a single JSON file
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, indent=2)
        
        doc_chunks = len(all_chunks) - len(code_chunks)
        logger.info(f"Documentation chunks processed: {doc_chunks}")
        logger.info(f"Code chunks processed: {len(code_chunks)}")
        logger.info(f"Total chunks processed: {len(all_chunks)}")
        logger.info(f"All chunks saved to: {self.chunks_file}")

if __name__ == "__main__":
    # Example usage - modify the code_dir path to point to your Godot project
    processor = GodotDocsProcessor(code_dir="path/to/your/godot/project")
    processor.process_all_docs() 