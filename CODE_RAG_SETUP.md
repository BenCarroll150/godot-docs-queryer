# Adding Your Godot Code to the RAG System

This guide explains how to add your Godot project code to the documentation query system, allowing you to ask questions about both the Godot documentation AND your own code.

## 🚀 Quick Start

### Option 1: Automatic Project Detection
Run the setup script and let it find your Godot projects:

```bash
python setup_code_rag.py
```

The script will:
- Search for `project.godot` files in the current directory and subdirectories
- Show you a list of found projects to choose from
- Analyze and process your selected project

### Option 2: Specify Project Path
If you know your project path:

```bash
python setup_code_rag.py --project-dir "path/to/your/godot/project"
```

### Option 3: Search in Specific Directory
To search for projects in a specific directory:

```bash
python setup_code_rag.py --search-dir "C:\Projects\Godot"
```

## 🎯 Balanced Results: Docs vs Code

**Good news!** The system now intelligently balances results between documentation and your code:

### **New Source Balance Options in GUI:**
- **Balanced (60% docs, 40% code)** - ✅ **Recommended default**
- **All sources (by relevance)** - Pure similarity-based ranking
- **Documentation only** - Only Godot documentation
- **Code only** - Only your project code

### **Why Balanced is Better:**
When you ask "How do I implement player movement?", you get:
- **3 documentation chunks** about Godot's movement methods
- **2 code chunks** showing how YOU implemented it
- **Perfect learning opportunity** - see official docs + your own patterns

## ⚡ Incremental Updates: No More Full Rebuilds!

### **The Problem:** 
Previously, every code change required regenerating ALL embeddings (slow and annoying).

### **The Solution:** 
New incremental update system that only processes changed files!

### **Quick Update After Code Changes:**

```bash
# Check what files have changed (no processing)
python update_code_embeddings.py --project-dir "path/to/project" --check-only

# Update only changed files (fast!)
python update_code_embeddings.py --project-dir "path/to/project"
```

### **When to Use Each Method:**

| Scenario | Command | Time |
|----------|---------|------|
| **Daily development** | `python update_code_embeddings.py --project-dir "path/to/project"` | ~30 seconds |
| **Changed 1-5 files** | Same as above | ~10 seconds |
| **Major refactoring** | `python update_code_embeddings.py --project-dir "path/to/project" --force-rebuild` | ~5 minutes |
| **First time setup** | `python setup_code_rag.py` | ~5 minutes |

## 🔄 Recommended Workflow

### **Initial Setup (Once):**
1. Run `python setup_code_rag.py`
2. Select your project
3. Let it process everything (~5 minutes)
4. Start using the GUI!

### **Daily Development:**
1. Make changes to your code
2. Run `python update_code_embeddings.py --project-dir "path/to/project"`
3. Continue using the GUI with updated context

### **Weekly Maintenance:**
- The system automatically detects when to do full rebuilds
- If >50 files changed, it automatically does a full rebuild
- Generally, just run the incremental update and let it decide

## 📁 What Gets Processed

### **Code Files:**
- **GDScript files** (`.gd`) - Functions, classes, variables, signals
- **C# files** (`.cs`) - Classes, methods, properties  
- **Scene files** (`.tscn`) - Scene structure and node configurations
- **Resource files** (`.tres`) - Custom resources and configurations

### **Processing Features:**
- **Smart chunking** - Each function/class gets its own chunk
- **Context preservation** - Keeps class context for methods
- **Metadata tracking** - Tracks file paths and code structure
- **Duplicate detection** - Avoids processing the same content twice

## 🛠 Advanced Usage

### **File Watching (Optional):**
Set up automatic updates when files change:

```bash
# Windows (using PowerShell)
$watcher = New-Object System.IO.FileSystemWatcher
$watcher.Path = "path/to/your/project"
$watcher.IncludeSubdirectories = $true
$watcher.Filter = "*.gd"
$watcher.NotifyFilter = [System.IO.NotifyFilters]::LastWrite
$action = { python update_code_embeddings.py --project-dir "path/to/project" }
Register-ObjectEvent $watcher "Changed" -Action $action
```

### **Integration with Your IDE:**
Add a build task or script to your IDE that runs the incremental update:

```json
// VS Code task example
{
    "label": "Update Code Embeddings",
    "type": "shell",
    "command": "python",
    "args": ["update_code_embeddings.py", "--project-dir", "${workspaceFolder}"],
    "group": "build",
    "presentation": {
        "echo": true,
        "reveal": "always",
        "focus": false,
        "panel": "shared"
    }
}
```

## 🎪 Example Queries That Work Great

### **Mixed Documentation + Code Questions:**
- "How should I implement player movement vs how I currently do it?"
- "What's the difference between the docs' enemy AI and mine?"
- "Show me Godot's recommended signal patterns and my current usage"

### **Code Analysis Questions:**
- "What classes in my project use Area2D?"
- "How do I handle player input in my project?"
- "What scripts have unused functions?"

### **Documentation Questions:**
- "How do I use TileMap in Godot 4?"
- "What's the difference between _process and _physics_process?"
- "How do I implement save/load systems?"

## 🔧 Troubleshooting

### **"No Code Results Found":**
- Check that your project path is correct
- Verify `.gd`, `.cs`, or `.tscn` files exist
- Run with `--check-only` to see what files are detected

### **"Embeddings Out of Date":**
- Run `python update_code_embeddings.py --project-dir "path/to/project"`
- If that fails, try `--force-rebuild`

### **"Too Many Documentation Results":**
- Change Source Balance to "Balanced" or "Code only"
- Increase similarity threshold to get more relevant results

### **"Process Takes Too Long":**
- Use incremental updates instead of full rebuilds
- Consider excluding large auto-generated files

## 📈 Performance Tips

### **Faster Updates:**
- Use incremental updates for daily development
- Only do full rebuilds after major refactoring
- Exclude test files and auto-generated content

### **Better Results:**
- Use "Balanced" mode for learning and comparison
- Use "Code only" when debugging your specific implementation
- Use "Documentation only" when learning new Godot features

### **Storage Management:**
- Hash file tracks changes: `processed_docs/file_hashes.json`
- Embeddings are stored efficiently in NumPy format
- Metadata is stored as JSON for easy inspection

---

**Happy coding!** 🎮 Your AI assistant now knows both Godot's capabilities AND your specific implementation patterns. 