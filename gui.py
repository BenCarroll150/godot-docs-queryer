import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QTextEdit, QLineEdit, QPushButton, 
                            QLabel, QSplitter, QCheckBox, QSpinBox, QDoubleSpinBox,
                            QScrollArea, QSizePolicy, QTextBrowser, QComboBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QSizeF
from PyQt6.QtGui import QFont, QTextCursor, QTextBlockFormat
import logging
from datetime import datetime
from conversation import ConversationManager, RAGContext
from retrieval_system import RetrievalSystem
from rich.console import Console
from rich.markdown import Markdown
import markdown
from html import escape as html_escape
from urllib.parse import quote, urljoin
from app_config import load_app_settings

APP_SETTINGS = load_app_settings()

class QueryWorker(QThread):
    """Worker thread for processing queries."""
    finished = pyqtSignal(dict, arguments=["result"])
    error = pyqtSignal(str, arguments=["error"])

    def __init__(self, manager, retriever, query, num_results, threshold, balance_sources, source_filter):
        super().__init__()
        self.manager = manager
        self.retriever = retriever
        self.query = query
        self.num_results = num_results
        self.threshold = threshold
        self.balance_sources = balance_sources
        self.source_filter = source_filter
        
    def run(self):
        try:
            # Get relevant context using retrieve method
            results = self.retriever.retrieve(
                self.query,
                max_results=self.num_results,
                similarity_threshold=self.threshold,
                balance_sources=self.balance_sources,
                source_filter=self.source_filter
            )
            
            # Convert results to RAGContext objects
            contexts = [
                RAGContext(
                    content=result['content'],
                    source=f"{result['source']} - {result['heading']}" if result['heading'] else result['source'],
                    score=result['similarity']
                )
                for result in results
            ]
            
            # Inject context and get response
            self.manager.inject_rag_context(contexts)
            response = self.manager.chat(self.query)
            
            # Add the contexts to the response
            response['context'] = contexts
            
            self.finished.emit(response)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Godot Documentation Query System")
        self.setMinimumSize(1200, 800)
        
        # Set application style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QTextEdit {
                background-color: white;
                border: 1px solid #ccc;
                border-radius: 4px;
                padding: 8px;
                color: #333333;
            }
            QLineEdit {
                padding: 8px;
                border: 1px solid #ccc;
                border-radius: 4px;
                background-color: white;
                color: #333333;
            }
            QPushButton {
                padding: 8px 16px;
                background-color: #0078d4;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #106ebe;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QLabel {
                color: #333333;
            }
            QSpinBox, QDoubleSpinBox {
                padding: 4px;
                border: 1px solid #ccc;
                border-radius: 4px;
                background-color: white;
                color: #333333;
            }
            QSpinBox::up-button, QDoubleSpinBox::up-button {
                background-color: #f0f0f0;
                border: 1px solid #ccc;
                border-radius: 2px;
            }
            QSpinBox::down-button, QDoubleSpinBox::down-button {
                background-color: #f0f0f0;
                border: 1px solid #ccc;
                border-radius: 2px;
            }
            QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
                color: #333333;
            }
            QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
                color: #333333;
            }
            QCheckBox {
                spacing: 8px;
                color: #333333;
            }
            QSplitter::handle {
                background-color: #ccc;
                width: 1px;
            }
            QSplitter::handle:hover {
                background-color: #0078d4;
            }
            QScrollArea {
                background-color: white;
                border: 1px solid #ccc;
                border-radius: 4px;
            }
        """)
        
        # Initialize systems
        self.initialize_systems()
        
        # Create main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)  # Make the splitter handle thinner
        layout.addWidget(splitter)
        
        # Left panel (chat)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 16, 0)  # Add right margin
        left_layout.setSpacing(8)
        
        # Chat scroll area
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setStyleSheet("""
            QScrollArea {
                background-color: white;
                border: 1px solid #ccc;
                border-radius: 4px;
            }
        """)
        
        # Container inside the scroll area
        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.chat_layout.setSpacing(12)
        self.chat_layout.setContentsMargins(24, 16, 24, 16)  # Add margins to chat layout
        
        self.chat_scroll.setWidget(self.chat_container)
        left_layout.addWidget(self.chat_scroll)
        
        # Input area
        input_layout = QHBoxLayout()
        input_layout.setSpacing(8)
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("Enter your query about Godot...")
        self.query_input.returnPressed.connect(self.process_query)
        input_layout.addWidget(self.query_input)
        
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.process_query)
        input_layout.addWidget(self.send_button)
        
        left_layout.addLayout(input_layout)
        
        # Right panel (settings and context)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(16, 0, 0, 0)  # Add left margin
        right_layout.setSpacing(8)
        
        # Settings group
        settings_group = QWidget()
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(8)
        
        # Number of results
        results_layout = QHBoxLayout()
        results_layout.setSpacing(8)
        results_layout.addWidget(QLabel("Number of Results:"))
        self.num_results = QSpinBox()
        self.num_results.setRange(1, max(10, APP_SETTINGS.retrieval.max_results))
        self.num_results.setValue(APP_SETTINGS.retrieval.max_results)
        results_layout.addWidget(self.num_results)
        settings_layout.addLayout(results_layout)
        
        # Similarity threshold
        threshold_layout = QHBoxLayout()
        threshold_layout.setSpacing(8)
        threshold_layout.addWidget(QLabel("Similarity Threshold:"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.0, 1.0)
        self.threshold.setSingleStep(0.1)
        self.threshold.setValue(APP_SETTINGS.retrieval.similarity_threshold)
        threshold_layout.addWidget(self.threshold)
        settings_layout.addLayout(threshold_layout)
        
        # Show thoughts checkbox
        self.show_thoughts = QCheckBox("Show Model's Thoughts")
        self.show_thoughts.setChecked(False)
        settings_layout.addWidget(self.show_thoughts)
        
        # Source balance controls
        balance_layout = QHBoxLayout()
        balance_layout.setSpacing(8)
        balance_layout.addWidget(QLabel("Source Balance:"))
        
        self.source_balance = QComboBox()
        self.source_balance.addItems([
            "Balanced (60% docs, 40% code)",
            "All sources (by relevance)",
            "Documentation only",
            "Code only"
        ])
        self.source_balance.setCurrentIndex(
            0 if APP_SETTINGS.retrieval.balance_sources else 1
        )
        balance_layout.addWidget(self.source_balance)
        settings_layout.addLayout(balance_layout)
        
        # Clear button
        self.clear_button = QPushButton("Clear Conversation")
        self.clear_button.clicked.connect(self.clear_conversation)
        settings_layout.addWidget(self.clear_button)
        
        right_layout.addWidget(settings_group)
        
        # Context display
        right_layout.addWidget(QLabel("Retrieved Context:"))
        
        # Create scroll area for context
        self.context_scroll = QScrollArea()
        self.context_scroll.setWidgetResizable(True)
        self.context_scroll.setStyleSheet("""
            QScrollArea {
                background-color: white;
                border: 1px solid #ccc;
                border-radius: 4px;
            }
        """)
        
        # Container inside the scroll area
        self.context_container = QWidget()
        self.context_layout = QVBoxLayout(self.context_container)
        self.context_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.context_layout.setSpacing(12)
        self.context_layout.setContentsMargins(24, 16, 24, 16)
        
        self.context_scroll.setWidget(self.context_container)
        right_layout.addWidget(self.context_scroll)
        
        # Add panels to splitter
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)  # Chat panel gets more space
        splitter.setStretchFactor(1, 1)
        
        # Initialize console for markdown rendering
        self.console = Console()
        
        # Set up logging
        self.setup_logging()
        
        # Show welcome message
        self.display_welcome_message()
        
    def initialize_systems(self):
        """Initialize the conversation and retrieval systems."""
        # Initialize retrieval system
        self.retriever = RetrievalSystem()
        
        self.manager = ConversationManager()

    def setup_logging(self):
        """Set up logging configuration."""
        log_dir = APP_SETTINGS.paths.logs
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"godot_docs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
    def adjust_bubble_height(self, bubble):
        """Adjust the height of a QTextBrowser to fit its content."""
        bubble.document().setTextWidth(bubble.viewport().width())
        doc_height = bubble.document().size().height()
        bubble.setMinimumHeight(int(doc_height) + 20)
        bubble.setMaximumHeight(int(doc_height) + 20)

    def display_welcome_message(self):
        """Display welcome message in the chat display."""
        welcome_text = """# Welcome to the Godot Documentation Query System!"""
        
        # Create welcome message bubble
        welcome_bubble = QTextBrowser()
        welcome_bubble.setHtml(markdown_to_html(welcome_text))
        welcome_bubble.setOpenExternalLinks(True)
        welcome_bubble.setStyleSheet("""
            QTextBrowser {
                border: 1px solid #e0e0e0;
                background-color: white;
                padding: 24px;
                border-radius: 12px;
                font-family: 'Segoe UI', sans-serif;
                font-size: 14px;
                color: #333333;
            }
            pre {
                background-color: #f6f8fa;
                border-radius: 6px;
                padding: 12px;
                font-family: Consolas, monospace;
                white-space: pre-wrap;
                word-wrap: break-word;
            }
            code {
                background-color: #f6f8fa;
                padding: 2px 4px;
                border-radius: 4px;
                font-family: Consolas, monospace;
            }
        """)

        # Set size policy
        welcome_bubble.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        # Resize to content
        welcome_bubble.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        welcome_bubble.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        # Force layout update
        viewport = welcome_bubble.viewport()
        document = welcome_bubble.document()
        if viewport is not None and document is not None:
            document.setTextWidth(viewport.width())
            document.setPageSize(QSizeF(viewport.size()))
        
        # Get document height and add padding
        doc_height = document.size().height() if document is not None else 0
        padding = 64  # Increased padding for taller bubbles
        welcome_bubble.setMinimumHeight(int(doc_height) + padding)
        welcome_bubble.setMaximumHeight(int(doc_height) + padding)
        
        # Add directly to chat layout
        self.chat_layout.addWidget(welcome_bubble)

    def process_query(self):
        """Process the user's query."""
        query = self.query_input.text().strip()
        if not query:
            return
            
        # Disable input while processing
        self.query_input.setEnabled(False)
        self.send_button.setEnabled(False)
        
        # Add user message to chat
        self.add_message_to_chat(query, is_user=True)
        
        # Clear input
        self.query_input.clear()
        
        # Determine source balance settings
        balance_option = self.source_balance.currentText()
        if balance_option.startswith("Balanced"):
            balance_sources = True
            source_filter = "all"
        elif balance_option.startswith("All sources"):
            balance_sources = False
            source_filter = "all"
        elif balance_option.startswith("Documentation"):
            balance_sources = False
            source_filter = "docs"
        elif balance_option.startswith("Code"):
            balance_sources = False
            source_filter = "code"
        else:
            balance_sources = True
            source_filter = "all"
        
        # Create worker for processing
        self.worker = QueryWorker(
            self.manager,
            self.retriever,
            query,
            self.num_results.value(),
            self.threshold.value(),
            balance_sources,
            source_filter
        )
        
        # Connect signals
        self.worker.finished.connect(self.handle_response)
        self.worker.error.connect(self.handle_error)
        
        # Start processing
        self.worker.start()

    def handle_response(self, response: dict):
        """Handle the response from the worker."""
        # Add assistant's response to chat
        self.add_message_to_chat(response['response'])
        
        # Show thoughts if enabled
        if self.show_thoughts.isChecked() and response.get('thoughts'):
            self.add_message_to_chat(response['thoughts'])
        
        # Update context display
        # Clear existing context widgets
        while self.context_layout.count():
            item = self.context_layout.takeAt(0)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
        
        if response.get('context'):
            for ctx in response['context']:
                # Create context bubble
                bubble = QTextBrowser()
                bubble.setReadOnly(True)
                bubble.setOpenExternalLinks(True)
                bubble.setStyleSheet("""
                    QTextBrowser {
                        border: 1px solid #e0e0e0;
                        background-color: #f8f9fa;
                        padding: 24px;
                        border-radius: 12px;
                        font-family: 'Segoe UI', sans-serif;
                        font-size: 14px;
                        color: #333333;
                    }
                    pre {
                        background-color: #f6f8fa;
                        border-radius: 6px;
                        padding: 12px;
                        font-family: Consolas, monospace;
                        white-space: pre-wrap;
                        word-wrap: break-word;
                    }
                    code {
                        background-color: #f6f8fa;
                        padding: 2px 4px;
                        border-radius: 4px;
                        font-family: Consolas, monospace;
                    }
                """)
                
                # Set size policy
                bubble.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                
                # Create content with source info
                # Extract just the file path from the source (remove any additional text after the file path)
                file_path = ctx.source.split(" - ")[0] if " - " in ctx.source else ctx.source
                
                # Determine if this is code or documentation and style accordingly
                is_code = ctx.source.endswith(('.gd', '.cs', '.tscn'))
                source_type = "📁 Code" if is_code else "📖 Docs"
                
                if file_path.startswith("godot-docs"):
                    relative_path = file_path.replace("\\", "/").removeprefix("godot-docs/")
                    relative_path = relative_path.removeprefix(
                        f"{APP_SETTINGS.godot_docs.version}/"
                    )
                    source_path = urljoin(
                        APP_SETTINGS.godot_docs.base_url,
                        quote(relative_path, safe="/"),
                    )
                    source_link = f'<a href="{html_escape(source_path, quote=True)}" style="color: #0078d4; text-decoration: none;">{html_escape(ctx.source)}</a>'
                else:
                    # For code files, just show the path without making it a link
                    source_link = f'<span style="color: #666666;">{ctx.source}</span>'
                
                content = f"""
                    <div style="margin-bottom: 8px; color: #666666; font-size: 12px;">{source_type} from {source_link} (relevance: {ctx.score:.2f})</div>
                    <div style="white-space: pre-wrap; font-family: {'"Consolas", "Monaco", "Lucida Console", monospace' if is_code else '"Segoe UI", sans-serif'}; background-color: {'#f8f8f8' if is_code else 'white'}; padding: {'8px' if is_code else '0'}; border-radius: {'4px' if is_code else '0'};">{ctx.content}</div>
                """
                bubble.setHtml(content)
                
                # Resize to content
                bubble.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                bubble.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                
                # Force layout update
                document = bubble.document()
                viewport = bubble.viewport()
                if document is not None and viewport is not None:
                    document.setTextWidth(viewport.width())
                    document.setPageSize(QSizeF(viewport.size()))

                    # Get document height and add padding
                    doc_height = document.size().height()
                    padding = 48  # Account for the QTextBrowser's padding
                    bubble.setMinimumHeight(int(doc_height) + padding)
                    bubble.setMaximumHeight(int(doc_height) + padding)
                
                # Add to layout
                self.context_layout.addWidget(bubble)
        else:
            while self.context_layout.count():
                item = self.context_layout.takeAt(0)
                if item is None:
                    continue
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            
        # Re-enable input
        self.query_input.setEnabled(True)
        self.send_button.setEnabled(True)
        self.query_input.setFocus()
            
    def handle_error(self, error_message: str):
        """Handle any errors that occur during processing."""
        self.add_message_to_chat(f"Error: {error_message}")
        
        # Clear existing context widgets
        while self.context_layout.count():
            item = self.context_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        
        # Re-enable input
        self.query_input.setEnabled(True)
        self.send_button.setEnabled(True)
        self.query_input.setFocus()

    def add_message_to_chat(self, message: str, is_user: bool = False):
        """Add a message to the chat display with proper formatting."""
        # Create message bubble
        bubble = QTextBrowser()
        bubble.setHtml(markdown_to_html(message))
        bubble.setOpenExternalLinks(True)
        bubble.setStyleSheet(f"""
            QTextBrowser {{
                border: 1px solid #e0e0e0;
                background-color: {"#daf1ff" if is_user else "white"};
                padding: 24px;
                border-radius: 12px;
                font-family: 'Segoe UI', sans-serif;
                font-size: {"24px" if is_user else "14px"};
                color: #333333;
            }}
            pre {{
                background-color: #f6f8fa;
                border-radius: 6px;
                padding: 12px;
                font-family: Consolas, monospace;
                white-space: pre-wrap;
                word-wrap: break-word;
            }}
            code {{
                background-color: #f6f8fa;
                padding: 2px 4px;
                border-radius: 4px;
                font-family: Consolas, monospace;
            }}
        """)

        # Set size policy
        bubble.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        # Resize to content
        bubble.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bubble.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        # Force layout update
        document = bubble.document()
        viewport = bubble.viewport()
        if document is not None and viewport is not None:
            document.setTextWidth(viewport.width())
            document.setPageSize(QSizeF(viewport.size()))
        
        # Get document height and add padding
        doc_height = document.size().height() if document is not None else 0
        padding = 64  # Increased padding for taller bubbles
        bubble.setMinimumHeight(int(doc_height) + padding)
        bubble.setMaximumHeight(int(doc_height) + padding)

        if is_user:
            # For user messages, create a container to right-align
            container = QHBoxLayout()
            container.setContentsMargins(0, 0, 0, 0)
            container.addStretch()
            container.addWidget(bubble)
            
            wrapper = QWidget()
            wrapper.setLayout(container)
            self.chat_layout.addWidget(wrapper)
        else:
            # For assistant messages, add directly to chat layout
            self.chat_layout.addWidget(bubble)

        # Auto-scroll to bottom
        scrollbar = self.chat_scroll.verticalScrollBar()
        if scrollbar is not None:
            QTimer.singleShot(0, lambda: scrollbar.setValue(scrollbar.maximum()))

    def clear_conversation(self):
        """Clear the conversation history."""
        self.manager.clear_history()
        
        # Clear all widgets from the chat layout
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
        
        # Show welcome message
        self.display_welcome_message()

def markdown_to_html(md_text):
    """Convert markdown text to HTML with proper styling."""
    html = markdown.markdown(md_text, extensions=['fenced_code', 'codehilite', 'tables'])
    return f"""<div style='font-family: Segoe UI; font-size: 14px;'>
        <style>
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 10px 0;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                text-align: left;
            }}
            th {{
                background-color: #f2f2f2;
                font-weight: bold;
            }}
            tr:nth-child(even) {{
                background-color: #f9f9f9;
            }}
        </style>
        {html}
    </div>"""

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 