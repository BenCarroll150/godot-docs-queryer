import argparse
import logging
from pathlib import Path
from conversation import ConversationManager, RAGContext
from retrieval_system import RetrievalSystem
import sys
import os
from datetime import datetime
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# Set up rich console
console = Console()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_argparse() -> argparse.ArgumentParser:
    """Set up command line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Godot Documentation Query System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (default)
  python main.py

  # Single query mode
  python main.py --query "How do I create a new scene?"

  # Custom number of results
  python main.py --query "What is a Node?" --num-results 3

  # Adjust similarity threshold
  python main.py --query "How to use signals?" --threshold 0.7
        """
    )

    # Main mode selection
    mode_group = parser.add_mutually_exclusive_group(required=False)
    mode_group.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode (default if no mode specified)"
    )
    mode_group.add_argument(
        "--query", "-q",
        type=str,
        help="Single query to process"
    )

    # Optional arguments
    parser.add_argument(
        "--num-results", "-n",
        type=int,
        default=5,
        help="Number of results to retrieve (default: 5)"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Similarity threshold for results (default: 0.5)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--log-file",
        type=str,
        help="Path to log file (default: logs/conversation_<timestamp>.log)"
    )

    return parser

def create_log_directory():
    """Create logs directory if it doesn't exist."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    return log_dir

def setup_logging(args):
    """Set up logging configuration."""
    log_level = logging.DEBUG if args.verbose else logging.INFO
    
    # Create logs directory
    log_dir = create_log_directory()
    
    # Set up log file
    if args.log_file:
        log_file = Path(args.log_file)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"conversation_{timestamp}.log"
    
    # Configure logging
    handlers = [logging.FileHandler(log_file)]
    
    # Only add console handler if verbose mode is enabled
    if args.verbose:
        handlers.append(logging.StreamHandler(sys.stdout))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    
    logger.info(f"Logging to {log_file}")

def initialize_systems():
    """Initialize the conversation and retrieval systems."""
    # Initialize retrieval system
    retriever = RetrievalSystem()
    
    # Initialize conversation manager with Godot-specific system prompt
    system_prompt = """You are a helpful assistant that can answer questions about the Godot engine. 
    Use only the context provided to answer the question. If you don't know the answer, or the information 
    is not in the context, say so. You may then use your knowledge of the Godot engine to answer the question.
    If a function is mentioned and the function signature is in your context, provide the full function signature.
    Reference the source of the information in your response. List all sources you used to answer the question.
    Godot documentation is at https://docs.godotengine.org/en/stable/[THE PATH FROM godot-docs/ ONWARDS]"""
    
    manager = ConversationManager(system_prompt=system_prompt)
    
    return manager, retriever

def format_response(response: dict, show_details: bool = False) -> str:
    """Format the response in a clean, readable way."""
    # Create a markdown string with the response
    markdown_text = response["response"].strip()
    
    # Add thoughts if available and verbose mode is enabled
    if show_details and response.get("thoughts"):
        markdown_text += "\n\n**Thoughts:**\n"
        markdown_text += response["thoughts"].strip() + "\n"
    
    # Add sources if available
    if show_details:
        if response["context"]:
            markdown_text += "\n\n**Sources:**\n"
            for ctx in response["context"]:
                markdown_text += f"- {ctx.source}\n"
    
    # Add details if requested
    if show_details:
        markdown_text += "\n\n**Details:**\n"
        markdown_text += f"- Tokens generated: {response['tokens_generated']}\n"
        markdown_text += f"- Total tokens: {response['total_tokens']}\n"
        if response['generation_time'] > 0:
            markdown_text += f"- Generation time: {response['generation_time']:.2f}s\n"
    
    return markdown_text

def process_single_query(query: str, manager: ConversationManager, 
                        retriever: RetrievalSystem, num_results: int, 
                        threshold: float, verbose: bool = False) -> None:
    """Process a single query and display results."""
    #logger.info(f"Processing query: {query}")
    
    # Retrieve relevant context
    results = retriever.retrieve(query, max_results=num_results, 
                               similarity_threshold=threshold)
    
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
    manager.inject_rag_context(contexts)
    response = manager.chat(query)
    
    # Print formatted response using rich
    markdown_text = format_response(response, show_details=verbose)
    console.print(Panel(Markdown(markdown_text), border_style="blue"))
    
    # Clear context for next query
    manager.clear_rag_context()

def interactive_mode(manager: ConversationManager, retriever: RetrievalSystem,
                    num_results: int, threshold: float, verbose: bool = False) -> None:
    """Run the system in interactive mode."""
    console.print("\n[bold blue]Welcome to the Godot Documentation Query System![/bold blue]")
    console.print("Type 'exit' or 'quit' to end, 'clear' to clear history.")
    console.print("Type 'help' for available commands.")
    console.print("Type 'verbose' to toggle detailed output.")
    console.print("="*50)
    
    show_details = verbose
    
    while True:
        try:
            # Get user input
            user_input = input("\nQuery: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['exit', 'quit']:
                console.print("\n[bold blue]Exiting.[/bold blue]")
                break
            elif user_input.lower() == 'clear':
                manager.clear_history()
                console.print("\n[bold]Conversation history cleared.[/bold]")
                continue
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif user_input.lower() == 'verbose':
                show_details = not show_details
                console.print(f"\n[bold]Detailed output {'enabled' if show_details else 'disabled'}.[/bold]")
                continue
            elif not user_input:
                continue
            
            # Process query
            process_single_query(user_input, manager, retriever, 
                               num_results, threshold, show_details)
            
        except KeyboardInterrupt:
            console.print("\n\n[bold blue]Exiting.[/bold blue]")
            break
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            console.print(f"\n[bold red]Error:[/bold red] {str(e)}")

def print_help():
    """Print help information."""
    help_text = """
[bold]Available commands:[/bold]
  exit, quit  - Exit the program
  clear      - Clear conversation history
  help       - Show this help message
  verbose    - Toggle detailed output

[bold]Query tips:[/bold]
  - Be specific in your questions
  - Include class names when asking about specific features
  - Ask about specific methods or properties
  - Use natural language, the system will understand
    """
    console.print(Panel(help_text, title="Help", border_style="green"))

def main():
    """Main entry point for the application."""
    # Parse command line arguments
    parser = setup_argparse()
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args)
    
    try:
        # Initialize systems
        manager, retriever = initialize_systems()
        
        # Run in appropriate mode (default to interactive if no mode specified)
        if args.query:
            process_single_query(args.query, manager, retriever, 
                               args.num_results, args.threshold, args.verbose)
        else:
            interactive_mode(manager, retriever, args.num_results, 
                           args.threshold, args.verbose)
            
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
