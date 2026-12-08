from typing import List, Dict, Optional, Union, Tuple, cast
from dataclasses import dataclass, field
import json
from datetime import datetime
import requests
import re
from transformers import AutoTokenizer
import os
from app_config import load_app_settings


APP_SETTINGS = load_app_settings()
DEFAULT_MODEL: str = APP_SETTINGS.chat.model
DEFAULT_SYSTEM_PROMPT: str = APP_SETTINGS.chat.system_prompt_for(
    APP_SETTINGS.godot_docs.base_url
)
DEFAULT_API_URL: str = APP_SETTINGS.chat.api_url
DEFAULT_TOKENIZER: str = APP_SETTINGS.chat.tokenizer
DEFAULT_API_KEY_ENV: str = APP_SETTINGS.chat.api_key_env

@dataclass
class Message:
    """Represents a single message in the conversation."""
    role: str
    content: str
    thoughts: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    tokens: int = 0

@dataclass
class RAGContext:
    """Represents a context item for RAG (Retrieval Augmented Generation)."""
    content: str
    source: str
    score: float
    def print_context(self) -> str:
        return f"From {self.source} (relevance: {self.score:.2f}):\n{self.content}\n"

@dataclass
class ConversationConfig:
    """Configuration for a conversation."""
    name: str
    system_prompt: str
    context_files: List[str] = field(default_factory=list)
    max_history: int = 100
    api_url: str = DEFAULT_API_URL
    model_name: str = DEFAULT_MODEL
    tokenizer_name: str = DEFAULT_TOKENIZER
    api_key_env: str = DEFAULT_API_KEY_ENV
    temperature: float = APP_SETTINGS.chat.temperature
    max_new_tokens: int = APP_SETTINGS.chat.max_new_tokens
    max_context_length: int = APP_SETTINGS.chat.max_context_length
    request_timeout_seconds: float = APP_SETTINGS.chat.request_timeout_seconds
    rag_contexts: Optional[List[RAGContext]] = None


    def __post_init__(self):
        """Load context from files after initialization."""
        self._load_context()
    
    def _load_context(self) -> None:
        """Load context from all specified files."""
        context_parts = []
        for file_path in self.context_files:
            try:
                with open(file_path, 'r') as f:
                    context_parts.append(f.read().strip())
            except FileNotFoundError:
                print(f"Warning: Context file not found: {file_path}")
            except Exception as e:
                print(f"Error loading context file {file_path}: {str(e)}")
        
        if context_parts:
            self.system_prompt = f"{self.system_prompt}\n\nContext:\n{chr(10).join(context_parts)}"
    
    def reload_context(self) -> None:
        """Reload context from files."""
        self._load_context()

class ConversationManager:
    def __init__(
        self,
        config: Optional[ConversationConfig] = None,
        system_prompt: Optional[str] = None,
        max_history: int = 100,
        api_url: str = DEFAULT_API_URL,
        model_name: str = DEFAULT_MODEL,
        temperature: float = APP_SETTINGS.chat.temperature,
        max_new_tokens: int = APP_SETTINGS.chat.max_new_tokens,
        max_context_length: int = APP_SETTINGS.chat.max_context_length,
        rag_contexts: Optional[List[RAGContext]] = None,
        tokenizer_name: str = DEFAULT_TOKENIZER,
        api_key_env: str = DEFAULT_API_KEY_ENV,
    ):
        """
        Initialize the conversation manager.
        
        Args:
            config: Configuration for the conversation
            system_prompt: The initial system prompt (ignored if config is provided)
            max_history: Maximum number of messages to keep in history
            api_url: URL of the vLLM chat completions API
            model_name: Name of the model to use
            temperature: Sampling temperature (0.0 to 1.0)
            max_new_tokens: Maximum number of tokens to generate
            max_context_length: Maximum context length for the model
        """
        # Create config from arguments if not provided
        if not config:
            config = ConversationConfig(
                name="default",
                system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
                max_history=max_history,
                api_url=api_url,
                model_name=model_name,
                tokenizer_name=tokenizer_name,
                api_key_env=api_key_env,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                max_context_length=max_context_length,
                rag_contexts=rag_contexts
            )
        
        self.config = config
        self.messages: List[Message] = []
        self.total_tokens: int = 0
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, use_fast=True)
        self._add_system_message()
    
    def _parse_thinking(self, text: str) -> Tuple[str, Optional[str]]:
        """
        Parse the model's output to separate thinking from response.
        
        Args:
            text: The raw text from the model
            
        Returns:
            Tuple of (cleaned_response, thinking) where thinking might be None
        """
        # Common thinking patterns
        thinking_patterns: List[str] = [
            r"<think>(.*?)</think>",  # XML-style thinking tags
            r"\[thinking\](.*?)\[/thinking\]",  # BBCode-style thinking
            r"Thinking:(.*?)(?=\n\n|\Z)",  # "Thinking:" prefix
            r"Let me think about this:(.*?)(?=\n\n|\Z)",  # Common thinking phrases
            r"First, I should consider:(.*?)(?=\n\n|\Z)",
            r"Let me analyze this:(.*?)(?=\n\n|\Z)",
            r"Here's my thought process:(.*?)(?=\n\n|\Z)",
        ]
        
        # Try each pattern
        for pattern in thinking_patterns:
            match: Optional[re.Match[str]] = re.search(pattern, text, re.DOTALL)
            if match:
                thinking = match.group(1).strip()
                # Remove the thinking section from the response
                response = re.sub(pattern, '', text, flags=re.DOTALL).strip()
                return response, thinking
        
        # If no thinking pattern found, return the whole text as response
        return text, None
    
    def _count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string."""
        return len(self.tokenizer.encode(text))
    
    def _add_system_message(self) -> None:
        """Add the system prompt as the first message."""
        tokens = self._count_tokens(self.config.system_prompt)
        self.messages.append(Message(
            role="system",
            content=self.config.system_prompt,
            tokens=tokens
        ))
        self.total_tokens += tokens
    
    def add_user_message(self, content: str) -> None:
        """Add a user message to the conversation."""
        tokens = self._count_tokens(content)
        self.messages.append(Message(role="user", content=content, tokens=tokens))
        self.total_tokens = sum(m.tokens for m in self.messages)
        self._trim_history()
    
    def add_assistant_message(self, content: str, thoughts: Optional[str] = None) -> None:
        """Add an assistant message to the conversation."""
        tokens = self._count_tokens(content)
        if thoughts:
            tokens += self._count_tokens(thoughts)
        self.messages.append(Message(role="assistant", content=content, thoughts=thoughts, tokens=tokens))
        self.total_tokens = sum(m.tokens for m in self.messages)
        self._trim_history()
    
    def _trim_history(self) -> None:
        """Trim conversation history so total tokens + max_new_tokens <= max context length. Deletes oldest messages first"""
        # Always keep system prompt
        system_msg = self.messages[0]
        kept_newest: list[Message] = []
        
        available_tokens = self.config.max_context_length - self.config.max_new_tokens
        
        current_tokens = system_msg.tokens
        for msg in reversed(self.messages[1:]): # newest to oldest
            msg_tokens = msg.tokens
            if current_tokens + msg_tokens <= available_tokens:
                kept_newest.append(msg)
                current_tokens += msg_tokens
            else:
                print(f"Message exceeded available tokens, dropping history")
                break
        
        self.messages = [system_msg, *reversed(kept_newest)]
        self.total_tokens = sum(m.tokens for m in self.messages)
    
    def get_messages(self) -> List[Dict[str, str]]:
        """
        Get the conversation messages in the format expected by the API.
        System messages are always returned first.
        
        Returns:
            List of message dictionaries with 'role' and 'content' keys
        """
        # Ensure system message is first and properly formatted
        messages = []
        
        # First, add system message if it exists
        system_msg = next((msg for msg in self.messages if msg.role == "system"), None)
        if system_msg:
            messages.append({
                "role": "system",
                "content": system_msg.content
            })
        
        # Then add all other messages
        for msg in self.messages:
            if msg.role != "system":  # Skip system message as it's already added
                formatted_msg = {
                    "role": msg.role,
                    "content": msg.content
                }
                
                # For assistant messages, include thoughts in the content if available
                if msg.role == "assistant" and msg.thoughts:
                    formatted_msg["content"] = f"<think>{msg.thoughts}</think>\n{msg.content}"
                
                messages.append(formatted_msg)
        
        return messages
    
    def inject_rag_context(self, contexts: List[RAGContext]) -> None:
        """
        Inject RAG context into the conversation.
        
        Args:
            contexts: List of RAGContext objects containing the context to inject
        """
        self.config.rag_contexts = contexts
        # Format the context into a string
        context_str = "Context Information:\n"
        for ctx in contexts:
            context_str += f"\nFrom {ctx.source} (relevance: {ctx.score:.2f}):\n{ctx.content}\n"
        
        # Add the context to the system message
        if self.messages and self.messages[0].role == "system":
            self.messages[0].content += f"\n\n{context_str}"
            self.messages[0].tokens = self._count_tokens(self.messages[0].content)
            self.total_tokens = sum(m.tokens for m in self.messages)

    def clear_rag_context(self) -> None:
        """Clear any injected RAG context from the conversation."""
        if self.messages and self.messages[0].role == "system":
            # Reset to original system prompt
            self.messages[0].content = self.config.system_prompt
            self.messages[0].tokens = self._count_tokens(self.messages[0].content)
            self.total_tokens = sum(m.tokens for m in self.messages)
            # Clear the stored contexts
            self.config.rag_contexts = None
    
    def chat(
        self,
        message: str,
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None
    ) -> Dict[str, Union[str, int, float, List[RAGContext], None]]:
        """
        Send a message to the vLLM API and get the response.
        
        Args:
            message: The message to send
            temperature: Optional override for temperature
            max_new_tokens: Optional override for max tokens
        
        Returns:
            Dictionary containing the API response
        """
        api_key = None
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"API key environment variable '{self.config.api_key_env}' is not set."
                )

        # Add user message to history
        self.add_user_message(message)
        
        rag_context = self.config.rag_contexts
        
        # Check if we're within context limits
        total_tokens: int = self.total_tokens
        
        if total_tokens > self.config.max_context_length:
            print(f"Warning: Token count {total_tokens} exceeds max context length {self.config.max_context_length}!")
        if max_new_tokens is None:
            max_new_tokens = self.config.max_new_tokens
        max_new_tokens = min(
            max_new_tokens,
            max(1, self.config.max_context_length - self.total_tokens),
        )
        
        # Prepare payload for vLLM OpenAI-compatible API
        messages = self.get_messages()
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens
        }
        
        # Send request to API
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            response = requests.post(
                self.config.api_url,
                headers=headers,
                json=payload,
                timeout=self.config.request_timeout_seconds,
            )
            response.raise_for_status()
            result = response.json()
        finally:
            self.clear_rag_context()
        
        # Extract the assistant's response from the vLLM format
        raw_response = result["choices"][0]["message"]["content"]
        
        # Parse thinking from response
        cleaned_response, thinking = self._parse_thinking(raw_response)
        
        # Add assistant's response to history (using cleaned response and thoughts)
        self.add_assistant_message(cleaned_response, thinking)
        usage = result.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        if not isinstance(completion_tokens, int):
            completion_tokens = self._count_tokens(cleaned_response)
        # Format the response to match the expected structure
        return {
            "response": cleaned_response,
            "raw_response": raw_response,
            "thoughts": thinking,
            "tokens_generated": completion_tokens,
            "total_tokens": self.total_tokens,
            "context": rag_context
        }
        
        
    def clear_history(self) -> None:
        """Clear the conversation history, keeping only the system prompt."""
        self.total_tokens = self.messages[0].tokens  # Keep only system message tokens
        self.messages = [self.messages[0]]  # Keep only the system message
    
    def save_conversation(self, filename: str) -> None:
        """Save the conversation to a JSON file."""
        conversation_data = []
        for msg in self.messages:
            msg_dict = {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
                "tokens": msg.tokens
            }
            if msg.thoughts:
                msg_dict["thoughts"] = msg.thoughts
            conversation_data.append(msg_dict)
            
        with open(filename, 'w') as f:
            json.dump(conversation_data, f, indent=2)
    
    def load_conversation(self, filename: str) -> None:
        """Load a conversation from a JSON file."""
        with open(filename, 'r') as f:
            messages_data = json.load(f)
            self.messages = []
            self.total_tokens = 0
            for msg_data in messages_data:
                # Handle both old and new format messages
                thoughts = msg_data.get("thoughts")
                tokens = msg_data.get("tokens", 0)
                self.messages.append(Message(
                    role=msg_data["role"],
                    content=msg_data["content"],
                    thoughts=thoughts,
                    timestamp=msg_data.get("timestamp", datetime.now().isoformat()),
                    tokens=tokens
                ))
                self.total_tokens += tokens
    
    def get_last_message(self) -> Optional[Message]:
        """Get the last message in the conversation."""
        return self.messages[-1] if self.messages else None
    
    def get_last_user_message(self) -> Optional[Message]:
        """Get the last user message in the conversation."""
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg
        return None


    def print_response(
        self,
        response: Dict[str, Union[str, int, float, List[RAGContext], None]],
    ) -> str:
        """Pretty print the API response."""
        response_str = ""
        response_str += ("\n" + "="*50)
        response_str += ("RESPONSE")
        response_str += ("="*50)
        response_str += str(response["response"]).strip()
        
        if response["thoughts"]:
            response_str += ("\n" + "="*50)
            response_str += ("THOUGHTS")
            response_str += ("="*50)
            response_str += str(response["thoughts"]).strip()
        
        
        if response["context"]:
            response_str += ("\n" + "="*50)
            response_str += ("RAG CONTEXT")
            response_str += ("="*50)
            for ctx in cast(List[RAGContext], response["context"]):
                response_str += ctx.print_context()
            response_str += ("="*50 + "\n")
        
        response_str += ("\n" + "="*50)
        response_str += ("DETAILS")
        response_str += ("="*50)
        response_str += (f"Tokens generated: {response['tokens_generated']}")
        response_str += (f"Total tokens in conversation: {response['total_tokens']}")
        response_str += ("="*50 + "\n")
        
        return response_str


def interactive_chat(conv: ConversationManager) -> None:
    """Run an interactive chat session with the model."""
    print("\nStarting interactive chat session. Type 'exit' or 'quit' to end, 'clear' to clear history.")
    print("="*50)
    
    # Create log file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = APP_SETTINGS.paths.logs
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = os.path.join(str(log_dir), f"conversation_{timestamp}.log")
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"Conversation started at {datetime.now().isoformat()}\n")
        f.write(f"System prompt: {conv.config.system_prompt}\n")
        f.write("="*50 + "\n\n")
    
    while True:
        try:
            # Get user input
            user_input = input("\nYou: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['exit', 'quit']:
                print("\nEnding chat session.")
                break
            elif user_input.lower() == 'clear':
                conv.clear_history()
                print("\nConversation history cleared.")
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write("\n[History cleared]\n")
                continue
            elif not user_input:
                continue
            
            # Get response
            response = conv.chat(user_input)
            
            # Print response without thoughts
            print(f"\n{conv.config.name}:", str(response["response"]).strip())
            
            # Log full conversation including thoughts
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"\nYou: {user_input}\n")
                f.write(f"{conv.config.name}: {str(response['response']).strip()}\n")
                if response["thoughts"]:
                    f.write(f"\n[Thoughts]:\n{str(response['thoughts']) .strip()}\n")
                f.write("-"*50 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nEnding chat session.")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"\n[Error]: {str(e)}\n")
    
    # Log session end
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"\nConversation ended at {datetime.now().isoformat()}\n")
    
    print(f"\nConversation logged to: {log_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Chat with an AI model")
    parser.add_argument("--interactive", action="store_true",
                      help="Run in interactive mode")
    parser.add_argument("--message", type=str,
                      help="Single message to send (non-interactive mode)")
    parser.add_argument("--character", type=str,
                      help="Character to use (e.g., 'cultist')")
    parser.add_argument("--context-dir", type=str, default="context",
                      help="Directory containing character context files")
    
    args = parser.parse_args()
    
    # Create config if character specified
    # Looks for a file in the context directory with the same name as the character
    config = None
    if args.character:
        character_context_file = os.path.join(args.context_dir, "character.txt")
        details_context_file = os.path.join(args.context_dir, f"{args.character}.txt")
        config = ConversationConfig(
            name=args.character,
            system_prompt=f"{args.character}.",
            context_files=[character_context_file, details_context_file]
        )
    
    # Create conversation manager with config
    conv = ConversationManager(config=config)
    
    if args.interactive:
        interactive_chat(conv)
    elif args.message:
        print(conv.print_response(conv.chat(args.message)))
    else:
        # Default test message if no arguments provided
        message = "What is the weather in Tokyo?"
        print(conv.print_response(conv.chat(message)))