import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict, Optional, Set, Tuple, Union
import logging
from pathlib import Path
import json
import spacy
from collections import Counter
import re
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from dataclasses import dataclass
from threading import Lock
import time
from difflib import SequenceMatcher
from rapidfuzz import fuzz, process

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ExpansionResult:
    """Result of query expansion."""
    original_query: str
    expanded_query: str
    expansions: Dict[str, List[Tuple[str, float]]]  # word -> [(expansion, score), ...]
    weighted_query: str  # Format: word^score word^score ...
    corrections: Dict[str, str]  # original -> corrected

class QueryExpander:
    def __init__(
        self,
        model_name: str = "intfloat/e5-base-v2",
        cache_file: Optional[Path] = Path("processed_docs/word_embeddings.joblib"),
        vocab_file: Optional[Path] = Path("processed_docs/vocabulary.json"),
        similarity_threshold: float = 0.7,
        technical_similarity_threshold: float = 0.3,  # Lower threshold for technical terms
        max_expansions: int = 3,
        min_word_freq: int = 5,
        batch_size: int = 32,
        cache_lock_timeout: float = 10.0,
        fuzzy_match_threshold: float = 0.8  # Threshold for fuzzy matching
    ):
        """
        Initialize the query expander.
        Args:
            model_name: Name of the model to use for embeddings
            cache_file: Path to cache word embeddings
            vocab_file: Path to vocabulary file
            similarity_threshold: Minimum similarity for word expansion
            technical_similarity_threshold: Lower threshold for technical terms
            max_expansions: Maximum number of expansions per word
            min_word_freq: Minimum word frequency to include in vocabulary
            batch_size: Batch size for embedding generation
            cache_lock_timeout: Timeout for cache file locks in seconds
            fuzzy_match_threshold: Threshold for fuzzy matching (0-1)
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Load spaCy for POS tagging
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.info("Downloading spaCy model...")
            spacy.cli.download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        self.similarity_threshold = similarity_threshold
        self.technical_similarity_threshold = technical_similarity_threshold
        self.max_expansions = max_expansions
        self.min_word_freq = min_word_freq
        self.batch_size = batch_size
        self.cache_lock_timeout = cache_lock_timeout
        self.fuzzy_match_threshold = fuzzy_match_threshold
        
        # Initialize cache lock
        self._cache_lock = Lock()
        
        # Load or create word embeddings cache
        self.cache_file = cache_file
        self.vocab_file = vocab_file
        self.word_embeddings = {}
        self.vocabulary = set()
        
        # Load vocabulary and embeddings
        self._load_vocabulary()
        self._load_or_create_cache()
        
        # Precompute embeddings for vocabulary if needed
        self._precompute_vocab_embeddings()
    
    def format_input(self, text: str) -> str:
        """
        Format input text for the model.
        Args:
            text: Input text
        Returns:
            Formatted text
        """
        if self.model_name.startswith("intfloat/e5"):
            return f"query: meaning of '{text}'"
        return text
    
    def _load_vocabulary(self) -> None:
        """Load or create vocabulary from corpus."""
        if self.vocab_file and self.vocab_file.exists():
            try:
                with open(self.vocab_file, 'r') as f:
                    self.vocabulary = set(json.load(f))
                logger.info(f"Loaded vocabulary with {len(self.vocabulary)} words")
            except Exception as e:
                logger.warning(f"Error loading vocabulary: {str(e)}")
                self.vocabulary = set()
        else:
            logger.info("No vocabulary file found, will create from corpus")
    
    def _preprocess_text(self, text: str) -> List[str]:
        """
        Preprocess text by splitting compound words and normalizing case.
        Args:
            text: Input text
        Returns:
            List of preprocessed words
        """
        # First, protect quoted strings and paths
        protected = []
        def protect_quotes(match: re.Match) -> str:
            protected.append(match.group(0))
            return f"__PROTECTED_{len(protected)-1}__"
        
        def clean_text(text: str) -> str:
            # Replace newlines with spaces.
            text = re.sub(r'\n', ' ', text)
            # Split PascalCase and camelCase into words
            text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
            text = re.sub(r'([0-9])([A-Z])', r'\1 \2', text)
            text = re.sub(r'([A-Z])([A-Z][a-z])', r'\1 \2', text)
            # Split snake_case into words
            text = re.sub(r'_', ' ', text)
            # Split numbers from letters
            text = re.sub(r'([a-z])([0-9])', r'\1 \2', text)
            text = re.sub(r'([0-9])([a-z])', r'\1 \2', text)
            
            # Merge digit + d/D (e.g., '3 d' or '2 d' to '3d', case-insensitive)
            text = re.sub(r'(\d)\s*[dD]\b', r'\1d', text)
            
            # Clean punctuation
            text = re.sub(r'[.,;:!?()\[\]{}"\']+', ' ', text)
            return [word.lower() for word in text.split()]
        
        # Protect quoted strings (including empty quotes)
        text = re.sub(r'"[^"]*"', protect_quotes, text)
        
        # Protect full paths (must contain at least one slash, e.g., node/path/to/object)
        text = re.sub(r'\b[\w]+(?:/[\w]+)+\b', protect_quotes, text)

        # Protect version numbers (e.g., "4.x", "3.5", "4.0.1", "3.5.2", "4.0a", "3.5b", "4.0rc1", "4.0-stable", "3.5-beta", "4.0_1")
        text = re.sub(r'\b\d+(?:\.\d+)*(?:[a-z]+(?:-\w+)?|\.[a-z]+(?:-\w+)?|(?:[a-z]+\d+)?|(?:-\w+)?|(?:_\d+)?)?\b', protect_quotes, text)

        subtexts = re.split(r'__PROTECTED_\d+__', text)

        clean_texts = []
        for subtext in subtexts:
            clean_texts.extend(clean_text(subtext))
            if protected:
                clean_texts.append(protected.pop(0))
        return clean_texts

    def build_vocabulary(self, corpus: List[str]) -> None:
        """
        Build vocabulary from corpus.
        Args:
            corpus: List of text documents
        """
        # Count word frequencies
        word_freq = Counter()
        for text in corpus:
            # Preprocess text
            words = self._preprocess_text(text)
            # Only add non-empty words after cleaning
            word_freq.update(word for word in words if word)
        
        # Create a mapping of cleaned words to their original forms
        # This helps us keep the most frequent version of each word
        cleaned_to_original = {}
        for word, freq in word_freq.items():
            if freq >= self.min_word_freq:
                cleaned = self._preprocess_text(word)[0] if self._preprocess_text(word) else word
                if cleaned:
                    # If we've seen this cleaned word before, keep the more frequent version
                    if cleaned not in cleaned_to_original or word_freq[word] > word_freq[cleaned_to_original[cleaned]]:
                        cleaned_to_original[cleaned] = word
        
        # Use the deduplicated, cleaned words for vocabulary
        self.vocabulary = set(cleaned_to_original.keys())
        
        # Save vocabulary
        if self.vocab_file:
            with open(self.vocab_file, 'w') as f:
                json.dump(list(self.vocabulary), f)
        
        logger.info(f"Built vocabulary with {len(self.vocabulary)} words")
    
    def _precompute_vocab_embeddings(self) -> None:
        """Precompute embeddings for vocabulary words."""
        # Get words that need embeddings
        words_to_embed = [word for word in self.vocabulary 
                         if word not in self.word_embeddings]
        
        if not words_to_embed:
            return
        
        logger.info(f"Precomputing embeddings for {len(words_to_embed)} words")
        
        # Process in batches
        for i in range(0, len(words_to_embed), self.batch_size):
            batch = words_to_embed[i:i + self.batch_size]
            
            # Prepare batch
            texts = [self.format_input(word) for word in batch]
            
            # Tokenize and prepare input
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                
                # Use mean pooling
                attention_mask = inputs['attention_mask']
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                
                # Move to CPU and convert to numpy
                embeddings = embeddings.cpu().numpy()
                
                # Cache embeddings
                for word, embedding in zip(batch, embeddings):
                    self.word_embeddings[word] = embedding
        
        # Save updated cache
        self._save_cache()
    
    def _load_or_create_cache(self) -> None:
        """Load word embeddings from cache or create new cache."""
        if self.cache_file and self.cache_file.exists():
            try:
                with self._cache_lock:
                    self.word_embeddings = joblib.load(self.cache_file)
                logger.info(f"Loaded {len(self.word_embeddings)} word embeddings from cache")
            except Exception as e:
                logger.warning(f"Error loading cache: {str(e)}")
                self.word_embeddings = {}
        else:
            logger.info("No cache found, will create new embeddings as needed")
    
    def _save_cache(self) -> None:
        """Save word embeddings to cache."""
        if self.cache_file:
            try:
                # Try to acquire lock with timeout
                if self._cache_lock.acquire(timeout=self.cache_lock_timeout):
                    try:
                        joblib.dump(self.word_embeddings, self.cache_file)
                        logger.info(f"Saved {len(self.word_embeddings)} word embeddings to cache")
                    finally:
                        self._cache_lock.release()
                else:
                    logger.warning("Could not acquire lock for cache save, skipping")
            except Exception as e:
                logger.warning(f"Error saving cache: {str(e)}")
    
    def get_word_embedding(self, word: str) -> np.ndarray:
        """
        Get embedding for a word, using cache if available.
        Args:
            word: Word to get embedding for
        Returns:
            Word embedding as numpy array
        """
        # Check cache first
        if word in self.word_embeddings:
            return self.word_embeddings[word]
        
        # Generate new embedding
        with torch.no_grad():
            # Format input for model
            text = self.format_input(word)
            
            # Tokenize and prepare input
            inputs = self.tokenizer(
                text,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate embedding
            outputs = self.model(**inputs)
            
            # Use mean pooling
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            embedding = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            
            # Move to CPU and convert to numpy
            embedding = embedding.cpu().numpy()
            
            # Cache the embedding
            self.word_embeddings[word] = embedding
            self._save_cache()
            
            return embedding
    
    def is_technical_term(self, word: str) -> bool:
        """
        Check if a word is likely a technical term.
        Args:
            word: Word to check
        Returns:
            True if the word appears to be a technical term
        """
        # Check for common technical term patterns
        return (
            '_' in word or  # Contains underscore
            word.isupper() or  # All caps
            any(c.isupper() for c in word[1:]) or  # CamelCase
            word.isdigit() or  # All numbers
            any(c.isdigit() for c in word)  # Contains numbers
        )
    
    def find_closest_word(self, word: str) -> Optional[str]:
        """
        Find the closest word in vocabulary using fuzzy matching.
        Args:
            word: Word to find closest match for
        Returns:
            Closest matching word if found, None otherwise
        """
        if word in self.vocabulary:
            return word
        
        # Try fuzzy matching
        matches = process.extract(
            word,
            self.vocabulary,
            scorer=fuzz.ratio,
            limit=1,
            score_cutoff=int(self.fuzzy_match_threshold * 100)
        )
        
        if matches:
            match, score, _ = matches[0]  # Unpack all three values
            # logger.info(f"Found fuzzy match for '{word}': '{match}' (score: {score/100:.2f})")
            return match
        
        return None
    
    def find_similar_words(self, word: str) -> List[Tuple[str, float]]:
        """
        Find similar words using embedding similarity.
        Args:
            word: Word to find similar words for
        Returns:
            List of (word, similarity) tuples
        """
        # Clean the input word
        cleaned_word = self._preprocess_text(word)[0] if self._preprocess_text(word) else word
        
        # Try to find the word in vocabulary or get closest match
        word = self.find_closest_word(cleaned_word)
        if not word:
            logger.warning(f"Word '{cleaned_word}' not found in vocabulary and no close matches")
            return []
        
        if word not in self.word_embeddings:
            logger.warning(f"Word '{word}' not found in embeddings")
            return []
        
        # Get target embedding
        target = self.word_embeddings[word].reshape(1, -1)
        
        # Get all other embeddings
        keys = list(self.word_embeddings.keys())
        matrix = np.stack([self.word_embeddings[w] for w in keys])
        
        # Compute similarities
        similarities = cosine_similarity(target, matrix)[0]
        
        # Use appropriate threshold based on word type
        is_technical = self.is_technical_term(word)
        threshold = (self.technical_similarity_threshold 
                    if is_technical 
                    else self.similarity_threshold)
        
        # Filter and sort results, cleaning each word and deduplicating
        seen_words = set()
        results = []
        for w, sim in zip(keys, similarities):
            if w != word and sim > threshold:
                # Clean the similar word
                cleaned_w = self._preprocess_text(w)[0] if self._preprocess_text(w) else w
                if cleaned_w and cleaned_w not in seen_words:  # Only add if not seen before
                    seen_words.add(cleaned_w)
                    results.append((cleaned_w, float(sim)))
        
        if not results:
            logger.warning(f"No similar words found for '{word}' above threshold {threshold:.2f}")
        
        return sorted(results, key=lambda x: x[1], reverse=True)[:self.max_expansions]
    
    def expand_query(self, query: str) -> ExpansionResult:
        """
        Expand a query with similar words.
        Args:
            query: Original query
        Returns:
            ExpansionResult containing original query, expanded query, and expansion details
        """
        # Process query with spaCy
        doc = self.nlp(query.lower())
        
        # Find similar words for each significant word
        expansions = {}
        expanded_words = set()
        corrections = {}
        
        # First, try to match compound words
        compound_words = self._preprocess_text(query)
        #logger.info(f"Found compound words: {compound_words}")
        
        for word in compound_words:
            # Try to find closest match
            closest_word = self.find_closest_word(word)
            if closest_word:
                #logger.info(f"Processing compound word: {word} -> {closest_word}")
                # Find similar words
                similar_words = self.find_similar_words(closest_word)
                
                # Store expansions and corrections
                expansions[closest_word] = similar_words
                if closest_word != word:
                    corrections[word] = closest_word
                
                # Add original word and similar words
                expanded_words.add(closest_word)
                expanded_words.update(word for word, _ in similar_words)
            else:
                logger.warning(f"Compound word '{word}' not found in vocabulary and no close matches")
        
        # Then process individual tokens
        for token in doc:
            # Skip stopwords, short words, and non-content words
            if (token.is_stop or 
                len(token.text) < 3 or 
                token.pos_ not in {"NOUN", "VERB", "ADJ"}):
                continue
            
            # Skip if we already processed this word as part of a compound
            if token.text in expanded_words:
                continue
            
            # Try to find closest match
            closest_word = self.find_closest_word(token.text)
            if closest_word:
                # Find similar words
                similar_words = self.find_similar_words(closest_word)
                
                # Store expansions and corrections
                expansions[closest_word] = similar_words
                if closest_word != token.text:
                    corrections[token.text] = closest_word
                
                # Add original word and similar words
                expanded_words.add(closest_word)
                expanded_words.update(word for word, _ in similar_words)
        
        # Create expanded query
        expanded_query = " ".join(expanded_words)
        
        # Create weighted query string
        weighted_terms = []
        for word, sims in expansions.items():
            weighted_terms.append(f"{word}^1.0")  # Original word
            weighted_terms.extend(f"{w}^{s:.2f}" for w, s in sims)
        weighted_query = " ".join(weighted_terms)
        
        #logger.info(f"Expanded query: {query} -> {expanded_query}")
        #if corrections:
            #logger.info(f"Corrections: {corrections}")
        
        return ExpansionResult(
            original_query=query,
            expanded_query=expanded_query,
            expansions=expansions,
            weighted_query=weighted_query,
            corrections=corrections
        )

if __name__ == "__main__":
    # Example usage
    expander = QueryExpander(similarity_threshold=0.4)
    
    # Example corpus for vocabulary building. List of documents as strings
    corpus = [
        item["content"] for item in json.load(open("processed_docs/processed_chunks.json", "r"))
    ]

    # Build vocabulary
    expander.build_vocabulary(corpus)
    
    # Test query expansion
    query = "queue_free()"
    result = expander.expand_query(query)
    print(f"Original: {result.original_query}")
    print(f"Expanded: {result.expanded_query}")
    print(f"Weighted: {result.weighted_query}")
    print("\nExpansions:")
    for word, expansions in result.expansions.items():
        print(f"{word}: {expansions}")
    
    examples = [
        "MyClass",
        "my_class",
        "CharacterBody3D",
        "move_and_slide",
        "ALLCAPSWord",
        "set_process_input",
        "queue_free()",
        "get_node().position",
        "Vector2(100, 200)",
        "print('hello')",
        "process(delta: float)",
        "PhysicsBody2D",
        # Add path test cases
        "movement/run",
        "node/path/to/object",
        "string/with/slashes",
        "just/a/word",
        "normal word",
        "word with/slash",
        # Add version number test cases
        "Godot 4.x",
        "Godot 3.x",
        "version 4.x is great",
        "upgrading from 3.x to 4.x",
        "Godot 4.0",
        "Godot 3.5",
        "version 4.0 is great",
        "upgrading from 3.5 to 4.0",
        "mixed versions 3.55 and 4.x",
        # Add more complex version number test cases
        "Godot 4.0.1",
        "Godot 3.5.2",
        "version 4.0a",
        "version 3.5b",
        "version 4.0rc1",
        "version 4.0-stable",
        "version 3.5-beta",
        "version 4.0_1",
        "version 3.5_2",
        "mixed versions 4.0.1-stable and 3.5.2-beta",
    ]

    print("\nPreprocessing examples:")
    for ex in examples:
        print(f"{ex} -> {expander._preprocess_text(ex)}")
