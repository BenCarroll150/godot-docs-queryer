import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import logging
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import re
from query_expander import QueryExpander, ExpansionResult

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrievalSystem:
    def __init__(
        self,
        model_name: str = "intfloat/e5-base-v2",
        embeddings_file: Path = Path("processed_docs", "chunk_embeddings.npz"),
        metadata_file: str = "processed_docs/chunk_metadata.json",
        max_results: int = 5,
        similarity_threshold: float = 0.5,
        use_query_expansion: bool = True
    ):
        """
        Initialize the retrieval system.
        Args:
            model_name: Name of the model to use for query embeddings
            embeddings_file: Path to the saved embeddings file
            metadata_file: Path to the metadata file
            max_results: Maximum number of results to return
            similarity_threshold: Minimum similarity score for results
            use_query_expansion: Whether to use query expansion
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Load embeddings and metadata
        self.embeddings_file = Path(embeddings_file)
        self.metadata_file = Path(metadata_file)
        self.max_results = max_results
        self.similarity_threshold = similarity_threshold
        self.use_query_expansion = use_query_expansion
        
        # Initialize query expander if needed
        self.query_expander = QueryExpander(model_name=model_name) if use_query_expansion else None
        
        # Load data
        self._load_data()
    
    def _load_data(self) -> None:
        """Load embeddings and metadata from files."""
        try:
            # Load embeddings with allow_pickle=True since we have metadata
            data = np.load(self.embeddings_file, allow_pickle=True)
            self.embeddings = data['embeddings']
            self.embedding_metadata = data['metadata'].item()
            
            # Load chunk metadata
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.chunk_metadata = json.load(f)
            
            logger.info(f"Loaded {len(self.embeddings)} embeddings")
            logger.info(f"Embedding dimension: {self.embeddings.shape[1]}")
            logger.info(f"Number of chunk metadata entries: {len(self.chunk_metadata)}")
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_query(self, query: Union[str, ExpansionResult]) -> str:
        """
        Preprocess the query for embedding.
        Args:
            query: Original query string or ExpansionResult
        Returns:
            Preprocessed query string
        """
        # If query is an ExpansionResult, use the expanded query
        if isinstance(query, ExpansionResult):
            query = query.expanded_query
        
        # Basic preprocessing
        query = query.strip()
        query = query.lower()
        
        # Remove special characters but keep underscores
        query = re.sub(r'[^\w\s_]', ' ', query)
        
        # Remove extra whitespace
        query = ' '.join(query.split())
        
        return query
    
    def get_query_embedding(self, query: str) -> np.ndarray:
        """
        Generate embedding for the query.
        Args:
            query: Preprocessed query text
        Returns:
            Query embedding as numpy array
        """
        with torch.no_grad():
            # Tokenize and prepare input
            inputs = self.tokenizer(
                query,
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
            return embedding.cpu().numpy()
    
    def compute_similarity(self, query_embedding: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and all document embeddings.
        Args:
            query_embedding: Query embedding
        Returns:
            Array of similarity scores
        """
        # Normalize embeddings
        query_norm = np.linalg.norm(query_embedding)
        doc_norms = np.linalg.norm(self.embeddings, axis=1)
        
        # Compute cosine similarity
        similarities = np.dot(self.embeddings, query_embedding.T).flatten() / (doc_norms * query_norm)
        
        return similarities
    
    def retrieve(
        self,
        query: str,
        max_results: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        use_query_expansion: Optional[bool] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        Args:
            query: Search query
            max_results: Optional override for max_results
            similarity_threshold: Optional override for similarity threshold
            use_query_expansion: Optional override for query expansion
        Returns:
            List of dictionaries containing retrieved documents and their metadata
        """
        # Use provided values or defaults
        max_results = max_results or self.max_results
        similarity_threshold = similarity_threshold or self.similarity_threshold
        use_query_expansion = use_query_expansion if use_query_expansion is not None else self.use_query_expansion
        
        # Expand query if enabled
        if use_query_expansion and self.query_expander:
            original_query = query
            query = self.query_expander.expand_query(query)
            # logger.info(f"Using expanded query: {query}")
        
        # Preprocess query
        processed_query = self.preprocess_query(query)
        
        # Get query embedding
        query_embedding = self.get_query_embedding(processed_query)
        
        # Compute similarities
        similarities = self.compute_similarity(query_embedding)
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:max_results]
        
        # Prepare results
        results = []
        seen_chunks = set()  # Track which original chunks we've already included
        
        for idx in top_indices:
            similarity = similarities[idx]
            if similarity < similarity_threshold:
                continue
            
            # Get the original chunk index from the mapping
            try:
                original_chunk_idx = self.embedding_metadata['chunk_mapping'][idx]
            except (KeyError, IndexError) as e:
                logger.warning(f"Could not find mapping for embedding index {idx}: {str(e)}")
                continue
            
            # Skip if we've already included this chunk
            if original_chunk_idx in seen_chunks:
                continue
            seen_chunks.add(original_chunk_idx)
            
            # Get chunk metadata
            try:
                chunk_meta = self.chunk_metadata[original_chunk_idx]
            except IndexError:
                logger.warning(f"Index {original_chunk_idx} out of range for chunk metadata. Skipping.")
                continue
            
            results.append({
                'content': chunk_meta.get('content', ''),
                'heading': chunk_meta.get('heading', ''),
                'source': chunk_meta.get('source', ''),
                'similarity': float(similarity),
                'type': chunk_meta.get('type', '')
            })
            
            if len(results) >= max_results:
                break
        
        return results
    
    def format_results(self, results: List[Dict]) -> str:
        """
        Format retrieval results as a string.
        Args:
            results: List of retrieved documents
        Returns:
            Formatted string with results
        """
        if not results:
            return "No relevant results found."
        
        formatted = []
        for i, result in enumerate(results, 1):
            formatted.append(f"Result {i} (Similarity: {result['similarity']:.3f}):")
            if result['heading']:
                formatted.append(f"Heading: {result['heading']}")
            formatted.append(f"Content: {result['content']}")
            formatted.append(f"Source: {result['source']}")
            formatted.append("---")
        
        return "\n".join(formatted)

def count_words(results: List[Dict]) -> int:
    """
    Count the number of words in the results.
    Args:
        results: List of retrieved documents
    Returns:
        Number of words in the results
    """
    return sum(len(result['content'].split()) for result in results)

if __name__ == "__main__":
    # Example usage
    retrieval = RetrievalSystem()
    query = "what is the meaning of characterbody 3d?"
    results = retrieval.retrieve(query)
    print(retrieval.format_results(results)) 
    print(count_words(results))