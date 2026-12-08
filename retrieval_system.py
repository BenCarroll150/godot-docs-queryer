import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import logging
import torch
from transformers import AutoTokenizer, AutoModel
from app_config import load_app_settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
APP_SETTINGS = load_app_settings()

class RetrievalSystem:
    def __init__(self, 
                 model_name: str = APP_SETTINGS.embeddings.model,
                 embeddings_file: str = str(APP_SETTINGS.paths.processed_docs / "chunk_embeddings.npz"),
                 metadata_file: str = str(APP_SETTINGS.paths.processed_docs / "chunk_metadata.json"),
                 max_results: int = APP_SETTINGS.retrieval.max_results,
                 similarity_threshold: float = APP_SETTINGS.retrieval.similarity_threshold):
        """
        Initialize the retrieval system.
        Args:
            model_name: Name of the model to use
            embeddings_file: Path to the embeddings file
            metadata_file: Path to the metadata file
            max_results: Maximum number of results to return
            similarity_threshold: Minimum similarity score for results
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        self.embeddings_file = Path(embeddings_file)
        self.metadata_file = Path(metadata_file)
        self.max_results = max_results
        self.similarity_threshold = similarity_threshold
        
        # Load embeddings and metadata
        self.load_data()
    
    def load_data(self) -> None:
        """Load the embeddings and metadata."""
        # Load embeddings
        embeddings_data = np.load(self.embeddings_file, allow_pickle=True)
        self.embeddings = embeddings_data['embeddings']

        if "metadata" not in embeddings_data.files:
            raise ValueError(
                "The embedding index has no configuration metadata. "
                "Rebuild it with `python setup_code_rag.py --force`."
            )
        index_config = embeddings_data["metadata"]
        if isinstance(index_config, np.ndarray) and index_config.shape == ():
            index_config = index_config.item()
        if not isinstance(index_config, dict):
            raise ValueError(
                "The embedding index configuration metadata is invalid. "
                "Rebuild it with `python setup_code_rag.py --force`."
            )

        expected_config = {
            "model_name": self.model_name,
            "max_chunk_length": APP_SETTINGS.embeddings.max_chunk_length,
            "overlap_tokens": APP_SETTINGS.embeddings.overlap_tokens,
        }
        mismatches = {
            key: (index_config.get(key), expected)
            for key, expected in expected_config.items()
            if index_config.get(key) != expected
        }
        if mismatches:
            mismatch_details = ", ".join(
                f"{key}: index={actual!r}, config={expected!r}"
                for key, (actual, expected) in mismatches.items()
            )
            raise ValueError(
                f"The embedding index does not match the current configuration "
                f"({mismatch_details}). Rebuild it with "
                "`python setup_code_rag.py --force`."
            )

        logger.info(f"Loaded {len(self.embeddings)} embeddings")
        logger.info(f"Embedding dimension: {self.embeddings.shape[1]}")
        
        # Load metadata
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            self.chunk_metadata = json.load(f)
        logger.info(f"Number of chunk metadata entries: {len(self.chunk_metadata)}")
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """
        Generate an embedding for a query.
        Args:
            query: The query string
        Returns:
            The query embedding
        """
        # Format query for E5 model
        formatted_query = f"query: {query}"
        
        # Tokenize and prepare input
        inputs = self.tokenizer(
            formatted_query,
            padding=True,
            truncation=True,
            max_length=APP_SETTINGS.embeddings.max_chunk_length,
            return_tensors="pt"
        )
        
        # Move to GPU if available
        if torch.cuda.is_available():
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
        
        # Generate embedding
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use mean pooling
            attention_mask = inputs['attention_mask']
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            query_embedding = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        return query_embedding.cpu().numpy()
    
    def compute_similarity(self, query_embedding: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and document embeddings.
        Args:
            query_embedding: The query embedding
        Returns:
            Array of similarity scores
        """
        # Normalize embeddings
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = np.linalg.norm(self.embeddings, axis=1)
        doc_norms[doc_norms == 0] = 1  # Avoid division by zero
        doc_norm = self.embeddings / doc_norms[:, np.newaxis]
        
        # Compute cosine similarity
        similarities = np.dot(doc_norm, query_norm.T).flatten()
        return similarities
    
    def retrieve(
        self,
        query: str,
        max_results: int = APP_SETTINGS.retrieval.max_results,
        similarity_threshold: float = APP_SETTINGS.retrieval.similarity_threshold,
        balance_sources: bool = APP_SETTINGS.retrieval.balance_sources,
        source_filter: str = "all",
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        Args:
            query: The query string
            max_results: Maximum number of results to return
            similarity_threshold: Minimum similarity score for results
            balance_sources: If True, try to get a mix of code and documentation results
            source_filter: Filter by source type ("all", "docs", "code")
        Returns:
            List of dictionaries containing the retrieved documents
        """
        # Get query embedding
        query_embedding = self.generate_query_embedding(query)
        
        # Compute similarities
        similarities = self.compute_similarity(query_embedding)
        
        # Get indices of top results
        top_indices = np.argsort(similarities)[::-1]
        
        # Separate results by source type if balancing is enabled
        if balance_sources and source_filter == "all":
            doc_results = []
            code_results = []
            
            for idx in top_indices:
                similarity = similarities[idx]
                if similarity < similarity_threshold:
                    continue
                    
                try:
                    chunk_meta = self.chunk_metadata[idx]
                    result = {
                        'heading': chunk_meta.get('heading', ''),
                        'content': chunk_meta.get('content', ''),
                        'similarity': float(similarity),
                        "source": chunk_meta.get("source", ""),
                        "type": chunk_meta.get("type", ""),
                        "original_chunk_index": chunk_meta.get("original_chunk_index", -1)
                    }
                    
                    # Classify as code or documentation
                    source = chunk_meta.get("source", "")
                    is_code = any(source.endswith(ext) for ext in ['.gd', '.cs', '.tscn']) or chunk_meta.get("type", "").startswith("code_")
                    
                    if is_code:
                        code_results.append(result)
                    else:
                        doc_results.append(result)
                        
                except (IndexError, KeyError) as e:
                    logger.warning(f"Error accessing chunk data for index {idx}: {str(e)}")
                    continue
            
            # Balance the results - aim for roughly 60% docs, 40% code
            target_docs = max(1, int(max_results * 0.6))
            target_code = max_results - target_docs
            
            # Take the best from each category
            balanced_results = []
            balanced_results.extend(doc_results[:target_docs])
            balanced_results.extend(code_results[:target_code])
            
            # If we don't have enough of one type, fill with the other
            if len(balanced_results) < max_results:
                remaining = max_results - len(balanced_results)
                if len(doc_results) > target_docs:
                    balanced_results.extend(doc_results[target_docs:target_docs + remaining])
                elif len(code_results) > target_code:
                    balanced_results.extend(code_results[target_code:target_code + remaining])
            
            # Sort by similarity score
            balanced_results.sort(key=lambda x: x['similarity'], reverse=True)
            return balanced_results[:max_results]
        
        else:
            # Original logic for non-balanced or filtered results
            results = []
            
            for idx in top_indices:
                similarity = similarities[idx]
                if similarity < similarity_threshold:
                    continue
                    
                try:
                    chunk_meta = self.chunk_metadata[idx]
                    source = chunk_meta.get("source", "")
                    chunk_type = chunk_meta.get("type", "")
                    
                    # Apply source filter
                    if source_filter == "docs" and (any(source.endswith(ext) for ext in ['.gd', '.cs', '.tscn']) or chunk_type.startswith("code_")):
                        continue
                    elif source_filter == "code" and not (any(source.endswith(ext) for ext in ['.gd', '.cs', '.tscn']) or chunk_type.startswith("code_")):
                        continue
                    
                    results.append({
                        'heading': chunk_meta.get('heading', ''),
                        'content': chunk_meta.get('content', ''),
                        'similarity': float(similarity),
                        "source": chunk_meta.get("source", ""),
                        "type": chunk_meta.get("type", ""),
                        "original_chunk_index": chunk_meta.get("original_chunk_index", -1)
                    })
                    
                    if len(results) >= max_results:
                        break
                        
                except (IndexError, KeyError) as e:
                    logger.warning(f"Error accessing chunk data for index {idx}: {str(e)}")
                    continue
            
            return results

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
    # Initialize retrieval system
    logger.info("Initializing retrieval system...")
    retrieval_system = RetrievalSystem()
    
    # Test query
    query = "what is the meaning of queue free?"
    logger.info(f"Processing query: {query}")
    
    # Get results
    results = retrieval_system.retrieve(query)
    
    # Print results
    print("\nRetrieval Results:")
    for i, result in enumerate(results, 1):
        print(f"\nResult {i} (Similarity: {result['similarity']:.3f}):")
        if result['heading']:
            print(f"Heading: {result['heading']}")
        print(f"Content: {result['content']}")
    
    # Print total word count
    total_words = sum(len(result['content'].split()) for result in results)
    print(f"\nTotal words in results: {total_words}")