import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import logging
import torch
from transformers import AutoTokenizer, AutoModel

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrievalSystem:
    def __init__(self, 
                 model_name: str = "intfloat/e5-base-v2",
                 embeddings_file: str = "processed_docs/chunk_embeddings.npz",
                 metadata_file: str = "processed_docs/chunk_metadata.json",
                 max_results: int = 5,
                 similarity_threshold: float = 0.5):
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
        self.chunk_mapping = embeddings_data['metadata'].item()['chunk_mapping']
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
            max_length=512,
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
    
    def retrieve(self, query: str, max_results: int = 5, similarity_threshold: float = 0.5) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        Args:
            query: The query string
            max_results: Maximum number of results to return
            similarity_threshold: Minimum similarity score for results
        Returns:
            List of dictionaries containing the retrieved documents
        """
        # Get query embedding
        query_embedding = self.generate_query_embedding(query)
        
        # Compute similarities
        similarities = self.compute_similarity(query_embedding)
        
        # Get indices of top results
        top_indices = np.argsort(similarities)[::-1]
        
        # Prepare results
        results = []
        seen_chunks = set()  # Track which chunks we've already included
        
        for idx in top_indices:
            similarity = similarities[idx]
            if similarity < similarity_threshold:
                continue
                
            # Get the original chunk index from the mapping
            try:
                original_chunk_idx = self.chunk_mapping[idx]
                
                # Skip if we've already included this chunk
                if original_chunk_idx in seen_chunks:
                    continue
                seen_chunks.add(original_chunk_idx)
                
                # Get chunk metadata
                chunk_meta = self.chunk_metadata[original_chunk_idx]
                results.append({
                    'heading': chunk_meta.get('heading', ''),
                    'content': chunk_meta.get('content', ''),
                    'similarity': float(similarity),
                    "source": chunk_meta.get("source", ""),
                    "type": chunk_meta.get("type", ""),
                    "text_chunk_indices": chunk_meta.get("text_chunk_indices", [])
                })
                
                if len(results) >= max_results:
                    break
                    
            except (IndexError, KeyError) as e:
                logger.warning(f"Error accessing chunk data: {str(e)}")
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