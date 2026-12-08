import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import re
from app_config import load_app_settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
APP_SETTINGS = load_app_settings()

class EmbeddingsGenerator:
    def __init__(self, 
                 model_name: str = APP_SETTINGS.embeddings.model,
                 chunks_file: str = str(APP_SETTINGS.paths.processed_docs / "processed_chunks.json"),
                 output_dir: str = str(APP_SETTINGS.paths.processed_docs),
                 max_chunk_length: int = APP_SETTINGS.embeddings.max_chunk_length,
                 overlap_tokens: int = APP_SETTINGS.embeddings.overlap_tokens):
        """
        Initialize the embeddings generator.
        Args:
            model_name: Name of the model to use
            chunks_file: Path to the processed chunks JSON file
            output_dir: Directory to save the embeddings
            max_chunk_length: Maximum number of tokens per chunk
            overlap_tokens: Number of tokens to overlap between chunks
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        self.chunks_file = Path(chunks_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_file = self.output_dir / "chunk_embeddings"
        self.metadata_file = self.output_dir / "chunk_metadata.json"
        self.max_chunk_length = max_chunk_length
        self.overlap_tokens = overlap_tokens
        self.target_chunk_length = max_chunk_length - 2  # Leave room for special tokens
    
    
    def load_chunks(self) -> List[Dict]:
        """Load the processed chunks from the JSON file."""
        with open(self.chunks_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def tokenize_length_for_e5(self, text: str, prefix: bool = True) -> int:
        encoding = self.tokenizer(
            f"passage: {text}" if prefix else text,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoding["input_ids"])

    def prepare_text_for_embedding(self, chunk: Dict) -> List[str]:
        """
        Prepare the chunk text for embedding by combining heading and content.
        Args:
            chunk: Dictionary containing the chunk data
        Returns:
            List of text chunks ready for embedding
        """
        heading = chunk.get('heading', '')
        content = chunk.get('content', '')
        base_text = f"{heading}\n\n{content}" if heading else content
        # Right, I'm doing this myself. 

        if self.tokenize_length_for_e5(base_text) < self.target_chunk_length:
            return [f"passage: {base_text}"]

        tokens_per_word = 1.5
        target_words = max(1, int(self.target_chunk_length / tokens_per_word))
        configured_overlap_words = int(self.overlap_tokens / tokens_per_word)
        
        # Split the base text into ~500 token chunks
        split_text: List[str] = []
        words = base_text.split()
        # Get target_words chunks from i to i + target_words
        i = 0
        trial_text = ""
        while i < len(words):
            overlap_words = min(configured_overlap_words, target_words - 1)

            # Check if we're at the end of the text
            if i + target_words + overlap_words > len(words):
                trial_text = ' '.join(words[i:])
                if self.tokenize_length_for_e5(trial_text) > self.target_chunk_length:
                    if target_words == 1:
                        raise ValueError(
                            "Unable to fit a documentation word within the configured "
                            f"{self.target_chunk_length}-token chunk limit."
                        )
                    target_words = max(1, target_words - 10)
                    continue
                split_text.append(trial_text)
                break
            # Check if our estimated word count is too long
            trial_text = ' '.join(words[i:i + target_words])
            if self.tokenize_length_for_e5(trial_text) > self.target_chunk_length:
                if target_words == 1:
                    raise ValueError(
                        "Unable to fit a documentation word within the configured "
                        f"{self.target_chunk_length}-token chunk limit."
                    )
                target_words = max(1, target_words - 10)
                continue
            # If the current chunk is not too long, we can add it to the split_text
            split_text.append(trial_text)
            i += target_words - overlap_words
        
        to_remove = []
        for text in split_text:
            if self.tokenize_length_for_e5(text) > self.target_chunk_length:
                logger.warning(f"Chunk exceeds max length: {self.tokenize_length_for_e5(text)} tokens, and will be removed.")
                logger.warning(text)
                to_remove.append(text)
        
        for text in to_remove:
            split_text.remove(text)
        
        return [f"passage: {text}" for text in split_text]

    
    def generate_embeddings(self) -> None:
        """
        Generate embeddings for all chunks and save them to a file.
        """
        chunks = self.load_chunks()
        if not chunks:
            logger.warning("No chunks found to process.")
            return

        all_texts = []
        chunk_mapping = []  # Maps each text chunk to its original chunk index
        embedded_chunks = []  # Store the actual text chunks that were embedded
        
        # Process chunks and prepare texts
        for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
            text_chunks = self.prepare_text_for_embedding(chunk)
            
            if not text_chunks:
                logger.warning(f"Chunk {i} is empty")
                continue
                
            for text_chunk in text_chunks:
                if self.tokenize_length_for_e5(text_chunk, prefix=False) > self.target_chunk_length:
                    logger.warning(f"Chunk exceeds max length: {self.tokenize_length_for_e5(text_chunk, prefix=False)} tokens.")
                    logger.warning(text_chunk)
                    continue
            all_texts.extend(text_chunks)
            chunk_mapping.extend([i] * len(text_chunks))
            
            # Store the embedded chunks with their metadata
            for text_chunk in text_chunks:
                # Remove the "passage: " prefix for storage
                clean_text = text_chunk.replace("passage: ", "", 1) if text_chunk.startswith("passage: ") else text_chunk
                embedded_chunks.append({
                    'heading': chunk.get('heading', ''),
                    'content': clean_text,
                    'source': chunk.get('source', ''),
                    'type': chunk.get('type', ''),
                    'original_chunk_index': i
                })
        
        # Generate embeddings
        embeddings = []
        batch_size = 32  # Adjust based on your available memory
        
        with torch.no_grad():  # Disable gradient calculation
            for i in tqdm(range(0, len(all_texts), batch_size), desc="Generating embeddings"):
                batch_texts = all_texts[i:i + batch_size]
                
                # Tokenize and prepare batch
                batch_dict = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_chunk_length,
                    return_tensors="pt"
                )
                
                # Move to GPU if available
                if torch.cuda.is_available():
                    batch_dict = {k: v.to('cuda') for k, v in batch_dict.items()}
                
                # Check for truncation
                for j, input_ids in enumerate(batch_dict['input_ids']):
                    if len(input_ids) == self.max_chunk_length and input_ids[-1] != self.tokenizer.pad_token_id:
                        logger.warning(f"Batch {i//batch_size + 1}, item {j}: Sequence was truncated from {len(input_ids)} to {self.max_chunk_length} tokens")
                
                # Generate embeddings
                outputs = self.model(**batch_dict)
                # Use mean pooling
                attention_mask = batch_dict['attention_mask']
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                batch_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                
                # Move back to CPU and convert to numpy
                batch_embeddings = batch_embeddings.cpu().numpy()
                embeddings.extend(batch_embeddings)
        
        # Convert to numpy array - ensure all embeddings have the same shape
        if not embeddings:
            logger.warning("No embeddable text chunks found.")
            return
        embeddings_array = np.vstack(embeddings)
        
        # Save embeddings with metadata
        np.savez(
            self.embeddings_file,
            embeddings=embeddings_array,
            metadata=np.array({
                'embedding_dim': embeddings_array.shape[1],
                'num_embeddings': len(embeddings_array),
                'model_name': self.model_name,
                'max_chunk_length': self.max_chunk_length,
                'target_chunk_length': self.target_chunk_length,
                'overlap_tokens': self.overlap_tokens,
                'chunk_mapping': chunk_mapping  # Add the mapping between embeddings and original chunks
            }, dtype=object)
        )
        logger.info(f"Saved embeddings to {self.embeddings_file}")
        
        # Save the actual embedded chunks as metadata (not the original large chunks)
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(embedded_chunks, f, indent=2)
        logger.info(f"Saved metadata to {self.metadata_file}")
        
        # Log some statistics
        logger.info(f"Embedding dimension: {embeddings_array.shape[1]}")
        logger.info(f"Total embeddings generated: {len(embeddings_array)}")
        logger.info(f"Original chunks: {len(chunks)}")
        logger.info(f"Average chunks per original chunk: {len(embeddings_array) / len(chunks):.2f}")
        
        # Log chunk size statistics
        chunk_sizes = [self.tokenize_length_for_e5(chunk['content'], prefix=False) for chunk in embedded_chunks]
        logger.info(f"Embedded chunk sizes - Min: {min(chunk_sizes)}, Max: {max(chunk_sizes)}, Avg: {sum(chunk_sizes)/len(chunk_sizes):.1f}")

if __name__ == "__main__":
    generator = EmbeddingsGenerator()
    generator.generate_embeddings() 
