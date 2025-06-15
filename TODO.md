# GDScript Documentation RAG System Implementation

## 1. Documentation Processing
- [x] Download and extract Godot documentation
- [x] Create a document processing pipeline to:
  - [x] Split documentation into chunks
  - [x] Extract relevant metadata (class names, method names, etc.)
  - [x] Create embeddings for each chunk
  - [x] Store chunks and embeddings in a vector database

## 2. Vector Database Setup
- [x] Set up a vector database (e.g., ChromaDB or FAISS)
- [x] Create schema for storing:
  - [x] Document chunks
  - [x] Embeddings
  - [x] Metadata
  - [x] Source references

## 3. Retrieval System
- [x] Implement semantic search functionality
  - [x] Create query embedding generation
  - [x] Implement similarity search
  - [x] Add result ranking
- [x] Create query preprocessing
  - [x] Add query cleaning
  - [x] Handle special characters
  - [ ] Implement query expansion
- [x] Implement relevance scoring
  - [x] Add cosine similarity scoring
  - [ ] Implement hybrid search (semantic + keyword)
  - [ ] Add result filtering
- [x] Add context window management
  - [x] Implement chunk mapping
  - [x] Handle duplicate chunks
  - [ ] Optimize window size

## 4. Integration with Conversation Manager
- [x] Modify ConversationManager to support RAG
- [ ] Add context injection into prompts
  - [ ] Implement context formatting
  - [ ] Add context length management
  - [ ] Handle context truncation
- [ ] Implement response generation with retrieved context
  - [ ] Add context-aware prompting
  - [ ] Implement response formatting
  - [ ] Handle context limits
- [ ] Add source citation in responses
  - [ ] Implement citation formatting
  - [ ] Add source tracking
  - [ ] Handle multiple sources

## 5. Testing and Optimization
- [ ] Create test suite for retrieval accuracy
  - [ ] Add unit tests
  - [ ] Create integration tests
  - [ ] Implement performance benchmarks
- [ ] Benchmark system performance
  - [ ] Measure retrieval speed
  - [ ] Test memory usage
  - [ ] Analyze CPU/GPU utilization
- [ ] Optimize chunk sizes and overlap
  - [ ] Test different chunk sizes
  - [ ] Analyze overlap impact
  - [ ] Find optimal parameters
- [ ] Fine-tune retrieval parameters
  - [ ] Optimize similarity thresholds
  - [ ] Tune context window size
  - [ ] Adjust ranking weights

## 6. User Interface
- [x] Create simple CLI interface
- [ ] Add command-line arguments for:
  - [ ] Query mode
  - [ ] Context depth
  - [ ] Number of retrieved documents
  - [ ] Response formatting
- [ ] Add interactive mode features
  - [ ] Implement command history
  - [ ] Add tab completion
  - [ ] Create help system

## 7. Documentation and Deployment
- [ ] Write setup instructions
  - [ ] Add installation guide
  - [ ] Document dependencies
  - [ ] Create quick start guide
- [ ] Document API usage
  - [ ] Add API reference
  - [ ] Create usage examples
  - [ ] Document configuration options
- [ ] Create example queries
  - [ ] Add common use cases
  - [ ] Create tutorial queries
  - [ ] Document best practices
- [ ] Add error handling and logging
  - [ ] Implement error recovery
  - [ ] Add detailed logging
  - [ ] Create error messages

# Notes
Regarding e5-base-v2
Do I need to add the prefix "query: " and "passage: " to input texts?

Yes, this is how the model is trained, otherwise you will see a performance degradation.

Here are some rules of thumb:

    Use "query: " and "passage: " correspondingly for asymmetric tasks such as passage retrieval in open QA, ad-hoc information retrieval.

    Use "query: " prefix for symmetric tasks such as semantic similarity, paraphrase retrieval.

    Use "query: " prefix if you want to use embeddings as features, such as linear probing classification, clustering.
