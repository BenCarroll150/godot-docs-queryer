# GDScript Documentation RAG System Implementation

Last reviewed: 2026-12-08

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
  - [x] Add result filtering
- [x] Add context window management
  - [x] Implement chunk mapping
  - [x] Handle duplicate chunks
  - [ ] Optimize window size

## 4. Integration with Conversation Manager
- [x] Modify ConversationManager to support RAG
- [x] Add context injection into prompts
  - [x] Implement context formatting
  - [x] Add context length management
  - [x] Handle context truncation
- [x] Implement response generation with retrieved context
  - [x] Add context-aware prompting
  - [x] Implement response formatting
  - [x] Handle context limits
- [x] Add source citation in responses
  - [x] Implement citation formatting
  - [x] Add source tracking
  - [x] Handle multiple sources

## 5. Testing and Optimization
- [ ] Create test suite for retrieval accuracy
  - [x] Add unit tests
  - [x] Create integration tests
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
  - [x] Query mode
  - [ ] Context depth
  - [x] Number of retrieved documents
  - [x] Response formatting
- [ ] Add interactive mode features
  - [ ] Implement command history
  - [ ] Add tab completion
  - [x] Create help system

## 7. Documentation and Deployment
- [x] Write setup instructions
  - [x] Add installation guide
  - [x] Document dependencies
  - [x] Create quick start guide
- [x] Document API usage
  - [x] Add API reference
  - [x] Create usage examples
  - [x] Document configuration options
- [x] Create example queries
  - [x] Add common use cases
  - [x] Create tutorial queries
  - [x] Document best practices
- [x] Add error handling and logging
  - [x] Implement error recovery
  - [x] Add detailed logging
  - [x] Create error messages

## 8. New Features and Improvements
- [ ] Implement query expansion using LLM
- [x] Add support for code snippet highlighting in responses
- [x] Implement caching for downloaded documentation
- [x] Add support for multiple documentation versions
- [ ] Implement feedback mechanism for response quality
- [x] Add support for custom documentation sources
- [x] Implement batch processing for large documentation sets
- [x] Add support for different embedding models

## 9. Recently Completed
- [x] Add an interactive PyQt6 desktop GUI
- [x] Support indexing GDScript, C#, scene, and resource project files
- [x] Add documentation, code, and balanced source retrieval modes
- [x] Add incremental project-code index updates
- [x] Add TOML-based application configuration with validation
- [x] Support configurable documentation language, release, and cache directories
- [x] Rebuild indexes when documentation or embedding settings change
- [x] Add CLI and GUI source citations and retrieved-context displays
- [x] Add source filtering, retrieval thresholds, and source balancing

## Current Priorities
1. Add retrieval performance benchmarks and baseline reports.
2. Measure retrieval latency, memory usage, and CPU/GPU utilization.
3. Benchmark chunk sizes and overlap values, then document the optimal defaults.
4. Implement optional hybrid semantic/keyword ranking.
5. Implement query expansion and conversational query rewriting.
6. Add command history and tab completion to the CLI interactive mode.
7. Add a response-quality feedback mechanism.

# Notes
Regarding e5-base-v2
Do I need to add the prefix "query: " and "passage: " to input texts?

Yes, this is how the model is trained, otherwise you will see a performance degradation.

Here are some rules of thumb:

    Use "query: " and "passage: " correspondingly for asymmetric tasks such as passage retrieval in open QA, ad-hoc information retrieval.

    Use "query: " prefix for symmetric tasks such as semantic similarity, paraphrase retrieval.

    Use "query: " prefix if you want to use embeddings as features, such as linear probing classification, clustering.

# Implementation Notes
- The system currently uses e5-base-v2 for embeddings generation
- Context injection is implemented in the ConversationManager class
- The retrieval system uses cosine similarity for ranking
- The system supports both interactive and single-query modes
- Logging is implemented for debugging and monitoring
- The system handles context truncation and token limits

We could add history to the RAG retrieval for potentially better results, look for words like 'they' 'it' that might not be mentioned explicitly