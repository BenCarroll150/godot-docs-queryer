from conversation import ConversationManager, RAGContext
from retrieval_system import RetrievalSystem
import json
from typing import List, Dict
import re

def test_context_injection():
    # Initialize conversation manager and retrieval system
    manager = ConversationManager(
        system_prompt="""You are a helpful assistant that can answer most questions about the Godot engine. Use only the context provided to answer the question.
        If you don't know the answer, or the information is not in the context, say so. You may then use your knowledge of the Godot engine to answer the question.
        If a function is mentioned and the function signature is in your context, provide the full function signature.
        Reference the source of the information in your response. List all sources you used to answer the question. Godot documentation is at https://docs.godotengine.org/en/stable/[THE PATH FROM godot-docs/ ONWARDS]
        """,
    )
    retriever = RetrievalSystem()
    
    # Test queries
    test_queries = [
        "How do I safely remove a node from the scene tree?",
        "what is the meaning of queue free?",
        "How do I add a child node?",
        "What is a CharacterBody3D node?"
    ]
    
    for query in test_queries:
        with open("test_context_injection.txt", "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}")
            f.write(f"QUERY: {query}")
            f.write(f"{'='*80}")
            
            # Retrieve relevant context
            results = retriever.retrieve(query)
            f.write(f"\nRetrieval Results:")
            f.write(f"{results[0]}")
            
            # Convert results to RAGContext objects
            contexts = [
                RAGContext(
                    content=result['content'],
                    source=f"{result['source']} - {result['heading']}" if result['heading'] else result['source'],
                    score=result['similarity']
                )
                for result in results
            ]
            
            # Inject context
            manager.inject_rag_context(contexts)
            
            # Send the query
            response = manager.chat(query)
            
            # Print the response
            f.write("\nTest Response:")
            f.write(manager.print_response(response))
            
            # Clear context for next query
            manager.clear_rag_context()

if __name__ == "__main__":
    test_context_injection() 