# Graph-RAG Hotel Recommendation & QA System

An AI-powered Retrieval-Augmented Generation (RAG) system that combines
Knowledge Graphs, vector embeddings, and Large Language Models (LLMs)
to deliver grounded, semantic hotel recommendations, comparisons,
and question answering.

## Overview

This project implements a hybrid Graph-RAG architecture where user queries
are represented as vector embeddings for semantic understanding and
combined with Cypher-based Knowledge Graph retrieval. The LLM is strictly
constrained to retrieved graph context, minimizing hallucinations and
ensuring transparency.

## Architecture

User Query  
→ Embedding Generation (Vector Representation)  
→ Semantic Filtering / Ranking  
→ Cypher-Based Knowledge Graph Retrieval (Neo4j)  
→ Context Assembly  
→ LLM (Context-Restricted Generation)  
→ Final Answer

## Key Features

- Hybrid Graph-RAG architecture (Knowledge Graph + Vector Embeddings)
- Semantic query understanding using dense vector representations
- Cypher-driven Knowledge Graph retrieval
- Entity comparison across multiple KG-retrieved result sets
- Strict LLM grounding to retrieved context only
- Transparent UI exposing both KG context and final LLM response
- Streamlit-based interactive interface

## Technologies

- Python
- Neo4j (Knowledge Graph)
- Cypher Query Language
- Vector Embeddings
- Semantic Similarity Search
- Large Language Models (LLMs)
- Streamlit
- Graph-RAG Architecture

## Evaluation

The system was evaluated on:

- Answer correctness
- Context grounding accuracy
- Comparison consistency across queries

Results demonstrated reliable, non-hallucinatory responses grounded
entirely in KG-retrieved data.
