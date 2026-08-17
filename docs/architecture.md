# VectorFlow Architecture

## Overview

VectorFlow is a vector search and Retrieval-Augmented Generation (RAG) application that allows users to process documents, generate embeddings, perform vector similarity search, visualize vector data, and generate AI-powered responses using a local LLM.

## High-Level Architecture

User
  ↓
Frontend (HTML / CSS / JavaScript)
  ↓
Node.js Server
  ↓
Document Processing
  ↓
Embedding Generation
  ↓
Vector Search
  ├── HNSW
  ├── KD-Tree
  └── Brute Force
  ↓
Relevant Documents
  ↓
RAG Pipeline
  ↓
Ollama / Local LLM
  ↓
AI Response

## Main Components

### Frontend

The frontend provides the user interface for document management, vector search, search results, AI/RAG queries, visualization, and dashboard statistics.

### Backend

`server.js` acts as the Node.js backend and handles communication between the frontend, document processing, search, and RAG components.

### Document Processing

Documents are processed and converted into text before generating vector embeddings.

Document
  ↓
Text Processing
  ↓
Embedding Generation
  ↓
Vector Representation

### Embedding Generation

VectorFlow converts text into numerical vector embeddings using an embedding model such as `nomic-embed-text` through Ollama.

Text
  ↓
Embedding Model
  ↓
[0.12, -0.43, 0.87, ...]

## Vector Search

VectorFlow supports multiple vector search approaches.

### HNSW

HNSW (Hierarchical Navigable Small World) is an approximate nearest-neighbor search algorithm designed for fast similarity search.

### KD-Tree

KD-Tree organizes vectors into a tree structure and searches relevant regions of the vector space.

### Brute Force

Brute Force compares the query vector against every stored vector. It provides an exact baseline but becomes slower as the dataset grows.

## Similarity Search

Vector similarity can be measured using:

- Cosine Similarity
- Euclidean Distance
- Manhattan Distance

## RAG Pipeline

User Question
  ↓
Query Embedding
  ↓
Vector Search
  ↓
Retrieve Relevant Documents
  ↓
Build Context
  ↓
Send Context + Question to LLM
  ↓
Generate Response

RAG allows the LLM to use information retrieved from the project's document collection when generating an answer.

## Local LLM

VectorFlow can use Ollama to run AI models locally.

RAG Context + User Question
            ↓
      Ollama / Local LLM
            ↓
       Generated Answer

## Visualization

`visualization.js` handles visualization of vector data and search results. It can represent vectors in a lower-dimensional space and display relationships between query vectors and stored vectors.

## File Responsibilities

| File | Responsibility |
|---|---|
| `js/app.js` | Main frontend application logic |
| `js/config.js` | Application configuration |
| `js/documents.js` | Document-related operations |
| `js/embedding.js` | Embedding generation |
| `js/rag.js` | RAG pipeline |
| `js/search.js` | Vector search operations |
| `js/visualization.js` | Vector and search visualization |
| `server.js` | Node.js backend server |
| `index.html` | Main application interface |
| `style.css` | Application styling |

## End-to-End Data Flow

Document
  ↓
Document Processing
  ↓
Embedding Generation
  ↓
Vector Data
  ↓
HNSW / KD-Tree / Brute Force
  ↓
Vector Search
  ↓
Relevant Documents
  ↓
RAG
  ↓
Local LLM
  ↓
AI Response

## Design Goals

VectorFlow is designed to demonstrate:

- Vector embeddings
- Vector similarity search
- Approximate nearest-neighbor search
- HNSW indexing
- KD-Tree search
- Brute Force search
- Retrieval-Augmented Generation
- Local LLM integration
- Vector visualization

## Future Improvements

- Persistent vector storage
- Hybrid keyword and vector search
- Metadata filtering
- More embedding models
- Streaming LLM responses
- Search performance benchmarking
- Larger document collections
- Cloud deployment