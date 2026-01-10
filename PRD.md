# Abida.jl - Product Requirements Document (PRD)

## Executive Summary

**Product Name:** Abida.jl
**Version:** 0.1.0
**Date:** 2026-01-10
**Status:** Active Development

**Abida** stands for **Artificial Business Intelligence Database Applications** (Korean: "니 애비다" meaning "I am Your Father" or "앱이다" meaning "It is an App").

Abida.jl is a Julia-based AI framework that combines transformer-based language models with persistent knowledge storage using DuckDB. It provides a lightweight, embeddable AI system capable of learning from documents, answering questions, and generating text - all while maintaining a persistent knowledge base.

## Vision & Goals

### Vision Statement
To provide an accessible, efficient, and extensible AI framework in Julia that bridges the gap between traditional NLP, modern transformer architectures, and business intelligence applications.

### Primary Goals
1. **Persistent Learning**: Enable AI systems to learn and retain knowledge across sessions using efficient database storage
2. **Semantic Understanding**: Implement transformer-based embeddings for deep semantic comprehension
3. **Retrieval-Augmented Generation (RAG)**: Combine information retrieval with generation capabilities
4. **Business Intelligence**: Support document processing, Q&A systems, and knowledge management
5. **Performance**: Leverage Julia's speed for efficient training and inference
6. **Extensibility**: Provide modular architecture for easy customization and extension

## Target Users

1. **Data Scientists**: Building custom NLP and AI applications in Julia
2. **Researchers**: Experimenting with transformer architectures and RAG systems
3. **Business Analysts**: Creating knowledge bases from company documents
4. **Developers**: Integrating AI capabilities into Julia applications
5. **Students/Educators**: Learning about transformers, embeddings, and AI systems

## Core Features

### 1. Knowledge Management System

#### 1.1 Document Learning
- **Functionality**: Ingest and learn from text documents
- **Key Capabilities**:
  - Incremental learning (add knowledge without retraining from scratch)
  - Automatic vocabulary expansion
  - Document chunking and preprocessing
  - PDF text extraction support
  - Batch processing for large document sets

- **Technical Details**:
  - Tokenization and embedding generation
  - Transformer-based encoding (multi-head attention)
  - Vector storage in DuckDB with ARRAY types
  - Automatic vocabulary indexing

#### 1.2 Question Answering
- **Functionality**: Answer questions based on learned knowledge
- **Retrieval Methods**:
  1. **Semantic Search**: Embedding-based similarity matching
  2. **Keyword Matching**: Traditional keyword overlap scoring
  3. **Hybrid Search**: Combined embedding + keyword scoring
  4. **TF-IDF Search**: Term frequency-inverse document frequency

- **Response Features**:
  - Confidence scoring
  - Source document tracking
  - Fallback mechanisms for low-confidence answers
  - Interactive query loop

#### 1.3 Knowledge Operations
- **Rethink**: Compute relationships between all learned documents
- **Reiterate**: Re-encode all documents with updated embeddings
- **Search**: Find documents containing specific keywords
- **Reset**: Clear all knowledge and start fresh

### 2. Transformer Architecture

#### 2.1 Core Components
- **Word Embeddings**: Learnable vector representations (default: 128 dimensions)
- **Positional Encoding**: Sinusoidal position embeddings
- **Multi-Head Attention**: Scaled dot-product attention (default: 4 heads)
- **Feed-Forward Network**: GELU-activated dense layers (default: 512 hidden units)
- **Layer Normalization**: Stabilize training and inference

#### 2.2 Configuration
```julia
TransformerConfig(
    d_model=128,          # Model dimension
    n_head=4,             # Number of attention heads
    d_ff=512,             # Feed-forward dimension
    max_seq_length=64     # Maximum sequence length
)
```

### 3. Persistent Storage (DuckDB)

#### 3.1 Database Schema

**Documents Table**
- `id`: Primary key (auto-increment via sequence)
- `content`: Full text content

**Embeddings Table**
- `doc_id`: Foreign key to documents
- `vector`: DOUBLE[] array for embedding vectors

**Vocabulary Table**
- `word`: Unique word (primary key)
- `index`: Integer index for word

**Word Embeddings Table**
- `vocab_index`: Index in vocabulary (primary key)
- `vector`: DOUBLE[] array for word embedding

**Interactions Table**
- `id`: Primary key
- `question`: User query
- `answer`: System response
- `timestamp`: When interaction occurred

**Sentence Relationships Table**
- `sentence_id_1`: First document ID
- `sentence_id_2`: Second document ID
- `strength`: Similarity score (0-1)

**Feedback Table**
- `id`: Primary key
- `question`: Original question
- `feedback`: User feedback

**Model State Table**
- `key`: State parameter name
- `value`: DOUBLE[] array for state values

#### 3.2 Database Features
- **Transaction Support**: ACID compliance for data integrity
- **Sequence Management**: Auto-incrementing IDs with proper synchronization
- **Array Support**: Native storage of embedding vectors
- **Foreign Keys**: Referential integrity between tables
- **Batch Operations**: Efficient bulk inserts

### 4. Advanced Features (Extended Modules)

#### 4.1 Enhanced Core (`enhanced_core.jl`)
- **Text Generation**:
  - Temperature-based sampling
  - Top-k and top-p (nucleus) sampling
  - Repetition penalty
  - Token constraints and biases
- **Beam Search**: Multiple hypothesis tracking
- **Advanced Decoding**: Greedy, sampling, and constrained generation

#### 4.2 RAG System (`rag_system.jl`)
- **Vector Store**: Efficient nearest neighbor search
- **Document Chunking**:
  - Fixed-size chunking with overlap
  - Sentence-based chunking
  - Paragraph-based chunking
  - Semantic chunking
- **Metadata Indexing**: Filter documents by metadata
- **Hybrid Retrieval**: Combine dense and sparse retrieval

#### 4.3 Tokenization (`tokenization.jl`)
- **BPE (Byte-Pair Encoding)**: Subword tokenization
- **Special Tokens**: PAD, UNK, EOS, BOS tokens
- **Unicode Normalization**: Handle international text
- **Preprocessing**: Contraction expansion, whitespace normalization

#### 4.4 Advanced Training (`advanced_training.jl`)
- **AdamW Optimizer**: Weight decay decoupled from gradient
- **Learning Rate Schedulers**:
  - Cosine annealing with warmup
  - Linear warmup
  - Exponential decay
- **Mixed Precision Training**: FP16/FP32 for faster training
- **Gradient Clipping**: Prevent exploding gradients
- **Checkpointing**: Save and resume training

#### 4.5 Web API (`web_api.jl`)
- **REST API**: HTTP endpoints for AI operations
- **JSON Responses**: Structured output format
- **CORS Support**: Cross-origin requests
- **Authentication**: API key management
- **Rate Limiting**: Prevent abuse
- **Batch Processing**: Multiple queries in one request

### 5. Serialization & Persistence

#### 5.1 Save/Load System (JLD2)
- Save entire AI state to `.jld2` files
- Includes:
  - Vocabulary (word_to_idx, idx_to_word)
  - Word embeddings matrix
  - Positional encodings
  - All learned documents
  - Document embeddings

#### 5.2 Database Persistence
- All knowledge automatically persists to DuckDB
- No data loss on restart
- Incremental updates
- Transaction safety

## Technical Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                        Abida.jl                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │   Types      │  │ Transformer  │  │   Database   │    │
│  │              │  │   Utils      │  │              │    │
│  │ - AGI        │  │ - Attention  │  │ - DuckDB     │    │
│  │ - Config     │  │ - FFN        │  │ - Schema     │    │
│  │ - Vocab      │  │ - LayerNorm  │  │ - Sequences  │    │
│  │ - Embeddings │  │ - PosEnc     │  │ - Transactions│   │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
│                                                             │
│  ┌──────────────────────────────────────────────────┐     │
│  │                Core Functions                     │     │
│  │                                                   │     │
│  │  - learn!(text)      - encode_text(text)         │     │
│  │  - answer(question)  - transformer_encode(emb)   │     │
│  │  - rethink!()        - save(path)                │     │
│  │  - reiterate!()      - load(path)                │     │
│  │  - lookforword()     - cleanup!()                │     │
│  └──────────────────────────────────────────────────┘     │
│                                                             │
│  ┌─────────────────── Extended Modules ─────────────────┐ │
│  │                                                       │ │
│  │  ┌──────────┐ ┌───────────┐ ┌────────────┐         │ │
│  │  │Enhanced  │ │    RAG    │ │Tokenization│         │ │
│  │  │   Core   │ │  System   │ │            │         │ │
│  │  └──────────┘ └───────────┘ └────────────┘         │ │
│  │                                                       │ │
│  │  ┌──────────┐ ┌───────────┐                         │ │
│  │  │Advanced  │ │  Web API  │                         │ │
│  │  │ Training │ │           │                         │ │
│  │  └──────────┘ └───────────┘                         │ │
│  └───────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Data Flow

```
User Input (Text/Question)
    ↓
Tokenization & Preprocessing
    ↓
Word Embeddings Lookup
    ↓
Positional Encoding Addition
    ↓
Transformer Encoding
    ├─ Multi-Head Attention
    ├─ Layer Normalization
    ├─ Feed-Forward Network
    └─ Layer Normalization
    ↓
Document/Query Embedding (128D vector)
    ↓
Similarity Computation (dot product)
    ↓
Ranking & Retrieval
    ↓
Response Generation
    ↓
Database Logging
```

## API Reference

### Core Functions

#### `AGI(db_path, config)`
Create a new AGI instance.
- **Parameters**:
  - `db_path::String`: Path to DuckDB database (default: "Abida.duckdb")
  - `config::TransformerConfig`: Model configuration
- **Returns**: `AGI` instance
- **Example**:
  ```julia
  ai = AGI("my_knowledge.duckdb")
  ```

#### `learn!(ai, text)`
Teach the AI new information.
- **Parameters**:
  - `ai::AGI`: AGI instance
  - `text::String`: Text to learn
- **Side Effects**: Updates vocabulary, embeddings, and database
- **Example**:
  ```julia
  learn!(ai, "Julia is a high-performance programming language.")
  ```

#### `answer(ai, question)`
Get an answer to a question.
- **Parameters**:
  - `ai::AGI`: AGI instance
  - `question::String`: Question to answer
- **Returns**: `(response::String, confidence::Float32, best_doc::String)`
- **Example**:
  ```julia
  response, confidence, doc = answer(ai, "What is Julia?")
  println("Answer: $response (confidence: $confidence)")
  ```

#### `save(ai, path)`
Save AI state to file.
- **Parameters**:
  - `ai::AGI`: AGI instance
  - `path::String`: Path to save file (.jld2)
- **Example**:
  ```julia
  save(ai, "ai_state.jld2")
  ```

#### `load(path, config, db_path)`
Load AI state from file.
- **Parameters**:
  - `path::String`: Path to saved file
  - `config::TransformerConfig`: Model configuration
  - `db_path::String`: Database path
- **Returns**: `AGI` instance
- **Example**:
  ```julia
  ai = load("ai_state.jld2", DEFAULT_CONFIG, "knowledge.duckdb")
  ```

#### `rethink!(ai, prompt)`
Compute relationships between documents.
- **Parameters**:
  - `ai::AGI`: AGI instance
  - `prompt::String`: Context for rethinking
- **Side Effects**: Updates sentence_relationships table
- **Example**:
  ```julia
  rethink!(ai, "Analyzing document connections")
  ```

#### `reiterate!(ai)`
Re-encode all documents.
- **Parameters**:
  - `ai::AGI`: AGI instance
- **Side Effects**: Updates all document embeddings
- **Example**:
  ```julia
  reiterate!(ai)
  ```

#### `lookforword(ai, word)`
Find documents containing a word.
- **Parameters**:
  - `ai::AGI`: AGI instance
  - `word::String`: Word to search for
- **Returns**: `Vector{String}` of matching documents
- **Example**:
  ```julia
  docs = lookforword(ai, "programming")
  ```

#### `reset_knowledge!(ai)`
Clear all learned knowledge.
- **Parameters**:
  - `ai::AGI`: AGI instance
- **Side Effects**: Deletes all documents, embeddings, vocabulary
- **Example**:
  ```julia
  reset_knowledge!(ai)
  ```

#### `cleanup!(ai)`
Close database connection.
- **Parameters**:
  - `ai::AGI`: AGI instance
- **Example**:
  ```julia
  cleanup!(ai)
  ```

## Use Cases

### Use Case 1: Document Q&A System
**Scenario**: Build a knowledge base from company documentation and answer employee questions.

**Implementation**:
```julia
using Abida

# Initialize
ai = AGI("company_kb.duckdb")

# Learn from documents
for doc_file in readdir("docs/", ".txt")
    text = read(doc_file, String)
    learn!(ai, text)
end

# Answer questions
while true
    print("Question: ")
    question = readline()
    response, conf, _ = answer(ai, question)
    println("Answer: $response (confidence: $conf)")
end
```

### Use Case 2: Research Paper Analysis
**Scenario**: Extract knowledge from PDF research papers and find relevant information.

**Implementation**:
```julia
using Abida
using PDFIO

ai = AGI("research.duckdb")

# Extract and learn from PDFs
for pdf in glob("papers/*.pdf")
    text = extract_text(pdf)
    sentences = split_sentences(text)
    for sent in sentences
        learn!(ai, sent)
    end
end

# Compute paper relationships
rethink!(ai, "Research connections")

# Find related work
papers = lookforword(ai, "neural networks")
```

### Use Case 3: Conversational AI
**Scenario**: Create a chatbot that learns from conversations.

**Implementation**:
```julia
using Abida

ai = AGI("chatbot.duckdb")

# Learn conversation patterns
conversations = load_conversations("chat_history.json")
for conv in conversations
    for turn in conv
        learn!(ai, turn.text)
    end
end

# Interactive chat
while true
    user_input = readline()
    response, _, _ = answer(ai, user_input)
    println(response)

    # Learn from this interaction
    learn!(ai, user_input)
end
```

### Use Case 4: Semantic Search Engine
**Scenario**: Build a semantic search engine for internal documents.

**Implementation**:
```julia
using Abida

ai = AGI("search_engine.duckdb")

# Index documents
for doc in documents
    learn!(ai, doc.content)
end

# Optimize search
rethink!(ai, "Document indexing complete")

# Search with semantic understanding
function search(query, top_k=5)
    response, score, doc = answer(ai, query)
    similar_docs = lookforword(ai, query)
    return similar_docs[1:min(top_k, end)]
end
```

## Performance Considerations

### Memory Usage
- **Base Model**: ~50-100 MB (128D embeddings, 10k vocab)
- **With 10k documents**: ~500 MB - 1 GB
- **With 100k documents**: ~5-10 GB

### Speed
- **Learning**: ~100-500 documents/second (depends on document length)
- **Answering**: ~10-50 ms per query
- **Encoding**: ~5-20 ms per document
- **Database operations**: ~1-5 ms per query

### Optimization Tips
1. **Batch Learning**: Use transactions for bulk inserts
2. **Vocabulary Preloading**: Load common vocabulary upfront
3. **Caching**: Cache frequently accessed embeddings
4. **Indexing**: Use database indices for faster retrieval
5. **Chunking**: Split large documents into smaller chunks

## Deployment

### Installation

```julia
using Pkg
Pkg.add(url="https://github.com/JaewooJoung/Abida.jl")
```

Or clone and develop locally:
```bash
git clone https://github.com/JaewooJoung/Abida.jl
cd Abida.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Dependencies

**Core Dependencies**:
- Julia ≥ 1.11
- DuckDB.jl ≥ 1.3.1
- Transformers.jl ≥ 0.3
- TextAnalysis.jl ≥ 0.8.2
- JLD2.jl ≥ 0.5.15
- Languages.jl ≥ 0.4
- NNlib.jl ≥ 0.9
- DBInterface.jl ≥ 2.5

**Standard Library**:
- LinearAlgebra
- Statistics
- SparseArrays
- Logging
- Random
- Printf
- Unicode

### Configuration

Set environment variables for custom behavior:
```bash
export ABIDA_DB_PATH="/path/to/database.duckdb"
export ABIDA_LOG_LEVEL="DEBUG"
export ABIDA_CACHE_SIZE="1000"
```

## Testing

### Unit Tests
```julia
using Pkg
Pkg.test("Abida")
```

### Integration Tests
```julia
include("test/integration_tests.jl")
```

### Example Scripts
- `examples/example.jl`: Full PDF processing pipeline
- `examples/simple_test_db.jl`: Basic database operations
- `examples/test_learn.jl`: Learning functionality
- `examples/Autonomous.jl`: Autonomous learning agent

## Roadmap

### Version 0.1.x (Current)
- [x] Core transformer architecture
- [x] DuckDB persistence
- [x] Basic Q&A functionality
- [x] Document learning
- [x] Save/load state
- [ ] Complete integration of advanced modules
- [ ] Comprehensive test suite

### Version 0.2.0 (Planned)
- [ ] Full RAG system integration
- [ ] Web API deployment
- [ ] Multi-language support
- [ ] Fine-tuning capabilities
- [ ] Performance optimizations
- [ ] Distributed training

### Version 0.3.0 (Future)
- [ ] Vision-language models
- [ ] Agent capabilities
- [ ] Tool use integration
- [ ] Advanced reasoning
- [ ] Model serving infrastructure

## Contributing

### Guidelines
1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for new functionality
4. Ensure all tests pass
5. Document new features
6. Submit pull request

### Code Style
- Follow Julia style guide
- Use descriptive variable names
- Add docstrings to public functions
- Keep functions focused and small
- Use type annotations where helpful

## License

MIT License - See LICENSE file for details

## Support

- **Issues**: https://github.com/JaewooJoung/Abida.jl/issues
- **Documentation**: https://github.com/JaewooJoung/Abida.jl/wiki
- **Discussions**: https://github.com/JaewooJoung/Abida.jl/discussions

## Acknowledgments

- Transformer architecture based on "Attention Is All You Need" (Vaswani et al., 2017)
- DuckDB for efficient embedded analytics
- Julia community for excellent ecosystem
- TextAnalysis.jl contributors

## Conclusion

Abida.jl provides a powerful, flexible foundation for building AI applications in Julia. Its combination of modern transformer architectures, persistent storage, and extensible design makes it suitable for a wide range of NLP and AI tasks - from simple document Q&A to complex RAG systems and conversational AI.

The modular architecture allows users to start simple and progressively add capabilities as needed, while Julia's performance ensures efficiency at scale.

---

**Document Version**: 1.0
**Last Updated**: 2026-01-10
**Author**: Jaewoo Joung
