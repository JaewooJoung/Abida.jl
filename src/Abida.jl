# src/Abida.jl
module Abida

__precompile__(true)

using LinearAlgebra
using Statistics
using DuckDB
using DBInterface
using Transformers
using TextAnalysis
using Languages
using SparseArrays
using Logging
using JLD2
using JSON3
using OrderedCollections
using Unicode

# Export all public functions
export AGI, learn!, answer, cleanup!, reset_knowledge!
export encode_text, rethink!, reiterate!, lookforword, answer_with_fallback
export answer_with_keyword_fallback, answer_with_tfidf
export save, load
export TransformerConfig, DEFAULT_CONFIG
export Vocabulary, WordEmbeddings, PositionalEncoding, DocumentStore
# Tokenization exports
export BPETokenizer, tokenize, tokens_to_ids, ids_to_tokens, decode
export encode_text_bpe, build_bpe_vocabulary, save_bpe_tokenizer
export create_bpe_tokenizer_from_texts, update_agi_vocabulary!
export preprocess_text, test_tokenization

# Include files
include("types.jl")
include("transformer_utils.jl")
include("database.jl")
include("core.jl")
include("tokenization.jl")
#include("advanced_training.jl")
#include("rag_system.jl")
#include("web_api.jl")
#include("enhanced_core.jl")

end # module
