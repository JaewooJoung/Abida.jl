using Test
using Abida

@testset "Abida.jl Tests" begin
    @testset "Core Initialization" begin
        # Test AGI creation with in-memory database
        ai = AGI(":memory:")
        @test ai !== nothing
        @test ai.config.d_model == 128
        @test ai.config.n_head == 4
        cleanup!(ai)
    end

    @testset "Learning and Answering" begin
        ai = AGI(":memory:")

        # Learn some facts
        learn!(ai, "Julia is a high-performance programming language.")
        learn!(ai, "Python is widely used for data science.")
        learn!(ai, "Rust is a systems programming language.")

        @test length(ai.docs.documents) == 3
        @test length(ai.docs.embeddings) == 3

        # Test answering
        response, confidence, _ = answer(ai, "What is Julia?")
        @test response !== nothing
        @test confidence >= 0.0f0

        cleanup!(ai)
    end

    @testset "Vocabulary Management" begin
        ai = AGI(":memory:")

        learn!(ai, "Hello world")
        @test haskey(ai.vocab.word_to_idx, "hello")
        @test haskey(ai.vocab.word_to_idx, "world")

        cleanup!(ai)
    end

    @testset "Save and Load" begin
        temp_db = tempname() * ".duckdb"
        temp_jld = tempname() * ".jld2"

        # Create and train AI
        ai = AGI(temp_db)
        learn!(ai, "Test data for persistence")
        save(ai, temp_jld)
        cleanup!(ai)

        # Load AI
        ai_loaded = load(temp_jld, DEFAULT_CONFIG, temp_db)
        @test length(ai_loaded.docs.documents) == 1
        @test ai_loaded.docs.documents[1] == "Test data for persistence"
        cleanup!(ai_loaded)

        # Cleanup files
        rm(temp_db, force=true)
        rm(temp_jld, force=true)
    end

    @testset "Search Functions" begin
        ai = AGI(":memory:")

        learn!(ai, "Julia is fast")
        learn!(ai, "Python is popular")
        learn!(ai, "Rust is safe")

        # Test lookforword
        results = lookforword(ai, "fast")
        @test length(results) == 1
        @test occursin("fast", results[1])

        cleanup!(ai)
    end

    @testset "Rethink and Reiterate" begin
        ai = AGI(":memory:")

        learn!(ai, "First document")
        learn!(ai, "Second document")

        # Test rethink
        rethink!(ai, "test")

        # Test reiterate
        old_embeddings = copy(ai.docs.embeddings)
        reiterate!(ai)
        @test length(ai.docs.embeddings) == length(old_embeddings)

        cleanup!(ai)
    end

    @testset "Reset Knowledge" begin
        ai = AGI(":memory:")

        learn!(ai, "Some knowledge")
        @test length(ai.docs.documents) > 0

        reset_knowledge!(ai)
        @test length(ai.docs.documents) == 0
        @test length(ai.docs.embeddings) == 0

        cleanup!(ai)
    end

    @testset "BPE Tokenization" begin
        # Test BPE tokenizer creation
        tokenizer = BPETokenizer()
        @test tokenizer !== nothing
        @test haskey(tokenizer.special_tokens, "<|unk|>")
        @test haskey(tokenizer.special_tokens, "<|pad|>")

        # Test text preprocessing
        text = "Hello,  world!"
        processed = preprocess_text(text)
        @test !occursin("  ", processed)  # No double spaces

        # Test tokenization with empty tokenizer (no merges)
        tokens = tokenize(tokenizer, "hello world")
        @test length(tokens) > 0
    end

    @testset "Answer Variants" begin
        ai = AGI(":memory:")

        learn!(ai, "Machine learning is a subset of AI")
        learn!(ai, "Deep learning uses neural networks")

        # Test answer_with_fallback
        response = answer_with_fallback(ai, "What is machine learning?", "Unknown")
        @test response !== nothing

        # Test answer_with_keyword_fallback
        response, score, _ = answer_with_keyword_fallback(ai, "What is deep learning?")
        @test response !== nothing
        @test score >= 0.0f0

        # Test answer_with_tfidf
        response, score, _ = answer_with_tfidf(ai, "Tell me about neural networks")
        @test response !== nothing

        cleanup!(ai)
    end

    @testset "Transformer Utils" begin
        config = TransformerConfig(128, 4, 512, 64)

        # Test positional encoding
        pos_enc = positional_encoding(64, 128)
        @test size(pos_enc) == (128, 64)

        # Test layer norm
        x = randn(Float32, 128, 10)
        normed = layer_norm(x)
        @test size(normed) == size(x)
    end
end
