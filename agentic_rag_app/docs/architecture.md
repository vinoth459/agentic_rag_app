# Architecture

```text
PDF in datasets/raw -> PyPDF extraction -> overlapping page chunks -> OpenAI or Gemini embeddings -> provider-specific ChromaDB collection
Question -> provider embedding -> Chroma retrieval -> context -> OpenAI Responses API or Gemini content generation -> answer + source pages
```

ChromaDB retrieves relevant chunks; it does not generate the answer. The generation model is instructed to use only retrieved context.
Choose the active provider with `RAG_PROVIDER`. OpenAI and Gemini use separate collections so
indexes remain compatible with their respective embedding dimensions.
