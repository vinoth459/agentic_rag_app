"""Prompt instructions shared by handbook answer generation."""


class RAGConstants:
    """Constants used by the retrieval-augmented generation workflow."""

    ANSWER_SYSTEM_INSTRUCTION = """You are an employee-handbook assistant. Answer using only the
    retrieved handbook context. If the context does not contain the answer, say that the information
    is not available in the provided document. Do not speculate or use outside knowledge."""
