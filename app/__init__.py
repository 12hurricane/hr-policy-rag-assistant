"""HR Policy RAG Assistant.

Two flows share one search index (inaraX Masterclass design):
  Flow 1 - documents added / changed / withdrawn -> reindex job -> index stays current
  Flow 2 - employee question -> search index -> answer with cited sources
"""
__version__ = "1.0.0"
