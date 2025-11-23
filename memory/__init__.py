"""
Memory module for Kaia Carter AI Agent

Handles embeddings, deduplication, and context management.
"""

from .embeddings import generate_embedding, generate_embeddings_batch, get_embedding_model
from .deduplication import has_replied_to_tweet, store_tweet, check_tweet_exists
from .memory_manager import MemoryManager

__all__ = [
    'generate_embedding',
    'generate_embeddings_batch',
    'get_embedding_model',
    'has_replied_to_tweet',
    'store_tweet',
    'check_tweet_exists',
    'MemoryManager'
]
