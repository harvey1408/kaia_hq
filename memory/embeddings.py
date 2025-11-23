"""
Embedding generation using sentence-transformers

Uses all-MiniLM-L6-v2 for cost-effective local embeddings (384 dimensions).
"""

import os
from typing import List, Union
from functools import lru_cache
import logging
import numpy as np

logger = logging.getLogger(__name__)

# Global model instance (loaded once)
_model = None


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load and cache the sentence-transformers model.

    The model is downloaded once to ~/.cache/torch/sentence_transformers/
    and loaded into memory. Subsequent calls return the cached model.

    Returns:
        SentenceTransformer: Loaded model instance

    Raises:
        ImportError: If sentence-transformers is not installed
        Exception: If model fails to load
    """
    global _model

    if _model is not None:
        return _model

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
        raise

    try:
        model_name = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        logger.info(f"Loading embedding model: {model_name}...")

        _model = SentenceTransformer(model_name)

        logger.info(f"✓ Model loaded successfully")
        logger.info(f"  - Dimensions: {_model.get_sentence_embedding_dimension()}")
        logger.info(f"  - Max sequence length: {_model.max_seq_length}")

        return _model

    except Exception as e:
        logger.error(f"✗ Failed to load embedding model: {e}")
        raise


def generate_embedding(text: str, normalize: bool = True) -> List[float]:
    """
    Generate embedding vector for a single text.

    Args:
        text: Input text to embed
        normalize: If True, normalize the embedding to unit length (default: True)

    Returns:
        List of 384 floats representing the text embedding

    Example:
        >>> embedding = generate_embedding("This is a tweet about AI")
        >>> len(embedding)
        384
    """
    if not text or not text.strip():
        logger.warning("Empty text provided for embedding")
        return [0.0] * 384  # Return zero vector

    try:
        model = get_embedding_model()

        # Generate embedding
        embedding = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )

        # Convert to list
        return embedding.tolist()

    except Exception as e:
        logger.error(f"✗ Failed to generate embedding: {e}")
        raise


def generate_embeddings_batch(
    texts: List[str],
    normalize: bool = True,
    show_progress: bool = False,
    batch_size: int = 32
) -> List[List[float]]:
    """
    Generate embeddings for multiple texts (more efficient than one-by-one).

    Args:
        texts: List of texts to embed
        normalize: If True, normalize embeddings to unit length
        show_progress: Show progress bar during encoding
        batch_size: Number of texts to process at once

    Returns:
        List of embeddings (each embedding is a list of 384 floats)

    Example:
        >>> texts = ["Tweet 1", "Tweet 2", "Tweet 3"]
        >>> embeddings = generate_embeddings_batch(texts)
        >>> len(embeddings)
        3
        >>> len(embeddings[0])
        384
    """
    if not texts:
        logger.warning("Empty text list provided for batch embedding")
        return []

    # Filter out empty strings
    valid_texts = [t if t and t.strip() else " " for t in texts]

    try:
        model = get_embedding_model()

        logger.info(f"Generating embeddings for {len(texts)} texts...")

        # Generate embeddings in batch
        embeddings = model.encode(
            valid_texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            batch_size=batch_size
        )

        logger.info(f"✓ Generated {len(embeddings)} embeddings")

        # Convert to list of lists
        return embeddings.tolist()

    except Exception as e:
        logger.error(f"✗ Failed to generate batch embeddings: {e}")
        raise


def cosine_similarity(embedding1: List[float], embedding2: List[float]) -> float:
    """
    Calculate cosine similarity between two embeddings.

    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector

    Returns:
        float: Cosine similarity score between -1 and 1
              (1 = identical, 0 = orthogonal, -1 = opposite)

    Example:
        >>> emb1 = generate_embedding("I love AI")
        >>> emb2 = generate_embedding("AI is amazing")
        >>> similarity = cosine_similarity(emb1, emb2)
        >>> similarity > 0.7  # Should be similar
        True
    """
    try:
        # Convert to numpy arrays
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        # Calculate cosine similarity
        # cos(θ) = (A · B) / (||A|| ||B||)
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = dot_product / (norm1 * norm2)

        return float(similarity)

    except Exception as e:
        logger.error(f"✗ Failed to calculate cosine similarity: {e}")
        return 0.0


def get_embedding_stats() -> dict:
    """
    Get information about the loaded embedding model.

    Returns:
        dict: Model statistics including dimensions, max length, etc.
    """
    try:
        model = get_embedding_model()

        return {
            'model_name': os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2'),
            'dimensions': model.get_sentence_embedding_dimension(),
            'max_sequence_length': model.max_seq_length,
            'pooling_mode': str(model._modules.get('1', 'unknown')),
            'device': str(model.device)
        }

    except Exception as e:
        logger.error(f"✗ Failed to get embedding stats: {e}")
        return {}


if __name__ == "__main__":
    # Test the embedding generation
    logging.basicConfig(level=logging.INFO)

    print("Testing embedding generation...\n")

    # Test single embedding
    test_text = "This is a test tweet about artificial intelligence and machine learning."
    print(f"Test text: {test_text}")

    embedding = generate_embedding(test_text)
    print(f"✓ Embedding generated: {len(embedding)} dimensions")
    print(f"  First 5 values: {embedding[:5]}")

    # Test batch embedding
    test_texts = [
        "AI is transforming the world",
        "Blockchain enables decentralization",
        "Financial markets are volatile today"
    ]

    print(f"\nGenerating batch embeddings for {len(test_texts)} texts...")
    embeddings = generate_embeddings_batch(test_texts, show_progress=True)
    print(f"✓ Batch embeddings generated: {len(embeddings)} embeddings")

    # Test similarity
    print(f"\nTesting similarity...")
    sim_1_2 = cosine_similarity(embeddings[0], embeddings[1])
    sim_1_3 = cosine_similarity(embeddings[0], embeddings[2])
    print(f"  Similarity (AI vs Blockchain): {sim_1_2:.4f}")
    print(f"  Similarity (AI vs Finance): {sim_1_3:.4f}")

    # Show model stats
    print(f"\nModel statistics:")
    stats = get_embedding_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n✓ All embedding tests passed!")
