"""
Download and verify the sentence-transformers embedding model

This script pre-downloads the model to avoid delays during first run.
"""

import sys
from pathlib import Path
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from memory.embeddings import get_embedding_model, generate_embedding, get_embedding_stats

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_model():
    """
    Download and cache the embedding model.
    """
    print("=" * 60)
    print("Downloading Sentence-Transformers Model")
    print("=" * 60)
    print("\nModel: all-MiniLM-L6-v2")
    print("Size: ~80 MB")
    print("Location: ~/.cache/torch/sentence_transformers/\n")

    try:
        # Load model (will download if not cached)
        logger.info("Loading model (this may take a few minutes on first run)...")
        model = get_embedding_model()

        logger.info("✓ Model loaded successfully")

        # Get model stats
        stats = get_embedding_stats()
        print("\n" + "=" * 60)
        print("Model Information")
        print("=" * 60)
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Test embedding generation
        print("\n" + "=" * 60)
        print("Testing Embedding Generation")
        print("=" * 60)

        test_text = "This is a test tweet about AI and technology."
        print(f"\nTest text: '{test_text}'")

        logger.info("Generating test embedding...")
        embedding = generate_embedding(test_text)

        print(f"✓ Embedding generated successfully")
        print(f"  Dimensions: {len(embedding)}")
        print(f"  Sample values: {embedding[:5]}")

        # Success message
        print("\n" + "=" * 60)
        print("✓ Model Download Complete!")
        print("=" * 60)
        print("\nThe model is now cached and ready to use.")
        print("You can now run: python main.py\n")

        return True

    except Exception as e:
        logger.error(f"\n✗ Failed to download model: {e}")
        print("\nPlease check:")
        print("  1. Internet connection is available")
        print("  2. sentence-transformers is installed: pip install sentence-transformers")
        print("  3. torch is installed: pip install torch")
        return False


if __name__ == "__main__":
    success = download_model()
    sys.exit(0 if success else 1)
