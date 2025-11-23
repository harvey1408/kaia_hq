"""
Mention monitoring for Kaia Carter (@Kaia_HQ)

Fetches tweets that mention Kaia using virtuals_tweepy built-in methods.
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


def fetch_mentions(twitter_client, user_id: int, max_results: int = 10) -> List[Dict]:
    """
    Fetch tweets that mention Kaia using get_users_mentions() with FULL content.

    This ensures we get complete tweet text, even for long-form tweets (up to 25K chars).

    Args:
        twitter_client: Virtuals_tweepy Client instance
        user_id: Kaia's Twitter user ID
        max_results: Maximum number of mentions to fetch (max 100)

    Returns:
        List of mention tweet dictionaries with full content
    """
    try:
        logger.info(f"Fetching mentions for user {user_id}...")

        # Fetch with explicit tweet fields to ensure full content
        mentions = twitter_client.get_users_mentions(
            id=user_id,
            max_results=min(max_results, 100),
            tweet_fields=["text", "created_at", "conversation_id", "public_metrics", "author_id", "note_tweet"],
            expansions=["referenced_tweets.id", "author_id"]
        )

        if not mentions or not mentions.data:
            logger.info("No mentions found")
            return []

        mention_list = []
        for mention in mentions.data:
            # Get full text - check for note_tweet (long-form) first
            full_text = mention.text
            if hasattr(mention, 'note_tweet') and mention.note_tweet:
                # Long-form tweet (Twitter Premium/Blue allows up to 25K chars)
                full_text = mention.note_tweet.get('text', mention.text)

            # Log if we got a long mention
            if len(full_text) > 280:
                logger.info(f"📄 Long-form mention detected: {len(full_text)} characters")

            mention_list.append({
                "id": mention.id,
                "text": full_text,  # Full content, not truncated
                "author_id": getattr(mention, 'author_id', None),
                "conversation_id": getattr(mention, 'conversation_id', None),
                "created_at": getattr(mention, 'created_at', None),
                "public_metrics": getattr(mention, 'public_metrics', None),
                "type": "mention"
            })

        logger.info(f"✓ Fetched {len(mention_list)} mentions (full content)")
        return mention_list

    except Exception as e:
        logger.error(f"✗ Error fetching mentions: {e}")
        logger.info("Continuing without mention monitoring...")
        return []


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("Mention monitoring module")
    print("\nUsage:")
    print("  mentions = fetch_mentions(twitter_client, user_id, max_results=10)")
    print("\nBased on Twitter API v2 get_users_mentions() method")
