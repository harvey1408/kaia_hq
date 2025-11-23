"""
Twitter engagement actions for Kaia Carter

Handles likes, reposts, quotes, and other Twitter interactions.
"""

import logging
from typing import Optional, Dict
from virtuals_tweepy import Client

logger = logging.getLogger(__name__)

# Global Twitter client (set by main.py)
_twitter_client: Optional[Client] = None


def set_twitter_client(client: Client):
    """Set the global Twitter client."""
    global _twitter_client
    _twitter_client = client


def like_tweet(tweet_id: int) -> bool:
    """
    Like a tweet.

    Args:
        tweet_id: ID of the tweet to like

    Returns:
        True if successful, False otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return False

        logger.info(f"Liking tweet {tweet_id}...")

        response = _twitter_client.like(tweet_id)

        if response:
            logger.info(f"✓ Liked tweet {tweet_id}")
            return True
        else:
            logger.warning(f"Failed to like tweet {tweet_id}")
            return False

    except Exception as e:
        logger.error(f"✗ Error liking tweet: {e}")
        return False


def unlike_tweet(tweet_id: int) -> bool:
    """
    Unlike a tweet.

    Args:
        tweet_id: ID of the tweet to unlike

    Returns:
        True if successful, False otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return False

        logger.info(f"Unliking tweet {tweet_id}...")

        response = _twitter_client.unlike(tweet_id)

        if response:
            logger.info(f"✓ Unliked tweet {tweet_id}")
            return True
        else:
            logger.warning(f"Failed to unlike tweet {tweet_id}")
            return False

    except Exception as e:
        logger.error(f"✗ Error unliking tweet: {e}")
        return False


def repost_tweet(tweet_id: int) -> bool:
    """
    Repost (retweet) a tweet.

    Args:
        tweet_id: ID of the tweet to repost

    Returns:
        True if successful, False otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return False

        logger.info(f"Reposting tweet {tweet_id}...")

        response = _twitter_client.retweet(tweet_id)

        if response:
            logger.info(f"✓ Reposted tweet {tweet_id}")
            return True
        else:
            logger.warning(f"Failed to repost tweet {tweet_id}")
            return False

    except Exception as e:
        logger.error(f"✗ Error reposting tweet: {e}")
        return False


def quote_tweet(tweet_id: int, quote_text: str) -> Optional[int]:
    """
    Quote tweet (retweet with comment).

    Args:
        tweet_id: ID of the tweet to quote
        quote_text: Text to add as quote

    Returns:
        ID of the quote tweet if successful, None otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return None

        logger.info(f"Quote tweeting {tweet_id}...")
        logger.info(f"Quote text: {quote_text[:50]}...")

        # Create a tweet that quotes the original
        response = _twitter_client.create_tweet(
            text=quote_text,
            quote_tweet_id=tweet_id
        )

        if response and response.data:
            quote_tweet_id = response.data.get('id')
            logger.info(f"✓ Quote tweet posted: {quote_tweet_id}")
            return quote_tweet_id
        else:
            logger.warning(f"Failed to post quote tweet")
            return None

    except Exception as e:
        logger.error(f"✗ Error posting quote tweet: {e}")
        return None


def reply_to_tweet(tweet_id: int, reply_text: str) -> Optional[int]:
    """
    Reply to a tweet.

    Args:
        tweet_id: ID of the tweet to reply to
        reply_text: Text of the reply

    Returns:
        ID of the reply tweet if successful, None otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return None

        logger.info(f"Replying to tweet {tweet_id}...")
        logger.info(f"Reply: {reply_text[:50]}...")

        response = _twitter_client.create_tweet(
            text=reply_text,
            in_reply_to_tweet_id=tweet_id
        )

        if response and response.data:
            reply_tweet_id = response.data.get('id')
            logger.info(f"✓ Reply posted: {reply_tweet_id}")
            return reply_tweet_id
        else:
            logger.warning(f"Failed to post reply")
            return None

    except Exception as e:
        logger.error(f"✗ Error posting reply: {e}")
        return None


def post_original_tweet(tweet_text: str, store_in_db: bool = True, topic: Optional[str] = None) -> Optional[int]:
    """
    Post an original tweet (not a reply or quote).

    Args:
        tweet_text: Text of the tweet
        store_in_db: Whether to store in database (default: True)
        topic: Optional topic/category for categorization

    Returns:
        ID of the tweet if successful, None otherwise
    """
    try:
        if _twitter_client is None:
            logger.error("Twitter client not initialized")
            return None

        logger.info(f"Posting original tweet...")
        logger.info(f"Tweet: {tweet_text[:50]}...")

        response = _twitter_client.create_tweet(text=tweet_text)

        if response and response.data:
            tweet_id = response.data.get('id')
            logger.info(f"✓ Original tweet posted: {tweet_id}")

            # Store in database if requested
            if store_in_db:
                from memory.memory_manager import MemoryManager
                # Get memory manager instance (should be passed or use global)
                # For now, we'll import and create instance
                try:
                    import config
                    memory_mgr = MemoryManager(memory_window_days=config.MEMORY_WINDOW_DAYS)
                    memory_mgr.store_original_tweet(tweet_id, tweet_text, topic)
                except Exception as db_error:
                    logger.warning(f"Failed to store tweet in DB: {db_error}")

            return tweet_id
        else:
            logger.warning(f"Failed to post original tweet")
            return None

    except Exception as e:
        logger.error(f"✗ Error posting original tweet: {e}")
        return None


def perform_engagement_action(action_type: str, tweet_id: int, text: Optional[str] = None) -> bool:
    """
    Perform an engagement action based on type.

    Args:
        action_type: Type of action (like, repost, quote, reply, original)
        tweet_id: ID of the tweet (or None for original tweets)
        text: Text for actions that require it (quote, reply, original)

    Returns:
        True if successful, False otherwise
    """
    action_map = {
        'like': lambda: like_tweet(tweet_id),
        'repost': lambda: repost_tweet(tweet_id),
        'quote': lambda: quote_tweet(tweet_id, text) is not None if text else False,
        'reply': lambda: reply_to_tweet(tweet_id, text) is not None if text else False,
        'original': lambda: post_original_tweet(text) is not None if text else False,
    }

    action_func = action_map.get(action_type)

    if action_func is None:
        logger.error(f"Unknown action type: {action_type}")
        return False

    try:
        result = action_func()
        return result if isinstance(result, bool) else result is not None
    except Exception as e:
        logger.error(f"Error performing action {action_type}: {e}")
        return False


if __name__ == "__main__":
    # Test engagement actions (requires Twitter client setup)
    logging.basicConfig(level=logging.INFO)

    print("Engagement actions module loaded.")
    print("Available actions:")
    print("  - like_tweet(tweet_id)")
    print("  - repost_tweet(tweet_id)")
    print("  - quote_tweet(tweet_id, text)")
    print("  - reply_to_tweet(tweet_id, text)")
    print("  - post_original_tweet(text)")
    print("\nUse set_twitter_client(client) before calling actions.")
