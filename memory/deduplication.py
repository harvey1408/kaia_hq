"""
Deduplication utilities for Kaia Carter AI Agent

Prevents duplicate tweet processing and replies.
"""

import logging
from typing import Optional
from datetime import datetime
from sqlalchemy import select
from database.connection import get_db_session
from database.models import Tweet, AgentReply

logger = logging.getLogger(__name__)


def check_tweet_exists(tweet_id: int) -> bool:
    """
    Check if a tweet already exists in the database.

    Args:
        tweet_id: Twitter tweet ID

    Returns:
        bool: True if tweet exists, False otherwise
    """
    try:
        session = get_db_session()

        try:
            result = session.execute(
                select(Tweet).where(Tweet.tweet_id == tweet_id)
            )
            tweet = result.scalar_one_or_none()

            return tweet is not None

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error checking if tweet exists: {e}")
        return False


def has_replied_to_tweet(tweet_id: int) -> bool:
    """
    Check if Kaia has already replied to this tweet.

    This is the primary deduplication check to prevent duplicate replies.

    Args:
        tweet_id: Twitter tweet ID

    Returns:
        bool: True if already replied, False otherwise

    Example:
        >>> if has_replied_to_tweet(1234567890):
        ...     print("Already replied to this tweet, skipping")
    """
    try:
        session = get_db_session()

        try:
            result = session.execute(
                select(AgentReply).where(AgentReply.tweet_id == tweet_id)
            )
            reply = result.scalar_one_or_none()

            if reply:
                logger.info(f"Tweet {tweet_id} already has a reply from {reply.replied_at}")
                return True

            return False

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error checking if replied to tweet: {e}")
        # Return True to be safe (skip the tweet if error)
        return True


def store_tweet(tweet_data: dict) -> Optional[Tweet]:
    """
    Store a tweet in the database.

    Args:
        tweet_data: Dictionary with tweet information
            Required keys: id, text, author, created_at
            Optional keys: author_user_id, conversation_id, public_metrics

    Returns:
        Tweet: Stored tweet object, or None if failed

    Example:
        >>> tweet_data = {
        ...     'id': 1234567890,
        ...     'text': 'This is a tweet',
        ...     'author': 'username',
        ...     'created_at': datetime.now()
        ... }
        >>> tweet = store_tweet(tweet_data)
    """
    try:
        session = get_db_session()

        try:
            # Check if tweet already exists
            existing = session.execute(
                select(Tweet).where(Tweet.tweet_id == tweet_data['id'])
            ).scalar_one_or_none()

            if existing:
                logger.debug(f"Tweet {tweet_data['id']} already exists, skipping")
                return existing

            # Create new tweet
            tweet = Tweet(
                tweet_id=tweet_data['id'],
                author_username=tweet_data['author'],
                author_user_id=tweet_data.get('author_user_id'),
                tweet_text=tweet_data['text'],
                conversation_id=tweet_data.get('conversation_id'),
                created_at=tweet_data['created_at'],
                public_metrics=tweet_data.get('public_metrics'),
                fetched_at=datetime.utcnow()
            )

            session.add(tweet)
            session.commit()

            logger.debug(f"✓ Stored tweet {tweet_data['id']} from @{tweet_data['author']}")

            return tweet

        except Exception as e:
            session.rollback()
            logger.error(f"✗ Failed to store tweet: {e}")
            return None

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error in store_tweet: {e}")
        return None


def store_reply(tweet_id: int, reply_data: dict) -> Optional[AgentReply]:
    """
    Store a reply in the database.

    Args:
        tweet_id: ID of the tweet being replied to
        reply_data: Dictionary with reply information
            Required keys: text
            Optional keys: reply_tweet_id, model_used, analysis_result

    Returns:
        AgentReply: Stored reply object, or None if failed

    Example:
        >>> reply_data = {
        ...     'text': 'Great point!',
        ...     'reply_tweet_id': 9876543210,
        ...     'model_used': 'gpt-5-mini',
        ...     'analysis_result': {'confidence': 0.9, 'topic': 'AI'}
        ... }
        >>> reply = store_reply(1234567890, reply_data)
    """
    try:
        session = get_db_session()

        try:
            # Check if already replied
            existing = session.execute(
                select(AgentReply).where(AgentReply.tweet_id == tweet_id)
            ).scalar_one_or_none()

            if existing:
                logger.warning(f"Already replied to tweet {tweet_id}, skipping")
                return existing

            # Create new reply
            reply = AgentReply(
                tweet_id=tweet_id,
                reply_tweet_id=reply_data.get('reply_tweet_id'),
                reply_text=reply_data['text'],
                model_used=reply_data.get('model_used'),
                analysis_result=reply_data.get('analysis_result'),
                replied_at=datetime.utcnow()
            )

            session.add(reply)
            session.commit()

            logger.info(f"✓ Stored reply to tweet {tweet_id}")

            return reply

        except Exception as e:
            session.rollback()
            logger.error(f"✗ Failed to store reply: {e}")
            return None

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error in store_reply: {e}")
        return None


def get_recent_replied_tweets(days: int = 7) -> list:
    """
    Get list of tweets we've replied to recently.

    Args:
        days: Number of days to look back

    Returns:
        list: List of tweet IDs we've replied to
    """
    try:
        session = get_db_session()

        try:
            from datetime import timedelta
            cutoff_date = datetime.utcnow() - timedelta(days=days)

            result = session.execute(
                select(AgentReply.tweet_id)
                .where(AgentReply.replied_at >= cutoff_date)
                .order_by(AgentReply.replied_at.desc())
            )

            tweet_ids = [row[0] for row in result]

            logger.info(f"Found {len(tweet_ids)} tweets replied to in last {days} days")

            return tweet_ids

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error getting recent replied tweets: {e}")
        return []


def cleanup_old_tweets(days_to_keep: int = 30) -> int:
    """
    Clean up tweets older than specified days.

    Args:
        days_to_keep: Number of days to keep (default: 30)

    Returns:
        int: Number of tweets deleted
    """
    try:
        session = get_db_session()

        try:
            from datetime import timedelta
            cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)

            # Delete old tweets (cascades to related tables)
            result = session.execute(
                select(Tweet).where(Tweet.created_at < cutoff_date)
            )
            old_tweets = result.scalars().all()

            count = len(old_tweets)

            for tweet in old_tweets:
                session.delete(tweet)

            session.commit()

            logger.info(f"✓ Cleaned up {count} tweets older than {days_to_keep} days")

            return count

        except Exception as e:
            session.rollback()
            logger.error(f"✗ Failed to cleanup old tweets: {e}")
            return 0

        finally:
            session.close()

    except Exception as e:
        logger.error(f"✗ Error in cleanup_old_tweets: {e}")
        return 0


if __name__ == "__main__":
    # Test deduplication functions
    logging.basicConfig(level=logging.INFO)

    print("Testing deduplication functions...\n")

    # Test check_tweet_exists
    test_tweet_id = 1234567890
    exists = check_tweet_exists(test_tweet_id)
    print(f"Tweet {test_tweet_id} exists: {exists}")

    # Test has_replied_to_tweet
    has_reply = has_replied_to_tweet(test_tweet_id)
    print(f"Already replied to tweet {test_tweet_id}: {has_reply}")

    print("\n✓ Deduplication tests complete")
