"""
Rate limiting for human-like engagement timing

Ensures Kaia doesn't act too fast and maintains natural timing between actions.
"""

import random
from datetime import datetime, timedelta
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Global tracker for last action time
_last_action_time: Optional[datetime] = None
_last_action_type: Optional[str] = None


def record_action(action_type: str):
    """
    Record that an action was performed.

    Args:
        action_type: Type of action (reply, like, repost, original_tweet, etc.)
    """
    global _last_action_time, _last_action_type
    _last_action_time = datetime.utcnow()
    _last_action_type = action_type
    logger.info(f"Action recorded: {action_type} at {_last_action_time}")


def get_wait_time(action_type: str, tweet_content: str = "") -> int:
    """
    Calculate how long to wait based on action type and content.

    Args:
        action_type: Type of action being performed
        tweet_content: Content of the tweet (for content-based timing)

    Returns:
        Wait time in seconds
    """
    # Base wait times (in seconds)
    wait_times = {
        'reply': (60, 180),      # 1-3 minutes between replies
        'like': (30, 90),        # 30 seconds to 1.5 minutes between likes
        'repost': (90, 240),     # 1.5-4 minutes between reposts
        'quote': (120, 300),     # 2-5 minutes between quote tweets
        'original_tweet': (300, 900),  # 5-15 minutes for original tweets
    }

    min_wait, max_wait = wait_times.get(action_type, (60, 180))

    # Add variability based on content length (longer content = more "reading time")
    content_length_factor = min(len(tweet_content) / 280, 1.0)  # Max 280 chars
    additional_wait = int(content_length_factor * 30)  # Up to 30 extra seconds

    # Random wait time within range + content factor
    base_wait = random.randint(min_wait, max_wait)
    total_wait = base_wait + additional_wait

    logger.debug(f"Calculated wait time for {action_type}: {total_wait}s")

    return total_wait


def can_perform_action(
    action_type: str,
    tweet_content: str = "",
    force: bool = False
) -> tuple[bool, int]:
    """
    Check if enough time has passed to perform an action.

    Args:
        action_type: Type of action to perform
        tweet_content: Content of the tweet
        force: If True, skip time check (for first action)

    Returns:
        Tuple of (can_perform, seconds_to_wait)
    """
    global _last_action_time

    if force or _last_action_time is None:
        return True, 0

    # Calculate required wait time
    required_wait = get_wait_time(_last_action_type or action_type, tweet_content)

    # Check elapsed time
    elapsed = (datetime.utcnow() - _last_action_time).total_seconds()

    if elapsed >= required_wait:
        return True, 0
    else:
        remaining = int(required_wait - elapsed)
        logger.info(f"Rate limit: need to wait {remaining}s before {action_type}")
        return False, remaining


def get_human_like_delay(action_type: str) -> int:
    """
    Get a small random delay to simulate human reaction time.

    Args:
        action_type: Type of action

    Returns:
        Delay in seconds (typically 1-5 seconds)
    """
    # Simulate "thinking time" before acting
    delays = {
        'like': (1, 3),          # Quick reaction
        'reply': (2, 5),         # Need to think about reply
        'repost': (1, 4),        # Quick decision
        'quote': (3, 8),         # Need to write a quote
        'original_tweet': (5, 15),  # Crafting original content
    }

    min_delay, max_delay = delays.get(action_type, (2, 5))
    return random.randint(min_delay, max_delay)


def should_wait_based_on_context(
    previous_tweets_count: int,
    current_hour: int
) -> bool:
    """
    Determine if we should wait based on broader context.

    Args:
        previous_tweets_count: How many tweets we've already processed
        current_hour: Current hour (0-23)

    Returns:
        True if should wait longer
    """
    # After processing many tweets, slow down
    if previous_tweets_count > 20:
        if random.random() < 0.3:  # 30% chance to take a longer break
            logger.info("Taking a longer break after processing many tweets")
            return True

    # Late night/early morning - be less active
    if current_hour < 6 or current_hour > 23:
        if random.random() < 0.5:  # 50% chance to slow down at night
            logger.info("Slowing down during off-hours")
            return True

    return False


if __name__ == "__main__":
    # Test rate limiting
    logging.basicConfig(level=logging.INFO)

    print("Testing rate limiter...\n")

    # First action - should always be allowed
    can_act, wait = can_perform_action("reply", "Test tweet", force=True)
    print(f"First action: can_act={can_act}, wait={wait}s")
    record_action("reply")

    # Immediate second action - should be blocked
    can_act, wait = can_perform_action("reply", "Another tweet")
    print(f"Immediate second action: can_act={can_act}, wait={wait}s")

    # Simulate waiting
    import time
    print(f"\nWaiting 2 seconds...")
    time.sleep(2)

    # Try again
    can_act, wait = can_perform_action("reply", "Another tweet")
    print(f"After 2s: can_act={can_act}, wait={wait}s")

    # Test human-like delay
    delay = get_human_like_delay("quote")
    print(f"\nHuman-like delay for quote: {delay}s")

    print("\n✓ Rate limiter tests complete")
