"""
Kaia Carter - Autonomous AI Twitter Influencer Agent

Kaia makes her own decisions about what to do and when, using her LLM "brain".
She can reply, like, repost, quote, post original tweets, and respond to mentions.
"""

import time
from typing import List, Optional, Dict
from datetime import datetime, timezone
from virtuals_tweepy import Client
from openai import OpenAI

import config
from memory.memory_manager import MemoryManager

# Engagement modules
from engagement.decision_maker import decide_action, decide_batch_engagement, set_openai_client as set_decision_openai
from engagement.content_generator import (
    generate_quote_tweet_content,
    generate_original_tweet_content,
    generate_reply_content_enhanced,
    set_openai_client as set_content_openai
)
from engagement.actions import (
    repost_tweet,
    quote_tweet,
    reply_to_tweet,
    post_original_tweet,
    set_twitter_client as set_actions_twitter
)
from engagement.mentions import fetch_mentions

# Global state
twitter_client: Optional[Client] = None
openai_client: Optional[OpenAI] = None
memory_manager: Optional[MemoryManager] = None
activity_log: List[Dict] = []
last_action_time: Optional[datetime] = None
kaia_user_id: Optional[int] = None


def initialize_systems():
    """Initialize all systems: Twitter, OpenAI, Memory, and Engagement modules."""
    global twitter_client, openai_client, memory_manager, kaia_user_id

    print("Initializing Kaia's systems...")

    # Initialize Twitter client
    twitter_client = Client(
        game_twitter_access_token=config.GAME_TWITTER_ACCESS_TOKEN
    )
    print("✓ Twitter client initialized")

    # Get Kaia's user ID
    try:
        me = twitter_client.get_me()
        kaia_user_id = me.data.id
        print(f"✓ Authenticated as user ID: {kaia_user_id}")
    except Exception as e:
        print(f"⚠ Could not get user ID: {e}")
        kaia_user_id = None

    # Initialize OpenAI client
    openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
    print("✓ OpenAI client initialized")

    # Initialize Memory Manager
    memory_manager = MemoryManager(memory_window_days=config.MEMORY_WINDOW_DAYS)
    print("✓ Memory Manager initialized")

    # Show memory stats
    stats = memory_manager.get_memory_stats()
    print(f"  └─ Tweets in memory: {stats.get('tweets_in_window', 0)}")
    print(f"  └─ Replies in memory: {stats.get('replies_in_window', 0)}")

    # Set clients for engagement modules
    set_decision_openai(openai_client)
    set_content_openai(openai_client)
    set_actions_twitter(twitter_client)

    print("✓ All systems initialized!")


def get_user_id(username: str) -> Optional[int]:
    """Get Twitter user ID for a username."""
    try:
        user = twitter_client.get_user(username=username)
        if user.data:
            return user.data.id
        return None
    except Exception as e:
        print(f"✗ Error getting user ID for @{username}: {e}")
        return None


def fetch_recent_tweets(username: str, max_results: int = 10) -> List[Dict]:
    """
    Fetch recent tweets from a specific user with FULL content.

    This ensures we get complete tweet text, even for long-form tweets (up to 25K chars).
    """
    try:
        print(f"\nFetching tweets from @{username}...")

        user_id = get_user_id(username)
        if not user_id:
            print(f"✗ Could not find user @{username}")
            return []

        # Fetch with explicit tweet fields to ensure full content
        tweets = twitter_client.get_users_tweets(
            id=user_id,
            max_results=min(max_results, 100),
            tweet_fields=["text", "created_at", "public_metrics", "conversation_id", "note_tweet"],
            expansions=["referenced_tweets.id"]
        )

        if not tweets.data:
            print(f"✗ No tweets found for @{username}")
            return []

        tweet_list = []
        for tweet in tweets.data:
            # Get full text - check for note_tweet (long-form) first
            full_text = tweet.text
            if hasattr(tweet, 'note_tweet') and tweet.note_tweet:
                # Long-form tweet (Twitter Premium/Blue allows up to 25K chars)
                full_text = tweet.note_tweet.get('text', tweet.text)

            # Log if we got a long tweet
            if len(full_text) > 280:
                print(f"  📄 Long-form tweet detected: {len(full_text)} characters")

            tweet_list.append({
                "id": tweet.id,
                "text": full_text,  # Full content, not truncated
                "author": username,
                "author_user_id": user_id,
                "created_at": tweet.created_at if hasattr(tweet, 'created_at') else datetime.now(timezone.utc),
                "conversation_id": tweet.conversation_id if hasattr(tweet, 'conversation_id') else None,
                "public_metrics": tweet.public_metrics if hasattr(tweet, 'public_metrics') else None,
                "type": "timeline"
            })

        print(f"✓ Fetched {len(tweet_list)} tweets from @{username} (full content)")
        return tweet_list

    except Exception as e:
        print(f"✗ Error fetching tweets from @{username}: {e}")
        return []


def record_activity(action_type: str, description: str):
    """Record an activity in the log."""
    global last_action_time

    activity_log.append({
        'type': action_type,
        'description': description,
        'timestamp': datetime.now(timezone.utc),
        'time_ago': '0 seconds'
    })

    last_action_time = datetime.now(timezone.utc)

    # Update time_ago for all activities
    for activity in activity_log:
        elapsed = (datetime.now(timezone.utc) - activity['timestamp']).total_seconds()
        if elapsed < 60:
            activity['time_ago'] = f"{int(elapsed)} seconds"
        elif elapsed < 3600:
            activity['time_ago'] = f"{int(elapsed / 60)} minutes"
        else:
            activity['time_ago'] = f"{int(elapsed / 3600)} hours"


def build_decision_context(tweet: Dict, tweets_processed: int, actions_taken: int) -> Dict:
    """Build context for the LLM decision maker."""
    # Calculate time since last action
    time_since_last = "N/A"
    if last_action_time:
        elapsed = (datetime.now(timezone.utc) - last_action_time).total_seconds()
        if elapsed < 60:
            time_since_last = f"{int(elapsed)} seconds"
        else:
            time_since_last = f"{int(elapsed / 60)} minutes"

    return {
        'recent_activity': activity_log[-10:],  # Last 10 activities
        'current_tweet': tweet,
        'time_info': {
            'current_time': datetime.now(timezone.utc).strftime('%H:%M'),
            'time_since_last_action': time_since_last
        },
        'tweets_processed': tweets_processed,
        'replies_posted': actions_taken
    }


def execute_predetermined_action(tweet: Dict, action: str, reasoning: str) -> bool:
    """
    Execute a predetermined action (from batch decision).

    Args:
        tweet: The tweet to act on
        action: The action to take (reply/repost/quote/original_tweet)
        reasoning: Why this action was chosen

    Returns:
        True if action was successful
    """
    print(f"\n🎬 Executing action: {action.upper()}")

    try:
        # Build memory context
        memory_context = memory_manager.build_context_for_reply(tweet)

        if action == 'repost':
            success = repost_tweet(tweet['id'])
            if success:
                record_activity('repost', f"Reposted tweet from @{tweet['author']}")
            return success

        elif action == 'reply':
            # Check deduplication
            if memory_manager.has_replied(tweet['id']):
                print(f"  Already replied to this tweet")
                return False

            # Generate reply using the reasoning as content hint
            reply_text = generate_reply_content_enhanced(tweet, memory_context, reasoning)
            if not reply_text:
                return False

            # Check diversity
            is_unique, _similar = memory_manager.check_response_diversity(
                reply_text,
                "Other",
                config.RESPONSE_SIMILARITY_THRESHOLD
            )

            if not is_unique:
                print(f"  Reply too similar to recent responses, skipping")
                return False

            # Post reply
            reply_id = reply_to_tweet(tweet['id'], reply_text)
            if reply_id:
                # Store in memory
                memory_manager.store_interaction(
                    tweet_data=tweet,
                    reply_data={'text': reply_text, 'reply_tweet_id': reply_id, 'model_used': 'gpt-5-mini'},
                    analysis_result={'topic_category': 'Other', 'should_reply': True, 'confidence': 0.9}
                )
                record_activity('reply', f"Replied to @{tweet['author']}: {reply_text[:30]}...")
                return True
            return False

        elif action == 'quote':
            # Generate quote content
            quote_text = generate_quote_tweet_content(tweet, memory_context, reasoning)
            if not quote_text:
                return False

            # Post quote tweet
            quote_id = quote_tweet(tweet['id'], quote_text)
            if quote_id:
                record_activity('quote', f"Quoted @{tweet['author']}: {quote_text[:30]}...")
                return True
            return False

        elif action == 'original_tweet':
            # Generate original tweet inspired by what we've seen
            recent_topics = [a.get('description', '') for a in activity_log[-5:]]
            context = {
                'recent_topics': recent_topics,
                'recent_activity': activity_log[-5:]
            }
            tweet_text = generate_original_tweet_content(context, reasoning)
            if not tweet_text:
                return False

            # Post original tweet and store in DB
            tweet_id = post_original_tweet(tweet_text, store_in_db=True, topic=reasoning[:50])
            if tweet_id:
                record_activity('original_tweet', f"Posted: {tweet_text[:30]}...")
                return True
            return False

        else:
            print(f"  Unknown action: {action}")
            return False

    except Exception as e:
        print(f"✗ Error executing action: {e}")
        return False


def execute_action(decision: Dict, tweet: Dict) -> bool:
    """
    Execute the action decided by Kaia's brain.

    Returns:
        True if action was successful
    """
    action = decision['action']
    content_hint = decision.get('content_hint', '')

    print(f"\n🎬 Executing action: {action.upper()}")

    try:
        # Build memory context
        memory_context = memory_manager.build_context_for_reply(tweet)

        if action == 'skip':
            record_activity('skip', f"Skipped tweet from @{tweet['author']}")
            return False

        elif action == 'take_break':
            wait_minutes = decision.get('wait_minutes', 5)
            print(f"💤 Taking a {wait_minutes} minute break...")
            record_activity('break', f"Taking {wait_minutes} min break")
            time.sleep(wait_minutes * 60)
            return False

        elif action == 'repost':
            success = repost_tweet(tweet['id'])
            if success:
                record_activity('repost', f"Reposted tweet from @{tweet['author']}")
            return success

        elif action == 'reply':
            # Check deduplication
            if memory_manager.has_replied(tweet['id']):
                print(f"  Already replied to this tweet")
                return False

            # Generate reply
            reply_text = generate_reply_content_enhanced(tweet, memory_context, content_hint)
            if not reply_text:
                return False

            # Check diversity
            is_unique, _similar = memory_manager.check_response_diversity(
                reply_text,
                "Other",  # We don't have topic here, use generic
                config.RESPONSE_SIMILARITY_THRESHOLD
            )

            if not is_unique:
                print(f"  Reply too similar to recent responses, skipping")
                return False

            # Post reply
            reply_id = reply_to_tweet(tweet['id'], reply_text)
            if reply_id:
                # Store in memory
                memory_manager.store_interaction(
                    tweet_data=tweet,
                    reply_data={'text': reply_text, 'reply_tweet_id': reply_id, 'model_used': 'gpt-5-mini'},
                    analysis_result={'topic_category': 'Other', 'should_reply': True, 'confidence': 0.9}
                )
                record_activity('reply', f"Replied to @{tweet['author']}: {reply_text[:30]}...")
                return True
            return False

        elif action == 'quote':
            # Generate quote content
            quote_text = generate_quote_tweet_content(tweet, memory_context, content_hint)
            if not quote_text:
                return False

            # Post quote
            quote_id = quote_tweet(tweet['id'], quote_text)
            if quote_id:
                record_activity('quote', f"Quote tweeted @{tweet['author']}: {quote_text[:30]}...")
                return True
            return False

        elif action == 'original_tweet':
            # Generate original content
            context_with_topics = {
                **memory_context,
                'recent_topics': [],  # Could extract from memory
                'recent_activity': activity_log[-10:]
            }

            tweet_text = generate_original_tweet_content(context_with_topics, content_hint)
            if not tweet_text:
                return False

            # Post original tweet and store in DB
            topic = content_hint[:50] if content_hint else 'General'
            tweet_id = post_original_tweet(tweet_text, store_in_db=True, topic=topic)
            if tweet_id:
                record_activity('original_tweet', f"Posted: {tweet_text[:30]}...")
                return True
            return False

        else:
            print(f"Unknown action: {action}")
            return False

    except Exception as e:
        print(f"✗ Error executing action: {e}")
        return False


def process_tweet_autonomously(tweet: Dict, tweets_processed: int, actions_taken: int) -> bool:
    """
    Process a tweet with full autonomy - Kaia decides everything.

    Returns:
        True if an action was taken
    """
    print(f'\n{"="*60}')
    print(f'Tweet from @{tweet["author"]} ({tweet["type"]}):')
    print(f'  "{tweet["text"][:100]}{"..." if len(tweet["text"]) > 100 else ""}"')
    print(f'{"="*60}')

    # Build context for decision making
    context = build_decision_context(tweet, tweets_processed, actions_taken)

    # Let Kaia's brain decide what to do
    decision = decide_action(context)

    # Check if we should wait
    wait_minutes = decision.get('wait_minutes', 0)
    if wait_minutes > 0:
        print(f"⏱️  Waiting {wait_minutes} minutes before acting...")
        time.sleep(wait_minutes * 60)

    # Execute the decided action
    success = execute_action(decision, tweet)

    return success


def main():
    """Main function - Kaia's autonomous operation loop."""
    print("=" * 60)
    print(f"Starting {config.AGENT_NAME} - Autonomous AI Agent")
    print("=" * 60)

    # Validate configuration
    try:
        config.validate_config()
    except ValueError as e:
        print(f"\n✗ Configuration error: {e}")
        print("\nPlease create a .env file based on .env.example")
        return

    # Initialize all systems
    try:
        initialize_systems()
    except Exception as e:
        print(f"\n✗ Failed to initialize systems: {e}")
        return

    # Statistics
    total_tweets_processed = 0
    total_actions_taken = 0
    all_tweets = []

    # Fetch tweets from target accounts
    for username in config.TARGET_ACCOUNTS:
        username = username.strip()
        if not username:
            continue

        print(f"\n{'='*60}")
        print(f"Fetching from: @{username}")
        print('='*60)

        tweets = fetch_recent_tweets(username, config.MAX_TWEETS_PER_ACCOUNT)
        all_tweets.extend(tweets)

    # Fetch mentions if user ID is available
    if kaia_user_id:
        print(f"\n{'='*60}")
        print(f"Checking mentions for @Kaia_HQ")
        print('='*60)

        mentions = fetch_mentions(twitter_client, kaia_user_id, max_results=10)
        if mentions:
            print(f"✓ Found {len(mentions)} mentions")
            # Add author username to mentions (requires additional API call)
            for mention in mentions:
                mention['author'] = f"user_{mention.get('author_id', 'unknown')}"
            all_tweets.extend(mentions)

    total_tweets_fetched = len(all_tweets)
    print(f"\n{'='*60}")
    print(f"Total tweets fetched: {total_tweets_fetched}")
    print(f"{'='*60}")

    if not all_tweets:
        print("\n✓ No tweets to process")
        return

    # BATCH DECISION: Let Kaia's brain see ALL tweets and decide which to engage with
    print(f"\n🧠 Kaia's brain is evaluating all {len(all_tweets)} tweets...")
    print(f"   She'll decide which ones (if any) are worth engaging with\n")

    batch_context = {
        'recent_activity': activity_log[-10:] if activity_log else [],
        'tweets_processed': total_tweets_processed,
        'actions_taken': total_actions_taken
    }

    selected_tweets = decide_batch_engagement(all_tweets, batch_context)

    if not selected_tweets:
        print("\n✓ Kaia decided not to engage with any tweets this time")
        print("   (Being selective is more human-like!)")
        return

    print(f"\n{'='*60}")
    print(f"Kaia selected {len(selected_tweets)} tweets to engage with")
    print(f"{'='*60}")

    # Process only the selected tweets in priority order
    for selected in sorted(selected_tweets, key=lambda x: x['priority']):
        total_tweets_processed += 1
        tweet = selected['tweet']
        predetermined_action = selected['action']

        print(f"\n📍 Tweet {total_tweets_processed}/{len(selected_tweets)}")
        print(f"   From: @{tweet['author']}")
        print(f"   Tweet: {tweet['text'][:100]}...")
        print(f"   Kaia's plan: {predetermined_action.upper()}")
        print(f"   Reasoning: {selected['reasoning']}")

        # Execute the predetermined action
        success = execute_predetermined_action(
            tweet=tweet,
            action=predetermined_action,
            reasoning=selected['reasoning']
        )

        if success:
            total_actions_taken += 1

        # Small delay between actions
        if total_tweets_processed < len(selected_tweets):
            wait_time = 30  # 30 seconds between engagements
            print(f"\n⏱️  Waiting {wait_time} seconds before next engagement...")
            time.sleep(wait_time)

    # Print summary
    print("\n" + "=" * 60)
    print("Session Summary")
    print("=" * 60)
    print(f"Tweets fetched: {total_tweets_fetched}")
    print(f"Tweets selected for engagement: {len(selected_tweets)}")
    print(f"Tweets processed: {total_tweets_processed}")
    print(f"Actions successfully taken: {total_actions_taken}")

    if total_tweets_processed > 0:
        action_rate = (total_actions_taken / total_tweets_processed) * 100
        print(f"Action rate: {action_rate:.1f}%")

    # Show activity breakdown
    if activity_log:
        print(f"\nActivity Breakdown:")
        action_types = {}
        for activity in activity_log:
            action_type = activity['type']
            action_types[action_type] = action_types.get(action_type, 0) + 1

        for action_type, count in sorted(action_types.items(), key=lambda x: x[1], reverse=True):
            print(f"  {action_type}: {count}")

    print(f"\n✓ {config.AGENT_NAME} session complete!")
    print(f"Kaia made {total_actions_taken} autonomous decisions.")


if __name__ == "__main__":
    main()
