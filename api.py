"""
Kaia Carter API Server

Provides HTTP endpoints to trigger Kaia's autonomous actions.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
from datetime import datetime, timezone
from typing import Dict, Optional

import config
from engagement.content_generator import generate_original_tweet_content, set_openai_client as set_content_openai
from engagement.actions import post_original_tweet, reply_to_tweet, set_twitter_client as set_actions_twitter
from engagement.decision_maker import set_openai_client as set_decision_openai
from openai import OpenAI
from virtuals_tweepy import Client
from memory.memory_manager import MemoryManager

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global initialization flag and instances
_initialized = False
_memory_manager = None
_twitter_client = None
_openai_client = None


def ensure_initialized():
    """Ensure all systems are initialized before handling requests."""
    global _initialized, _memory_manager, _twitter_client, _openai_client

    if _initialized:
        return True

    try:
        logger.info("Initializing Kaia's systems...")

        # Validate configuration
        config.validate_config()

        # Initialize OpenAI client
        _openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
        set_content_openai(_openai_client)
        set_decision_openai(_openai_client)
        logger.info("✓ OpenAI client initialized")

        # Initialize Twitter client
        _twitter_client = Client(game_twitter_access_token=config.GAME_TWITTER_ACCESS_TOKEN)
        set_actions_twitter(_twitter_client)
        logger.info("✓ Twitter client initialized")

        # Initialize Memory Manager
        _memory_manager = MemoryManager(memory_window_days=config.MEMORY_WINDOW_DAYS)
        logger.info("✓ Memory manager initialized")

        _initialized = True
        logger.info("✓ Kaia's systems initialized successfully")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to initialize systems: {e}", exc_info=True)
        return False


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'initialized': _initialized
    })


@app.route('/post-original', methods=['POST'])
def post_original_content():
    """
    Trigger Kaia to create and post original content.

    Request body (optional):
    {
        "context_hint": "Optional hint about what to talk about",
        "max_topics": 5  // Number of recent topics to consider
    }

    Returns:
    {
        "success": true,
        "tweet_id": "123456789",
        "tweet_text": "...",
        "reasoning": "Why Kaia chose this topic",
        "timestamp": "2025-01-23T10:30:00Z"
    }
    """
    try:
        # Ensure systems are initialized
        if not ensure_initialized():
            return jsonify({
                'success': False,
                'error': 'Systems not initialized. Check configuration.'
            }), 500

        # Parse request body
        data = request.get_json() or {}
        context_hint = data.get('context_hint', '')
        max_topics = data.get('max_topics', 5)

        logger.info("🧠 Kaia's brain is deciding what to post...")

        # Build context from recent memory
        context = build_original_content_context(max_topics)

        # Let Kaia's brain decide what to post
        decision = decide_original_content_topic(context, context_hint)

        if not decision or not decision.get('should_post'):
            logger.info("Kaia decided not to post anything right now")
            return jsonify({
                'success': True,
                'posted': False,
                'reasoning': decision.get('reasoning', 'Not the right time to post'),
                'timestamp': datetime.now(timezone.utc).isoformat()
            })

        # Generate the content
        content_hint = decision.get('topic')
        tweet_text = generate_original_tweet_content(context, content_hint)

        if not tweet_text:
            logger.error("Failed to generate tweet content")
            return jsonify({
                'success': False,
                'error': 'Failed to generate content'
            }), 500

        # Post the tweet and store in database
        topic = decision.get('topic', 'General')
        tweet_id = post_original_tweet(tweet_text, store_in_db=True, topic=topic)

        if not tweet_id:
            logger.error("Failed to post tweet")
            return jsonify({
                'success': False,
                'error': 'Failed to post tweet'
            }), 500

        logger.info(f"✓ Posted original tweet: {tweet_id}")

        return jsonify({
            'success': True,
            'posted': True,
            'tweet_id': str(tweet_id),
            'tweet_text': tweet_text,
            'reasoning': decision.get('reasoning', ''),
            'topic': decision.get('topic', ''),
            'timestamp': datetime.now(timezone.utc).isoformat()
        })

    except Exception as e:
        logger.error(f"✗ Error posting original content: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def build_original_content_context(max_topics: int = 5) -> Dict:
    """
    Build context for original content from Kaia's memory.

    Args:
        max_topics: Number of recent topics to include

    Returns:
        Context dictionary with recent topics and learnings
    """
    global _memory_manager

    try:
        # Get recent topics from database
        if not _memory_manager:
            logger.warning("Memory manager not initialized, returning empty context")
            return {
                'recent_topics': [],
                'recent_activity': [],
                'total_interactions': 0
            }

        recent_replies = _memory_manager.get_recent_replies(limit=max_topics * 2)

        # Extract topics and insights
        topics = []
        for reply in recent_replies:
            if reply and reply.get('analysis_result'):
                analysis = reply.get('analysis_result')
                if analysis and isinstance(analysis, dict):
                    category = analysis.get('topic_category')
                    if category and category != 'None':
                        topics.append(category)

        # Get unique topics
        unique_topics = list(set(topics))[:max_topics] if topics else []

        return {
            'recent_topics': unique_topics,
            'recent_activity': recent_replies[:5] if recent_replies else [],
            'total_interactions': len(recent_replies) if recent_replies else 0
        }

    except Exception as e:
        logger.error(f"Error building context: {e}", exc_info=True)
        return {
            'recent_topics': [],
            'recent_activity': [],
            'total_interactions': 0
        }


def decide_original_content_topic(context: Dict, hint: str = "") -> Optional[Dict]:
    """
    Let Kaia's brain decide what topic to post about.

    Args:
        context: Context from memory
        hint: Optional hint from user

    Returns:
        Decision dictionary with topic and reasoning
    """
    try:
        from openai import OpenAI

        # Get OpenAI client
        client = OpenAI(api_key=config.OPENAI_API_KEY)

        topics_text = ", ".join(context.get('recent_topics', [])) if context.get('recent_topics') else "No recent topics"
        hint_text = f"\n\nUser hint: {hint}" if hint else ""

        prompt = f"""You are Kaia Carter's brain. You're deciding what to post on Twitter.

## Your Recent Activity:
- Recent topics you've discussed: {topics_text}
- Total interactions: {context.get('total_interactions', 0)}
{hint_text}

## Your Task:
Decide if you should post something and what topic to talk about.

Consider:
1. **Timing**: Is it a good time to share thoughts?
2. **Value**: Do you have something interesting to say?
3. **Variety**: Should you explore a new topic or build on recent discussions?
4. **Authenticity**: What genuinely interests you right now?

Your expertise areas:
- AI & Machine Learning
- Blockchain & Web3
- Finance & Markets
- Marketing & Growth
- Physics
- Mathematics
- Philosophy
- Movies & Series

## Response Format:
Return JSON only:
{{
    "should_post": true/false,
    "topic": "Brief description of what to talk about",
    "reasoning": "Why you chose this topic",
    "confidence": 0.0-1.0
}}

Examples:
- {{"should_post": true, "topic": "Connect quantum computing to current AI developments", "reasoning": "Interesting intersection people might miss", "confidence": 0.85}}
- {{"should_post": false, "topic": null, "reasoning": "Posted recently, don't want to spam", "confidence": 0.9}}

Respond with JSON only:"""

        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are Kaia Carter's decision-making system. Return valid JSON only."},
                {"role": "user", "content": prompt}
            ]
        )

        decision_text = response.choices[0].message.content.strip()

        # Parse JSON
        import json
        import re
        try:
            decision = json.loads(decision_text)
        except json.JSONDecodeError:
            json_match = re.search(r'\{.*\}', decision_text, re.DOTALL)
            if json_match:
                decision = json.loads(json_match.group())
            else:
                logger.error("Failed to parse decision JSON")
                return None

        logger.info(f"Decision: {decision.get('should_post')} - {decision.get('reasoning')}")
        return decision

    except Exception as e:
        logger.error(f"Error deciding topic: {e}")
        return None


@app.route('/post-thread', methods=['POST'])
def post_thread():
    """
    Trigger Kaia to create and post a multi-tweet thread.

    Request body:
    {
        "context_hint": "Complete the thread about 5 marketing LLM tactics",
        "max_tweets": 5  // Optional: max tweets in thread
    }

    Returns:
    {
        "success": true,
        "posted": true,
        "thread_id": "123456789",  // First tweet ID
        "tweet_ids": ["123", "456", "789"],
        "tweets": ["tweet 1", "tweet 2", "tweet 3"],
        "reasoning": "...",
        "timestamp": "2025-01-23T10:30:00Z"
    }
    """
    try:
        # Ensure systems are initialized
        if not ensure_initialized():
            return jsonify({
                'success': False,
                'error': 'Systems not initialized. Check configuration.'
            }), 500

        # Parse request body
        data = request.get_json() or {}
        context_hint = data.get('context_hint', '')
        max_tweets = data.get('max_tweets', 10)  # Max 10 tweets per thread

        if not context_hint:
            return jsonify({
                'success': False,
                'error': 'context_hint is required for thread creation'
            }), 400

        logger.info(f"🧠 Kaia is creating a thread about: {context_hint}")

        # Build context from recent memory
        context = build_original_content_context(5)

        # Let Kaia's brain generate the full thread content
        thread_content = generate_thread_content(context, context_hint)

        if not thread_content:
            logger.error("Failed to generate thread content")
            return jsonify({
                'success': False,
                'error': 'Failed to generate thread content'
            }), 500

        # Split content into tweet-sized chunks (280 chars max)
        tweets = split_into_tweets(thread_content, max_tweets)

        if not tweets:
            logger.error("No tweets generated from content")
            return jsonify({
                'success': False,
                'error': 'Failed to split content into tweets'
            }), 500

        logger.info(f"Generated {len(tweets)} tweets for thread")

        # Post the thread (with topic for first tweet)
        tweet_ids = post_tweet_thread(tweets, topic=context_hint[:50] if context_hint else None)

        if not tweet_ids:
            logger.error("Failed to post thread")
            return jsonify({
                'success': False,
                'error': 'Failed to post thread'
            }), 500

        logger.info(f"✓ Posted thread with {len(tweet_ids)} tweets")

        return jsonify({
            'success': True,
            'posted': True,
            'thread_id': str(tweet_ids[0]),  # First tweet ID
            'tweet_ids': [str(tid) for tid in tweet_ids],
            'tweets': tweets,
            'total_tweets': len(tweets),
            'timestamp': datetime.now(timezone.utc).isoformat()
        })

    except Exception as e:
        logger.error(f"✗ Error posting thread: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """
    Get Kaia's statistics.

    Returns:
    {
        "total_replies": 123,
        "total_tweets": 456,
        "recent_topics": ["AI", "Blockchain"],
        "timestamp": "2025-01-23T10:30:00Z"
    }
    """
    global _memory_manager

    try:
        if not ensure_initialized():
            return jsonify({
                'success': False,
                'error': 'Systems not initialized'
            }), 500

        # Get stats from memory
        recent_replies = _memory_manager.get_recent_replies(limit=10)

        topics = []
        for reply in recent_replies:
            if reply.get('analysis_result'):
                category = reply['analysis_result'].get('topic_category')
                if category and category != 'None':
                    topics.append(category)

        unique_topics = list(set(topics))

        return jsonify({
            'success': True,
            'total_replies': len(recent_replies),
            'recent_topics': unique_topics,
            'timestamp': datetime.now(timezone.utc).isoformat()
        })

    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def generate_thread_content(context: Dict, hint: str) -> Optional[str]:
    """
    Generate full thread content using LLM.

    Args:
        context: Context from memory
        hint: Topic/instruction for the thread

    Returns:
        Full thread content as a single string
    """
    try:
        from openai import OpenAI

        client = OpenAI(api_key=config.OPENAI_API_KEY)

        topics_text = ", ".join(context.get('recent_topics', [])) if context.get('recent_topics') else "No recent topics"

        prompt = f"""You are Kaia Carter. You're creating a Twitter thread.

## Thread Topic/Instruction:
{hint}

## Your Recent Topics:
{topics_text}

## Your Task:
Write a complete Twitter thread as continuous text. The content will be automatically split into tweets.

Guidelines:
- Write naturally, don't number the tweets
- Each main point should be a natural paragraph break
- Keep language simple and direct (lowercase style)
- No em dashes, minimal emojis
- Focus on practical, actionable insights
- Show deep understanding through simple explanations
- Total length: aim for 500-1500 characters (will be split into multiple tweets)

Your expertise: AI, blockchain, finance, marketing, physics, mathematics, philosophy, movies

Write the complete thread content:"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are Kaia Carter creating a Twitter thread. Write continuous text that will be split into tweets."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8
        )

        content = response.choices[0].message.content.strip()
        logger.info(f"✓ Generated thread content: {len(content)} characters")
        return content

    except Exception as e:
        logger.error(f"Error generating thread content: {e}", exc_info=True)
        return None


def split_into_tweets(content: str, max_tweets: int = 10) -> list:
    """
    Split content into tweet-sized chunks (280 chars max).

    Args:
        content: Full thread content
        max_tweets: Maximum number of tweets to create

    Returns:
        List of tweet texts
    """
    MAX_CHARS = 270  # Leave room for thread indicators if needed

    tweets = []

    # Split by double newlines (paragraphs) first
    paragraphs = content.split('\n\n')

    current_tweet = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If paragraph fits in current tweet
        if len(current_tweet) + len(para) + 2 <= MAX_CHARS:
            if current_tweet:
                current_tweet += "\n\n" + para
            else:
                current_tweet = para
        else:
            # Save current tweet if it has content
            if current_tweet:
                tweets.append(current_tweet)
                current_tweet = para
            else:
                # Paragraph itself is too long, split by sentences
                sentences = para.split('. ')
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    # Add period back if it was removed
                    if not sentence.endswith('.'):
                        sentence += '.'

                    if len(current_tweet) + len(sentence) + 1 <= MAX_CHARS:
                        if current_tweet:
                            current_tweet += " " + sentence
                        else:
                            current_tweet = sentence
                    else:
                        if current_tweet:
                            tweets.append(current_tweet)
                        current_tweet = sentence

    # Add remaining content
    if current_tweet:
        tweets.append(current_tweet)

    # Limit to max_tweets
    tweets = tweets[:max_tweets]

    logger.info(f"Split content into {len(tweets)} tweets")
    return tweets


def post_tweet_thread(tweets: list, topic: Optional[str] = None) -> Optional[list]:
    """
    Post a thread by replying to previous tweets.

    Args:
        tweets: List of tweet texts
        topic: Optional topic for categorization

    Returns:
        List of tweet IDs, or None on failure
    """
    global _twitter_client

    if not tweets:
        return None

    tweet_ids = []

    try:
        # Post first tweet (store in DB with topic)
        first_tweet_id = post_original_tweet(tweets[0], store_in_db=True, topic=topic)
        if not first_tweet_id:
            logger.error("Failed to post first tweet in thread")
            return None

        tweet_ids.append(first_tweet_id)
        logger.info(f"✓ Posted thread starter: {first_tweet_id}")

        # Post remaining tweets as replies
        previous_tweet_id = first_tweet_id

        for i, tweet_text in enumerate(tweets[1:], 2):
            import time
            time.sleep(2)  # Small delay between tweets

            reply_id = reply_to_tweet(previous_tweet_id, tweet_text)
            if not reply_id:
                logger.error(f"Failed to post tweet {i} in thread")
                break

            tweet_ids.append(reply_id)
            previous_tweet_id = reply_id
            logger.info(f"✓ Posted thread tweet {i}/{len(tweets)}: {reply_id}")

        logger.info(f"✓ Thread posted: {len(tweet_ids)}/{len(tweets)} tweets")
        return tweet_ids

    except Exception as e:
        logger.error(f"Error posting thread: {e}", exc_info=True)
        return tweet_ids if tweet_ids else None


if __name__ == '__main__':
    # Run the Flask app
    port = 5000
    debug = True

    logger.info(f"Starting Kaia Carter API on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
