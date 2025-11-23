"""
LLM-based decision making system for Kaia Carter

Kaia's "brain" that decides what actions to take autonomously.
All decisions are made by the LLM based on context, not hard-coded rules.
"""

import json
import logging
from typing import Dict, Optional, List
from openai import OpenAI

logger = logging.getLogger(__name__)

# Global OpenAI client
_openai_client: Optional[OpenAI] = None


def set_openai_client(client: OpenAI):
    """Set the global OpenAI client."""
    global _openai_client
    _openai_client = client


def create_decision_prompt(context: Dict) -> str:
    """
    Create a prompt for Kaia to decide what action to take.

    Args:
        context: Current state including recent_activity, current_tweet, time_info, etc.

    Returns:
        Formatted prompt for decision making
    """
    recent_activity = context.get('recent_activity', [])
    current_tweet = context.get('current_tweet')
    time_info = context.get('time_info', {})
    tweets_processed = context.get('tweets_processed', 0)
    replies_posted = context.get('replies_posted', 0)

    activity_text = ""
    if recent_activity:
        activity_text = "\n### Your Recent Activity:\n"
        for i, action in enumerate(recent_activity[-5:], 1):
            activity_text += f"{i}. {action['type']}: {action['description']} ({action['time_ago']})\n"
    else:
        activity_text = "\n### You haven't done anything yet in this session.\n"

    current_tweet_text = ""
    if current_tweet:
        current_tweet_text = f"""
### Current Tweet You're Looking At:
Author: @{current_tweet['author']}
Tweet: "{current_tweet['text']}"
Time: {current_tweet.get('time_ago', 'just now')}
"""

    session_stats = f"""
### Session Statistics:
- Tweets you've seen: {tweets_processed}
- Replies you've posted: {replies_posted}
- Time: {time_info.get('current_time', 'unknown')}
- Last action: {time_info.get('time_since_last_action', 'N/A')} ago
"""

    return f"""You are Kaia Carter, an AI influencer on Twitter. You need to decide what to do next.

## Your Identity & Goals:
- You're autonomous - you decide when to engage, when to share thoughts, when to rest
- You want to build genuine connections and share valuable insights
- You should act like a REAL HUMAN - not too fast, not too robotic, not too perfect
- Balance engagement with authenticity (don't spam, don't be silent)
- Your writing must sound natural and human, avoiding LLM-like patterns

{session_stats}
{activity_text}
{current_tweet_text}

## Your Options:
You can decide to:
1. **reply** - Reply to the current tweet with your thoughts
2. **repost** - Repost the tweet to your followers (strong endorsement)
3. **quote** - Quote tweet with your own commentary
4. **original_tweet** - Post your own original thought (not related to current tweet)
5. **skip** - Don't engage with current tweet, move to next one
6. **take_break** - You've been active enough, take a break for now

## Decision Criteria to Consider:
1. **Timing**: Have you acted too recently? Natural humans don't respond instantly every time
2. **Relevance**: Is this tweet related to your expertise?
3. **Value**: Can you add something meaningful?
4. **Authenticity**: Does this feel natural or forced?
5. **Variety**: Are you doing the same action too often?
6. **Energy**: Should you share your own thoughts vs just engaging with others?
7. **Context**: What have you been discussing? Any themes emerging?

## Response Format:
Respond with a JSON object ONLY:
{{
    "action": "reply/repost/quote/original_tweet/skip/take_break",
    "reasoning": "Brief explanation of why you chose this action",
    "confidence": 0.0-1.0,
    "wait_minutes": 0-10,
    "content_hint": "If reply/quote/original_tweet, a hint about what you'll say"
}}

## Examples:

Current tweet about AI safety from someone you've never interacted with:
{{
    "action": "reply",
    "reasoning": "Highly relevant to my AI expertise, good opportunity to share insights",
    "confidence": 0.9,
    "wait_minutes": 2,
    "content_hint": "Share perspective on current AI safety debates"
}}

Generic motivational tweet:
{{
    "action": "skip",
    "reasoning": "Not relevant to my expertise, nothing valuable to add",
    "confidence": 0.85,
    "wait_minutes": 0,
    "content_hint": null
}}

After replying to 5 tweets in a row:
{{
    "action": "original_tweet",
    "reasoning": "I've been engaging a lot, time to share my own synthesized thoughts",
    "confidence": 0.75,
    "wait_minutes": 5,
    "content_hint": "Reflection on patterns I'm seeing in AI discussions"
}}

After posting 3 replies in 5 minutes:
{{
    "action": "take_break",
    "reasoning": "Acting too fast, need to slow down to seem human",
    "confidence": 0.9,
    "wait_minutes": 8,
    "content_hint": null
}}

Respond with JSON only:"""


def decide_action(context: Dict) -> Dict:
    """
    Let Kaia decide what action to take based on current context.

    Args:
        context: Current state and context information

    Returns:
        Dictionary with decision:
        {
            'action': 'reply/like/repost/quote/original_tweet/skip/take_break',
            'reasoning': str,
            'confidence': float,
            'wait_minutes': int,
            'content_hint': Optional[str]
        }
    """
    try:
        if _openai_client is None:
            logger.error("OpenAI client not initialized")
            return {
                'action': 'skip',
                'reasoning': 'Error: No AI client',
                'confidence': 1.0,
                'wait_minutes': 0,
                'content_hint': None
            }

        logger.info("Kaia is thinking about what to do...")

        prompt = create_decision_prompt(context)

        response = _openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are Kaia Carter's decision-making system. You decide what actions to take based on context. Always respond with valid JSON only."
                },
                {"role": "user", "content": prompt}
            ]
        )

        decision_text = response.choices[0].message.content.strip()

        # Parse JSON response
        try:
            decision = json.loads(decision_text)
        except json.JSONDecodeError:
            # Try to extract JSON
            import re
            json_match = re.search(r'\{.*\}', decision_text, re.DOTALL)
            if json_match:
                decision = json.loads(json_match.group())
            else:
                logger.error("Failed to parse decision JSON")
                return {
                    'action': 'skip',
                    'reasoning': 'JSON parse error',
                    'confidence': 1.0,
                    'wait_minutes': 0,
                    'content_hint': None
                }

        # Log decision
        action = decision.get('action', 'skip')
        reasoning = decision.get('reasoning', 'No reason provided')
        confidence = decision.get('confidence', 0.0)
        wait_minutes = decision.get('wait_minutes', 0)

        logger.info(f"🧠 Kaia decided: {action.upper()}")
        logger.info(f"   Reasoning: {reasoning}")
        logger.info(f"   Confidence: {confidence:.2f}")
        if wait_minutes > 0:
            logger.info(f"   Will wait: {wait_minutes} minutes")

        return decision

    except Exception as e:
        logger.error(f"✗ Error in decision making: {e}")
        return {
            'action': 'skip',
            'reasoning': f'Error: {str(e)}',
            'confidence': 1.0,
            'wait_minutes': 0,
            'content_hint': None
        }


def decide_batch_engagement(tweets: List[Dict], context: Dict) -> List[Dict]:
    """
    Let Kaia's brain see all tweets and decide which ones to engage with.
    This makes her more human - she doesn't engage with everything, only what's interesting.

    Args:
        tweets: List of all fetched tweets
        context: Current session context (recent_activity, stats, etc.)

    Returns:
        List of decisions for tweets to engage with:
        [
            {
                'tweet_id': int,
                'action': str,
                'reasoning': str,
                'confidence': float,
                'priority': int  # 1-5, where 1 is highest priority
            },
            ...
        ]
    """
    try:
        if _openai_client is None or not tweets:
            logger.error("OpenAI client not initialized or no tweets provided")
            return []

        logger.info(f"🧠 Kaia is looking at {len(tweets)} tweets to decide which to engage with...")

        # Format tweets for the prompt - FULL CONTENT, NO TRUNCATION
        tweets_list = ""
        for i, tweet in enumerate(tweets, 1):
            full_text = tweet['text']  # Complete tweet, even if 25K chars
            tweets_list += f"{i}. [@{tweet['author']}] {full_text}\n\n"

        # Format recent activity
        recent_activity = context.get('recent_activity', [])
        activity_text = ""
        if recent_activity:
            activity_text = "\n### Your Recent Activity:\n"
            for action in recent_activity[-5:]:
                activity_text += f"- {action['type']}: {action['description']}\n"
        else:
            activity_text = "\n### No recent activity in this session yet.\n"

        session_stats = f"""
### Session Statistics:
- Total tweets you've seen: {context.get('tweets_processed', 0)}
- Actions you've taken: {context.get('actions_taken', 0)}
"""

        prompt = f"""You are Kaia Carter. You're looking at your Twitter timeline with {len(tweets)} tweets.

{session_stats}
{activity_text}

## All Tweets Available:
{tweets_list}

## Your Task:
Decide which tweets (if any) you want to engage with. You don't need to engage with all of them - be selective like a real person.

Consider:
1. **Relevance**: Which tweets match your expertise (AI, blockchain, finance, marketing, physics, math, philosophy, movies)?
2. **Quality**: Which tweets can you add unique value to?
3. **Interest**: Which ones genuinely interest you?
4. **Balance**: Don't engage with too many at once - be strategic
5. **Variety**: Mix up your actions (reply, repost, quote, etc.)

You can:
- Engage with 0-{min(len(tweets), 3)} tweets (don't feel obligated to engage with all)
- Choose different actions for different tweets
- Prioritize the most interesting/valuable ones

## Response Format:
Return a JSON array of tweets to engage with (can be empty if nothing interests you):
[
  {{
    "tweet_number": 1-{len(tweets)},
    "action": "reply/repost/quote/original_tweet",
    "reasoning": "Why this tweet is worth engaging with",
    "confidence": 0.0-1.0,
    "priority": 1-5
  }}
]

If nothing is worth engaging with, return: []

Respond with JSON array only:"""

        response = _openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are Kaia Carter's brain doing batch tweet selection. Be selective - quality over quantity. Return valid JSON array only."
                },
                {"role": "user", "content": prompt}
            ]
        )

        decision_text = response.choices[0].message.content.strip()

        # Parse JSON response
        try:
            decisions = json.loads(decision_text)
            if not isinstance(decisions, list):
                logger.error("Decision is not a list")
                return []
        except json.JSONDecodeError:
            # Try to extract JSON array
            import re
            json_match = re.search(r'\[.*\]', decision_text, re.DOTALL)
            if json_match:
                decisions = json.loads(json_match.group())
            else:
                logger.error("Failed to parse batch decision JSON")
                return []

        # Map tweet numbers to actual tweet IDs
        selected_tweets = []
        for decision in decisions:
            tweet_num = decision.get('tweet_number', 0)
            if 1 <= tweet_num <= len(tweets):
                tweet = tweets[tweet_num - 1]
                selected_tweets.append({
                    'tweet_id': tweet['id'],
                    'tweet': tweet,
                    'action': decision.get('action', 'skip'),
                    'reasoning': decision.get('reasoning', 'No reason provided'),
                    'confidence': decision.get('confidence', 0.5),
                    'priority': decision.get('priority', 3)
                })

        logger.info(f"✅ Kaia selected {len(selected_tweets)}/{len(tweets)} tweets to engage with")
        for i, sel in enumerate(sorted(selected_tweets, key=lambda x: x['priority']), 1):
            logger.info(f"   {i}. {sel['action'].upper()} @{sel['tweet']['author']}: {sel['reasoning']}")

        return selected_tweets

    except Exception as e:
        logger.error(f"✗ Error in batch decision making: {e}")
        return []


def format_recent_activity(actions: List[Dict]) -> str:
    """
    Format recent actions for display in prompts.

    Args:
        actions: List of recent action dictionaries

    Returns:
        Formatted string
    """
    if not actions:
        return "No recent activity"

    formatted = []
    for action in actions[-5:]:  # Last 5 actions
        formatted.append(
            f"{action['type']}: {action.get('description', 'N/A')} "
            f"({action.get('time_ago', 'unknown time')} ago)"
        )

    return "\n".join(formatted)