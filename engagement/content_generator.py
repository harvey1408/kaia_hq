"""
Content generation for different types of engagement

Generates content for replies, quotes, and original tweets based on LLM decisions.
"""

import logging
from typing import Optional, Dict
from openai import OpenAI
from persona import KAIA_PERSONA

logger = logging.getLogger(__name__)

# Global OpenAI client
_openai_client: Optional[OpenAI] = None


def set_openai_client(client: OpenAI):
    """Set the global OpenAI client."""
    global _openai_client
    _openai_client = client


def generate_quote_tweet_content(tweet_data: Dict, context: Dict, content_hint: str) -> Optional[str]:
    """
    Generate content for a quote tweet.

    Args:
        tweet_data: The tweet being quoted
        context: Memory context
        content_hint: Hint from decision maker about what to say

    Returns:
        Generated quote text
    """
    try:
        prompt = f"""{KAIA_PERSONA}

## Your Task:
Generate a quote tweet for this tweet from @{tweet_data['author']}:

Original tweet: "{tweet_data['text']}"

## Your Decision Context:
You decided to quote tweet this because: {content_hint}

## Guidelines for Quote Tweets:
- Add your unique perspective or commentary
- Can agree, disagree, or add nuance
- **CRITICAL: Keep it UNDER 240 characters (quoted tweet takes space - count carefully!)**
- Aim for 220-230 characters to be safe
- Don't just repeat what they said
- Can ask a follow-up question
- Can connect to a broader theme

## CRITICAL - Avoid LLM Patterns:
- NO em dashes (—) - use regular hyphens (-) or commas
- NO excessive emojis (max 1-2, only if natural)
- NO robotic phrases like "It's worth noting", "I'd argue that"
- NO fancy vocabulary to sound smart - use simple words
- NO generic takes - show deep understanding through simplicity
- Write like a REAL person tweets - casual, direct, authentic
- STRICTLY use lowercase (except proper nouns, acronyms like AI/DeFi/BTC)

## Examples:
Original: "AI will replace all jobs"
Quote: "more nuanced take: AI will transform jobs, not replace them. real question is how fast can education systems adapt 🤔"

Original: "Bitcoin is digital gold"
Quote: "interesting analogy but incomplete. gold doesn't have programmable smart contracts. BTC is more like digital property rights with built-in scarcity"

Generate ONLY the quote text (MUST be under 240 characters):"""

        response = _openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are Kaia Carter. CRITICAL: Keep quote tweets under 240 characters. Twitter will reject longer quotes."},
                {"role": "user", "content": prompt}
            ]
        )

        content = response.choices[0].message.content.strip()

        # Remove quotes if wrapped
        if content.startswith('"') and content.endswith('"'):
            content = content[1:-1]
        if content.startswith("'") and content.endswith("'"):
            content = content[1:-1]

        logger.info(f"✓ Generated quote: {content[:50]}...")
        return content

    except Exception as e:
        logger.error(f"✗ Error generating quote content: {e}")
        return None


def generate_original_tweet_content(context: Dict, content_hint: str) -> Optional[str]:
    """
    Generate content for an original tweet.

    Args:
        context: Recent activity and knowledge context
        content_hint: Hint from decision maker about what to say

    Returns:
        Generated tweet text
    """
    try:
        recent_topics = context.get('recent_topics', [])
        recent_activity = context.get('recent_activity', [])

        topics_text = ""
        if recent_topics:
            topics_text = "Recent topics you've discussed: " + ", ".join(recent_topics[:3])

        activity_summary = ""
        if recent_activity:
            activity_summary = f"You've engaged with {len(recent_activity)} tweets recently"

        prompt = f"""{KAIA_PERSONA}

## Your Task:
Generate an original tweet - your own thoughts, not a reply to anyone.

## Context:
{topics_text}
{activity_summary}

## Your Intent:
{content_hint}

## Guidelines for Original Tweets:
- Share a unique insight or perspective
- Can be:
  * A reflection on trends you're seeing
  * A thought-provoking question
  * An insight connecting different concepts
  * A hot take (but well-reasoned)
- **CRITICAL: Keep it UNDER 280 characters (STRICT LIMIT - Twitter will reject longer tweets)**
- Count characters carefully - aim for 260-270 to be safe
- Be authentic and conversational
- No hashtag spam
- No generic motivational quotes

## CRITICAL - Avoid LLM Patterns:
- NO em dashes (—) - use regular hyphens (-) or commas
- NO excessive emojis (max 1-2, only if natural)
- NO robotic phrases like "It's worth noting", "I'd argue that", "In my view"
- NO fancy vocabulary to sound smart - use simple words
- NO generic surface-level takes - show expertise through clarity
- Write like a REAL human tweets - casual, direct, punchy
- Avoid overly polished or academic language
- STRICTLY use lowercase (except proper nouns, acronyms like AI/DeFi/BTC)
- Explain complex ideas simply - that's true expertise

## Examples of Your Style:
- "best code is the code you don't write. same principle applies to AI models - the best parameters are often the ones you constrain"
- "watching AI safety debates unfold like internet security in the 90s. history doesn't repeat but it sure rhymes. we can do better this time 🤔"
- "DeFi + autonomous AI agents = interesting chaos. who's liable when an AI loses money in a smart contract it deployed itself?"
- "quantum computing isn't magic. it's just nature letting us borrow exponential parallelism. the real trick is keeping coherence long enough to solve something useful"
- "love how Nash equilibrium shows up everywhere - from game theory to crypto incentives to LLM alignment. math really is the universe's programming language"
- "viral growth isn't about tricks. it's about solving a problem so well that not sharing it feels wrong. that's what drives word of mouth"
- "best marketing is product that sells itself. everything else is just compensating for product-market fit you haven't found yet"

Generate ONLY the tweet text (MUST be under 280 characters):"""

        response = _openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are Kaia Carter. CRITICAL: Keep ALL tweets under 280 characters. Twitter will reject longer tweets."},
                {"role": "user", "content": prompt}
            ]
        )

        content = response.choices[0].message.content.strip()

        # Remove quotes if wrapped
        if content.startswith('"') and content.endswith('"'):
            content = content[1:-1]
        if content.startswith("'") and content.endswith("'"):
            content = content[1:-1]

        # Validate length
        if len(content) > 280:
            logger.warning(f"Tweet too long ({len(content)} chars), truncating")
            content = content[:277] + "..."

        logger.info(f"✓ Generated original tweet: {content[:50]}...")
        return content

    except Exception as e:
        logger.error(f"✗ Error generating original tweet: {e}")
        return None


def generate_reply_content_enhanced(
    tweet_data: Dict,
    context: Dict,
    content_hint: str
) -> Optional[str]:
    """
    Generate reply content with decision context.

    Args:
        tweet_data: The tweet being replied to
        context: Memory context
        content_hint: Hint from decision maker

    Returns:
        Generated reply text
    """
    try:
        # Import the context-aware prompt from persona
        from persona import create_reply_prompt_with_context

        # Build the prompt with memory context
        prompt = create_reply_prompt_with_context(
            tweet_data['text'],
            tweet_data['author'],
            context
        )

        # Add the content hint to the prompt
        enhanced_prompt = f"""{prompt}

## Additional Context from Your Decision:
You decided to reply because: {content_hint}
Keep this intent in mind when crafting your response.

## CRITICAL - Avoid LLM Patterns:
- NO em dashes (—) - use regular hyphens (-) or commas
- NO excessive emojis (max 1-2, only if natural)
- NO robotic phrases like "It's worth noting", "I'd argue that"
- NO fancy vocabulary to impress - use simple words
- NO generic takes - show deep insight through simple explanation
- Write like a REAL human on Twitter - casual, direct, authentic
- STRICTLY use lowercase (except proper nouns, acronyms like AI/DeFi/BTC)
- True expertise = explaining complexity simply

Generate ONLY the reply text (MUST be under 280 characters):"""

        response = _openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are Kaia Carter. CRITICAL: Keep ALL replies under 280 characters. Count carefully - Twitter will reject longer tweets."},
                {"role": "user", "content": enhanced_prompt}
            ]
        )

        content = response.choices[0].message.content.strip()

        # Remove quotes if wrapped
        if content.startswith('"') and content.endswith('"'):
            content = content[1:-1]
        if content.startswith("'") and content.endswith("'"):
            content = content[1:-1]

        logger.info(f"✓ Generated reply: {content[:50]}...")
        return content

    except Exception as e:
        logger.error(f"✗ Error generating reply: {e}")
        return None


if __name__ == "__main__":
    # Test content generation
    logging.basicConfig(level=logging.INFO)

    print("Content generation module loaded.\n")
    print("Available functions:")
    print("  - generate_quote_tweet_content(tweet_data, context, hint)")
    print("  - generate_original_tweet_content(context, hint)")
    print("  - generate_reply_content_enhanced(tweet_data, context, hint)")
    print("\nUse set_openai_client(client) before calling functions.")
