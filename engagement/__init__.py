"""
Engagement module for Kaia Carter AI Agent

Autonomous decision-making and engagement actions.
"""

from .decision_maker import decide_action, decide_batch_engagement, set_openai_client as set_decision_openai
from .content_generator import (
    generate_quote_tweet_content,
    generate_original_tweet_content,
    generate_reply_content_enhanced,
    set_openai_client as set_content_openai
)
from .actions import (
    like_tweet,
    repost_tweet,
    quote_tweet,
    reply_to_tweet,
    post_original_tweet,
    set_twitter_client as set_actions_twitter
)
from .mentions import fetch_mentions

__all__ = [
    'decide_action',
    'decide_batch_engagement',
    'set_decision_openai',
    'generate_quote_tweet_content',
    'generate_original_tweet_content',
    'generate_reply_content_enhanced',
    'set_content_openai',
    'like_tweet',
    'repost_tweet',
    'quote_tweet',
    'reply_to_tweet',
    'post_original_tweet',
    'set_actions_twitter',
    'fetch_mentions'
]
