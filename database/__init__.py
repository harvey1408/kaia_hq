"""
Database module for Kaia Carter AI Agent

Handles PostgreSQL/NeonDB connections, models, and schema management.
"""

from .connection import get_db_engine, get_db_session
from .models import (
    Tweet,
    AgentReply,
    Conversation,
    UserProfile,
    UserEngagement,
    TweetEmbedding,
    ResponsePattern,
    KnowledgeEntry
)

__all__ = [
    'get_db_engine',
    'get_db_session',
    'Tweet',
    'AgentReply',
    'Conversation',
    'UserProfile',
    'UserEngagement',
    'TweetEmbedding',
    'ResponsePattern',
    'KnowledgeEntry'
]
