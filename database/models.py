"""
SQLAlchemy ORM models for Kaia Carter AI Agent

Maps database tables to Python classes with pgvector support.
"""

from datetime import datetime
from typing import Optional, List
from sqlalchemy import (
    BigInteger, Integer, String, Text, Boolean, Float,
    TIMESTAMP, JSON, ARRAY, ForeignKey, Index, CheckConstraint
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    """Base class for all models"""
    pass


# ============================================================================
# CORE TABLES: Tweet Tracking & Deduplication
# ============================================================================

class Tweet(Base):
    """Stores all tweets fetched from target accounts"""
    __tablename__ = 'tweets'

    tweet_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    author_username: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    author_user_id: Mapped[Optional[int]] = mapped_column(BigInteger)
    tweet_text: Mapped[str] = mapped_column(Text, nullable=False)
    conversation_id: Mapped[Optional[int]] = mapped_column(BigInteger, index=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, index=True)
    public_metrics: Mapped[Optional[dict]] = mapped_column(JSONB)
    fetched_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True
    )

    # Relationships
    agent_reply: Mapped[Optional["AgentReply"]] = relationship(
        "AgentReply",
        back_populates="tweet",
        uselist=False,
        cascade="all, delete-orphan"
    )
    embedding: Mapped[Optional["TweetEmbedding"]] = relationship(
        "TweetEmbedding",
        back_populates="tweet",
        uselist=False,
        cascade="all, delete-orphan"
    )
    conversations: Mapped[List["Conversation"]] = relationship(
        "Conversation",
        back_populates="tweet",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint('tweet_id > 0', name='tweet_id_positive'),
    )

    def __repr__(self):
        return f"<Tweet(id={self.tweet_id}, author=@{self.author_username})>"


class AgentReply(Base):
    """Tracks all replies Kaia has posted (deduplication)"""
    __tablename__ = 'agent_replies'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tweet_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('tweets.tweet_id', ondelete='CASCADE'),
        nullable=False,
        index=True
    )
    reply_tweet_id: Mapped[Optional[int]] = mapped_column(BigInteger, unique=True)
    reply_text: Mapped[str] = mapped_column(Text, nullable=False)
    model_used: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    analysis_result: Mapped[Optional[dict]] = mapped_column(JSONB)
    replied_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True
    )

    # Relationships
    tweet: Mapped["Tweet"] = relationship("Tweet", back_populates="agent_reply")

    __table_args__ = (
        CheckConstraint("length(reply_text) > 0", name='reply_text_not_empty'),
    )

    def __repr__(self):
        return f"<AgentReply(id={self.id}, tweet_id={self.tweet_id})>"


# ============================================================================
# CONVERSATION TRACKING
# ============================================================================

class Conversation(Base):
    """Full conversation thread tracking for context"""
    __tablename__ = 'conversations'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    tweet_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('tweets.tweet_id', ondelete='CASCADE'),
        nullable=False,
        index=True
    )
    parent_tweet_id: Mapped[Optional[int]] = mapped_column(BigInteger)
    depth: Mapped[int] = mapped_column(Integer, default=0)
    author_username: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    is_agent_reply: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False, index=True)

    # Relationships
    tweet: Mapped["Tweet"] = relationship("Tweet", back_populates="conversations")

    __table_args__ = (
        CheckConstraint('depth >= 0', name='depth_non_negative'),
    )

    def __repr__(self):
        return f"<Conversation(id={self.id}, conv_id={self.conversation_id}, depth={self.depth})>"


# ============================================================================
# VECTOR EMBEDDINGS: Semantic Search
# ============================================================================

class TweetEmbedding(Base):
    """Vector representations of tweets for similarity search"""
    __tablename__ = 'tweet_embeddings'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tweet_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('tweets.tweet_id', ondelete='CASCADE'),
        nullable=False,
        unique=True,
        index=True
    )
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(384))  # all-MiniLM-L6-v2
    embedding_model: Mapped[str] = mapped_column(String(100), default='all-MiniLM-L6-v2')
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow
    )

    # Relationships
    tweet: Mapped["Tweet"] = relationship("Tweet", back_populates="embedding")

    __table_args__ = (
        Index('idx_tweet_embeddings_vector', 'embedding', postgresql_using='hnsw',
              postgresql_with={'m': 16, 'ef_construction': 64},
              postgresql_ops={'embedding': 'vector_cosine_ops'}),
    )

    def __repr__(self):
        return f"<TweetEmbedding(id={self.id}, tweet_id={self.tweet_id})>"


# ============================================================================
# RESPONSE PATTERNS: Anti-Repetition
# ============================================================================

class ResponsePattern(Base):
    """Tracks response patterns to prevent repetition"""
    __tablename__ = 'response_patterns'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pattern_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    topic_category: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    usage_count: Mapped[int] = mapped_column(Integer, default=1)
    first_used: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow
    )
    last_used: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True
    )
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(384))

    __table_args__ = (
        CheckConstraint('usage_count > 0', name='usage_count_positive'),
        Index('idx_response_patterns_vector', 'embedding', postgresql_using='hnsw',
              postgresql_with={'m': 16, 'ef_construction': 64},
              postgresql_ops={'embedding': 'vector_cosine_ops'}),
    )

    def __repr__(self):
        return f"<ResponsePattern(id={self.id}, topic={self.topic_category}, count={self.usage_count})>"


# ============================================================================
# KNOWLEDGE BASE
# ============================================================================

class KnowledgeEntry(Base):
    """Knowledge base entries learned from interactions"""
    __tablename__ = 'knowledge_entries'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_category: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    key_insight: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[Optional[str]] = mapped_column(Text)
    source_tweet_ids: Mapped[Optional[List[int]]] = mapped_column(ARRAY(BigInteger))
    relevance_score: Mapped[float] = mapped_column(Float, default=1.0, index=True)
    times_referenced: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(384))
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    __table_args__ = (
        CheckConstraint('relevance_score >= 0.0 AND relevance_score <= 1.0',
                       name='relevance_score_valid'),
        CheckConstraint('times_referenced >= 0', name='times_referenced_non_negative'),
        Index('idx_knowledge_entries_vector', 'embedding', postgresql_using='hnsw',
              postgresql_with={'m': 16, 'ef_construction': 64},
              postgresql_ops={'embedding': 'vector_cosine_ops'}),
    )

    def __repr__(self):
        return f"<KnowledgeEntry(id={self.id}, topic={self.topic_category}, score={self.relevance_score:.2f})>"


# ============================================================================
# USER RELATIONSHIP TRACKING
# ============================================================================

class UserProfile(Base):
    """Information about users we interact with"""
    __tablename__ = 'user_profiles'

    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    username: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(255))
    bio: Mapped[Optional[str]] = mapped_column(Text)
    follower_count: Mapped[Optional[int]] = mapped_column(Integer)
    following_count: Mapped[Optional[int]] = mapped_column(Integer)
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    first_seen: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow
    )
    last_interaction: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP(timezone=True),
        index=True
    )

    # Relationships
    engagement: Mapped[Optional["UserEngagement"]] = relationship(
        "UserEngagement",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint('user_id > 0', name='user_id_positive'),
    )

    def __repr__(self):
        return f"<UserProfile(id={self.user_id}, username=@{self.username})>"


class UserEngagement(Base):
    """Relationship quality metrics per user"""
    __tablename__ = 'user_engagement'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('user_profiles.user_id', ondelete='CASCADE'),
        nullable=False,
        unique=True,
        index=True
    )
    total_tweets_seen: Mapped[int] = mapped_column(Integer, default=0)
    total_replies_sent: Mapped[int] = mapped_column(Integer, default=0)
    total_likes_received: Mapped[int] = mapped_column(Integer, default=0)
    total_retweets_received: Mapped[int] = mapped_column(Integer, default=0)
    avg_sentiment: Mapped[Optional[float]] = mapped_column(Float)
    primary_topics: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String(100)))
    engagement_score: Mapped[float] = mapped_column(Float, default=0.0, index=True)
    last_reply_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP(timezone=True),
        index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    # Relationships
    user: Mapped["UserProfile"] = relationship("UserProfile", back_populates="engagement")

    __table_args__ = (
        CheckConstraint('total_tweets_seen >= 0', name='total_tweets_seen_non_negative'),
        CheckConstraint('total_replies_sent >= 0', name='total_replies_sent_non_negative'),
        CheckConstraint('engagement_score >= 0.0', name='engagement_score_valid'),
    )

    def __repr__(self):
        return f"<UserEngagement(user_id={self.user_id}, score={self.engagement_score:.2f})>"


# ============================================================================
# ANALYTICS & METRICS
# ============================================================================

class InteractionMetric(Base):
    """Analytics on reply performance"""
    __tablename__ = 'interaction_metrics'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tweet_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey('tweets.tweet_id', ondelete='CASCADE'),
        nullable=False,
        index=True
    )
    reply_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey('agent_replies.id', ondelete='CASCADE'),
        index=True
    )
    engagement_type: Mapped[Optional[str]] = mapped_column(String(50))
    metrics: Mapped[Optional[dict]] = mapped_column(JSONB)
    measured_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True
    )

    def __repr__(self):
        return f"<InteractionMetric(id={self.id}, type={self.engagement_type})>"
