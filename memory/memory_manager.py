"""
Memory Manager for Kaia Carter AI Agent

Centralizes all memory operations: context retrieval, deduplication, knowledge storage.
"""

import hashlib
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy import select, func, text
from sqlalchemy.orm import Session

from database.connection import get_db_session
from database.models import (
    Tweet, AgentReply, TweetEmbedding, ResponsePattern,
    UserProfile, UserEngagement, Conversation, KnowledgeEntry
)
from memory.embeddings import generate_embedding, cosine_similarity
from memory.deduplication import has_replied_to_tweet, store_tweet, store_reply

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Centralized memory management for the AI agent.

    Handles:
    - Context retrieval (RAG)
    - Deduplication
    - Knowledge storage
    - Response diversity
    - User relationship tracking
    """

    def __init__(self, memory_window_days: int = 30):
        """
        Initialize Memory Manager.

        Args:
            memory_window_days: How many days of history to consider (default: 30)
        """
        self.memory_window_days = memory_window_days
        logger.info(f"Memory Manager initialized (window: {memory_window_days} days)")

    # ============================================================================
    # DEDUPLICATION
    # ============================================================================

    def has_replied(self, tweet_id: int) -> bool:
        """
        Check if we've already replied to this tweet.

        Args:
            tweet_id: Tweet ID to check

        Returns:
            bool: True if already replied
        """
        return has_replied_to_tweet(tweet_id)

    # ============================================================================
    # CONTEXT RETRIEVAL (RAG)
    # ============================================================================

    def get_user_context(self, username: str, limit: int = 10) -> List[Dict]:
        """
        Retrieve past interactions with a specific user.

        Args:
            username: Twitter username (without @)
            limit: Maximum number of interactions to return

        Returns:
            List of dicts with tweet text, reply text, and metadata
        """
        try:
            session = get_db_session()

            try:
                cutoff_date = datetime.utcnow() - timedelta(days=self.memory_window_days)

                # Get past interactions
                result = session.execute(
                    select(Tweet, AgentReply)
                    .join(AgentReply, Tweet.tweet_id == AgentReply.tweet_id)
                    .where(Tweet.author_username == username)
                    .where(AgentReply.replied_at >= cutoff_date)
                    .order_by(AgentReply.replied_at.desc())
                    .limit(limit)
                )

                interactions = []
                for tweet, reply in result:
                    interactions.append({
                        'tweet_text': tweet.tweet_text,
                        'reply_text': reply.reply_text,
                        'replied_at': reply.replied_at,
                        'topic_category': reply.analysis_result.get('topic_category') if reply.analysis_result else None
                    })

                logger.info(f"Retrieved {len(interactions)} past interactions with @{username}")

                return interactions

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error retrieving user context: {e}")
            return []

    def get_similar_conversations(
        self,
        tweet_text: str,
        limit: int = 5,
        similarity_threshold: float = 0.5
    ) -> List[Dict]:
        """
        RAG: Retrieve semantically similar past conversations.

        Args:
            tweet_text: Current tweet text
            limit: Maximum number of similar tweets to return
            similarity_threshold: Minimum cosine similarity (0.0-1.0)

        Returns:
            List of similar conversations with context
        """
        try:
            # Generate embedding for current tweet
            query_embedding = generate_embedding(tweet_text)

            session = get_db_session()

            try:
                cutoff_date = datetime.utcnow() - timedelta(days=self.memory_window_days)

                # Vector similarity search using pgvector
                query = text("""
                    SELECT
                        t.tweet_id,
                        t.tweet_text,
                        t.author_username,
                        ar.reply_text,
                        1 - (te.embedding <=> CAST(:embedding AS vector)) AS similarity,
                        ar.replied_at
                    FROM tweet_embeddings te
                    JOIN tweets t ON te.tweet_id = t.tweet_id
                    LEFT JOIN agent_replies ar ON t.tweet_id = ar.tweet_id
                    WHERE t.created_at >= :cutoff_date
                      AND 1 - (te.embedding <=> CAST(:embedding AS vector)) >= :threshold
                    ORDER BY te.embedding <=> CAST(:embedding AS vector)
                    LIMIT :limit;
                """)

                result = session.execute(
                    query,
                    {
                        'embedding': query_embedding,
                        'cutoff_date': cutoff_date,
                        'threshold': similarity_threshold,
                        'limit': limit
                    }
                )

                similar = []
                for row in result:
                    similar.append({
                        'tweet_id': row[0],
                        'tweet_text': row[1],
                        'author_username': row[2],
                        'reply_text': row[3],
                        'similarity': float(row[4]),
                        'replied_at': row[5]
                    })

                logger.info(f"Found {len(similar)} similar conversations")

                return similar

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error retrieving similar conversations: {e}")
            return []

    def get_thread_context(self, conversation_id: Optional[int]) -> List[Dict]:
        """
        Retrieve conversation thread for context continuity.

        Args:
            conversation_id: Twitter conversation ID

        Returns:
            List of tweets in the conversation thread
        """
        if not conversation_id:
            return []

        try:
            session = get_db_session()

            try:
                result = session.execute(
                    select(Conversation, Tweet)
                    .join(Tweet, Conversation.tweet_id == Tweet.tweet_id)
                    .where(Conversation.conversation_id == conversation_id)
                    .order_by(Conversation.depth, Tweet.created_at)
                )

                thread = []
                for conv, tweet in result:
                    thread.append({
                        'tweet_text': tweet.tweet_text,
                        'author_username': tweet.author_username,
                        'is_agent_reply': conv.is_agent_reply,
                        'depth': conv.depth,
                        'created_at': tweet.created_at
                    })

                logger.info(f"Retrieved conversation thread with {len(thread)} tweets")

                return thread

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error retrieving thread context: {e}")
            return []

    # ============================================================================
    # RESPONSE DIVERSITY (Anti-Repetition)
    # ============================================================================

    def check_response_diversity(
        self,
        proposed_reply: str,
        topic_category: str,
        similarity_threshold: float = 0.85
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if proposed reply is too similar to recent responses.

        Args:
            proposed_reply: The reply we're about to post
            topic_category: Topic category (AI, Blockchain, etc.)
            similarity_threshold: Maximum allowed similarity

        Returns:
            Tuple of (is_unique, similar_response_text)
        """
        try:
            reply_embedding = generate_embedding(proposed_reply)

            session = get_db_session()

            try:
                cutoff_date = datetime.utcnow() - timedelta(days=7)  # Check last 7 days

                # Vector similarity search
                query = text("""
                    SELECT
                        response_text,
                        1 - (embedding <=> CAST(:embedding AS vector)) AS similarity,
                        usage_count,
                        last_used
                    FROM response_patterns
                    WHERE topic_category = :topic
                      AND last_used >= :cutoff_date
                    ORDER BY embedding <=> CAST(:embedding AS vector)
                    LIMIT 3;
                """)

                result = session.execute(
                    query,
                    {
                        'embedding': reply_embedding,
                        'topic': topic_category,
                        'cutoff_date': cutoff_date
                    }
                )

                for row in result:
                    response_text = row[0]
                    similarity = float(row[1])

                    if similarity >= similarity_threshold:
                        logger.warning(
                            f"Reply too similar (sim={similarity:.2f}) to recent response: "
                            f"{response_text[:50]}..."
                        )
                        return False, response_text

                logger.info("✓ Reply passes diversity check")
                return True, None

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error checking response diversity: {e}")
            return True, None  # Allow reply if check fails

    # ============================================================================
    # STORAGE
    # ============================================================================

    def store_interaction(
        self,
        tweet_data: Dict,
        reply_data: Dict,
        analysis_result: Dict
    ) -> bool:
        """
        Store complete interaction (tweet + reply + embeddings).

        Args:
            tweet_data: Tweet information
            reply_data: Reply information
            analysis_result: Analysis decision

        Returns:
            bool: True if successful
        """
        try:
            session = get_db_session()

            try:
                # 1. Store tweet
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

                # 2. Store reply
                reply = AgentReply(
                    tweet_id=tweet_data['id'],
                    reply_tweet_id=reply_data.get('reply_tweet_id'),
                    reply_text=reply_data['text'],
                    model_used=reply_data.get('model_used', 'gpt-5-mini'),
                    analysis_result=analysis_result,
                    replied_at=datetime.utcnow()
                )
                session.add(reply)

                # 3. Generate and store tweet embedding
                tweet_embedding_vec = generate_embedding(tweet_data['text'])
                tweet_embedding = TweetEmbedding(
                    tweet_id=tweet_data['id'],
                    embedding=tweet_embedding_vec,
                    embedding_model='all-MiniLM-L6-v2',
                    created_at=datetime.utcnow()
                )
                session.add(tweet_embedding)

                # 4. Store response pattern
                reply_embedding_vec = generate_embedding(reply_data['text'])
                reply_hash = hashlib.sha256(reply_data['text'].encode()).hexdigest()

                # Check if pattern exists
                existing_pattern = session.execute(
                    select(ResponsePattern).where(ResponsePattern.pattern_hash == reply_hash)
                ).scalar_one_or_none()

                if existing_pattern:
                    # Update usage count
                    existing_pattern.usage_count += 1
                    existing_pattern.last_used = datetime.utcnow()
                else:
                    # Create new pattern
                    response_pattern = ResponsePattern(
                        pattern_hash=reply_hash,
                        response_text=reply_data['text'],
                        topic_category=analysis_result.get('topic_category'),
                        usage_count=1,
                        first_used=datetime.utcnow(),
                        last_used=datetime.utcnow(),
                        embedding=reply_embedding_vec
                    )
                    session.add(response_pattern)

                session.commit()

                logger.info(f"✓ Stored interaction for tweet {tweet_data['id']}")

                return True

            except Exception as e:
                session.rollback()
                logger.error(f"✗ Failed to store interaction: {e}")
                return False

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error in store_interaction: {e}")
            return False

    def store_original_tweet(
        self,
        tweet_id: int,
        tweet_text: str,
        topic: Optional[str] = None
    ) -> bool:
        """
        Store Kaia's original tweet (not a reply).

        Args:
            tweet_id: ID of the posted tweet
            tweet_text: Text of the tweet
            topic: Optional topic/category

        Returns:
            bool: True if successful
        """
        try:
            session = get_db_session()

            try:
                from datetime import timezone
                now = datetime.now(timezone.utc)

                # Store as a tweet with Kaia as author
                tweet = Tweet(
                    tweet_id=tweet_id,
                    author_username="Kaia_HQ",  # Kaia's username
                    author_user_id=None,  # Can be filled if we know it
                    tweet_text=tweet_text,
                    conversation_id=tweet_id,  # Original tweets start their own conversation
                    created_at=now,
                    public_metrics=None,
                    fetched_at=now
                )
                session.add(tweet)

                # Generate and store embedding
                tweet_embedding_vec = generate_embedding(tweet_text)
                tweet_embedding = TweetEmbedding(
                    tweet_id=tweet_id,
                    embedding=tweet_embedding_vec,
                    created_at=now
                )
                session.add(tweet_embedding)

                # Also store as an "AgentReply" to track it's Kaia's content
                # This helps with retrieving Kaia's recent activity
                agent_post = AgentReply(
                    tweet_id=tweet_id,  # Original tweet ID
                    reply_tweet_id=tweet_id,  # Same as tweet_id for original posts
                    reply_text=tweet_text,
                    model_used='gpt-4o-mini',
                    analysis_result={'topic_category': topic or 'Original', 'is_original': True},
                    replied_at=now
                )
                session.add(agent_post)

                session.commit()
                logger.info(f"✓ Stored original tweet {tweet_id} in database")
                return True

            except Exception as e:
                session.rollback()
                logger.error(f"✗ Failed to store original tweet: {e}")
                return False

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error in store_original_tweet: {e}")
            return False

    # ============================================================================
    # RETRIEVAL: Recent Activity
    # ============================================================================

    def get_recent_replies(self, limit: int = 10) -> List[Dict]:
        """
        Get recent replies Kaia has posted.

        Args:
            limit: Maximum number of replies to return

        Returns:
            List of recent reply dictionaries
        """
        try:
            session = get_db_session()

            try:
                result = session.execute(
                    select(AgentReply, Tweet)
                    .join(Tweet, AgentReply.tweet_id == Tweet.tweet_id)
                    .order_by(AgentReply.replied_at.desc())
                    .limit(limit)
                )

                replies = []
                for agent_reply, tweet in result:
                    replies.append({
                        'reply_text': agent_reply.reply_text,
                        'tweet_text': tweet.tweet_text,
                        'author': tweet.author_username,
                        'replied_at': agent_reply.replied_at,
                        'analysis_result': agent_reply.analysis_result
                    })

                logger.info(f"Retrieved {len(replies)} recent replies")
                return replies

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error retrieving recent replies: {e}")
            return []

    # ============================================================================
    # CONTEXT BUILDERS
    # ============================================================================

    def build_context_for_analysis(self, tweet_text: str, author: str) -> Dict:
        """
        Build comprehensive context for tweet analysis.

        Args:
            tweet_text: Tweet text to analyze
            author: Tweet author username

        Returns:
            Dict with context information
        """
        return {
            'user_history': self.get_user_context(author, limit=5),
            'similar_conversations': self.get_similar_conversations(tweet_text, limit=3)
        }

    def build_context_for_reply(self, tweet_data: Dict) -> Dict:
        """
        Build comprehensive context for reply generation.

        Args:
            tweet_data: Tweet information

        Returns:
            Dict with context information for reply generation
        """
        return {
            'user_history': self.get_user_context(tweet_data['author'], limit=5),
            'similar_conversations': self.get_similar_conversations(tweet_data['text'], limit=5),
            'thread_context': self.get_thread_context(tweet_data.get('conversation_id'))
        }

    # ============================================================================
    # STATISTICS
    # ============================================================================

    def get_memory_stats(self) -> Dict:
        """
        Get statistics about the memory system.

        Returns:
            Dict with memory statistics
        """
        try:
            session = get_db_session()

            try:
                cutoff_date = datetime.utcnow() - timedelta(days=self.memory_window_days)

                stats = {}

                # Total tweets
                stats['total_tweets'] = session.execute(
                    select(func.count(Tweet.tweet_id))
                ).scalar()

                # Tweets in window
                stats['tweets_in_window'] = session.execute(
                    select(func.count(Tweet.tweet_id))
                    .where(Tweet.created_at >= cutoff_date)
                ).scalar()

                # Total replies
                stats['total_replies'] = session.execute(
                    select(func.count(AgentReply.id))
                ).scalar()

                # Replies in window
                stats['replies_in_window'] = session.execute(
                    select(func.count(AgentReply.id))
                    .where(AgentReply.replied_at >= cutoff_date)
                ).scalar()

                # Response patterns
                stats['response_patterns'] = session.execute(
                    select(func.count(ResponsePattern.id))
                ).scalar()

                # Users tracked
                stats['users_tracked'] = session.execute(
                    select(func.count(UserProfile.user_id))
                ).scalar()

                return stats

            finally:
                session.close()

        except Exception as e:
            logger.error(f"✗ Error getting memory stats: {e}")
            return {}


if __name__ == "__main__":
    # Test memory manager
    logging.basicConfig(level=logging.INFO)

    print("Testing Memory Manager...\n")

    memory = MemoryManager(memory_window_days=30)

    # Get stats
    stats = memory.get_memory_stats()
    print("Memory Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n✓ Memory Manager tests complete")
