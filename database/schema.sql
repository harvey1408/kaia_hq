-- Kaia Carter AI Agent Database Schema
-- PostgreSQL with pgvector extension (NeonDB)
-- Embedding dimensions: 384 (sentence-transformers/all-MiniLM-L6-v2)

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- CORE TABLES: Tweet Tracking & Deduplication
-- ============================================================================

-- 1. Tweets: Store all tweets we've seen/analyzed
CREATE TABLE IF NOT EXISTS tweets (
    tweet_id BIGINT PRIMARY KEY,
    author_username VARCHAR(255) NOT NULL,
    author_user_id BIGINT,
    tweet_text TEXT NOT NULL,
    conversation_id BIGINT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    public_metrics JSONB,  -- likes, retweets, replies, impressions
    fetched_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT tweet_id_positive CHECK (tweet_id > 0)
);

CREATE INDEX IF NOT EXISTS idx_tweets_author_username ON tweets(author_username);
CREATE INDEX IF NOT EXISTS idx_tweets_conversation_id ON tweets(conversation_id);
CREATE INDEX IF NOT EXISTS idx_tweets_created_at ON tweets(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tweets_fetched_at ON tweets(fetched_at DESC);

-- 2. Agent Replies: Track all replies Kaia has posted
CREATE TABLE IF NOT EXISTS agent_replies (
    id SERIAL PRIMARY KEY,
    tweet_id BIGINT NOT NULL REFERENCES tweets(tweet_id) ON DELETE CASCADE,
    reply_tweet_id BIGINT UNIQUE,  -- Our reply's tweet ID from Twitter
    reply_text TEXT NOT NULL,
    model_used VARCHAR(100),
    analysis_result JSONB,  -- confidence, topic_category, primary_reason
    replied_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT reply_text_not_empty CHECK (length(reply_text) > 0)
);

CREATE INDEX IF NOT EXISTS idx_agent_replies_tweet_id ON agent_replies(tweet_id);
CREATE INDEX IF NOT EXISTS idx_agent_replies_replied_at ON agent_replies(replied_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_replies_model_used ON agent_replies(model_used);

-- ============================================================================
-- CONVERSATION TRACKING
-- ============================================================================

-- 3. Conversations: Full thread tracking for context
CREATE TABLE IF NOT EXISTS conversations (
    id SERIAL PRIMARY KEY,
    conversation_id BIGINT NOT NULL,
    tweet_id BIGINT NOT NULL REFERENCES tweets(tweet_id) ON DELETE CASCADE,
    parent_tweet_id BIGINT,
    depth INTEGER DEFAULT 0,  -- Thread depth (0 = root tweet)
    author_username VARCHAR(255) NOT NULL,
    is_agent_reply BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,

    CONSTRAINT depth_non_negative CHECK (depth >= 0)
);

CREATE INDEX IF NOT EXISTS idx_conversations_conversation_id ON conversations(conversation_id);
CREATE INDEX IF NOT EXISTS idx_conversations_tweet_id ON conversations(tweet_id);
CREATE INDEX IF NOT EXISTS idx_conversations_author_username ON conversations(author_username);
CREATE INDEX IF NOT EXISTS idx_conversations_created_at ON conversations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_conversations_is_agent_reply ON conversations(is_agent_reply);

-- ============================================================================
-- VECTOR EMBEDDINGS: Semantic Search with pgvector
-- ============================================================================

-- 4. Tweet Embeddings: Vector representations for similarity search
CREATE TABLE IF NOT EXISTS tweet_embeddings (
    id SERIAL PRIMARY KEY,
    tweet_id BIGINT NOT NULL REFERENCES tweets(tweet_id) ON DELETE CASCADE,
    embedding vector(384),  -- all-MiniLM-L6-v2 produces 384-dim vectors
    embedding_model VARCHAR(100) DEFAULT 'all-MiniLM-L6-v2',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT tweet_id_unique UNIQUE (tweet_id)
);

CREATE INDEX IF NOT EXISTS idx_tweet_embeddings_tweet_id ON tweet_embeddings(tweet_id);

-- HNSW index for fast similarity search (cosine distance)
CREATE INDEX IF NOT EXISTS idx_tweet_embeddings_vector
ON tweet_embeddings USING hnsw (embedding vector_cosine_ops);

-- ============================================================================
-- RESPONSE PATTERNS: Anti-Repetition System
-- ============================================================================

-- 5. Response Patterns: Prevent repetitive replies
CREATE TABLE IF NOT EXISTS response_patterns (
    id SERIAL PRIMARY KEY,
    pattern_hash VARCHAR(64) UNIQUE NOT NULL,  -- SHA256 hash of normalized response
    response_text TEXT NOT NULL,
    topic_category VARCHAR(100),  -- AI, Blockchain, Finance, Philosophy, Movies, Other
    usage_count INTEGER DEFAULT 1,
    first_used TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_used TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    embedding vector(384),

    CONSTRAINT usage_count_positive CHECK (usage_count > 0)
);

CREATE INDEX IF NOT EXISTS idx_response_patterns_pattern_hash ON response_patterns(pattern_hash);
CREATE INDEX IF NOT EXISTS idx_response_patterns_topic_category ON response_patterns(topic_category);
CREATE INDEX IF NOT EXISTS idx_response_patterns_last_used ON response_patterns(last_used DESC);

-- HNSW index for similarity search
CREATE INDEX IF NOT EXISTS idx_response_patterns_vector
ON response_patterns USING hnsw (embedding vector_cosine_ops);

-- ============================================================================
-- KNOWLEDGE BASE: Learning & Memory
-- ============================================================================

-- 6. Knowledge Entries: Learnings from interactions
CREATE TABLE IF NOT EXISTS knowledge_entries (
    id SERIAL PRIMARY KEY,
    topic_category VARCHAR(100),  -- AI, Blockchain, Finance, Philosophy, Movies
    key_insight TEXT NOT NULL,
    context TEXT,
    source_tweet_ids BIGINT[],  -- Array of source tweet IDs
    relevance_score FLOAT DEFAULT 1.0,
    times_referenced INTEGER DEFAULT 0,
    embedding vector(384),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT relevance_score_valid CHECK (relevance_score >= 0.0 AND relevance_score <= 1.0),
    CONSTRAINT times_referenced_non_negative CHECK (times_referenced >= 0)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_entries_topic_category ON knowledge_entries(topic_category);
CREATE INDEX IF NOT EXISTS idx_knowledge_entries_relevance_score ON knowledge_entries(relevance_score DESC);
CREATE INDEX IF NOT EXISTS idx_knowledge_entries_created_at ON knowledge_entries(created_at DESC);

-- HNSW index for similarity search
CREATE INDEX IF NOT EXISTS idx_knowledge_entries_vector
ON knowledge_entries USING hnsw (embedding vector_cosine_ops);

-- ============================================================================
-- USER RELATIONSHIP TRACKING
-- ============================================================================

-- 7. User Profiles: Information about users we interact with
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id BIGINT PRIMARY KEY,
    username VARCHAR(255) UNIQUE NOT NULL,
    display_name VARCHAR(255),
    bio TEXT,
    follower_count INTEGER,
    following_count INTEGER,
    verified BOOLEAN DEFAULT FALSE,
    first_seen TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_interaction TIMESTAMP WITH TIME ZONE,

    CONSTRAINT user_id_positive CHECK (user_id > 0)
);

CREATE INDEX IF NOT EXISTS idx_user_profiles_username ON user_profiles(username);
CREATE INDEX IF NOT EXISTS idx_user_profiles_last_interaction ON user_profiles(last_interaction DESC);

-- 8. User Engagement: Track relationship quality over time
CREATE TABLE IF NOT EXISTS user_engagement (
    id SERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES user_profiles(user_id) ON DELETE CASCADE,
    total_tweets_seen INTEGER DEFAULT 0,
    total_replies_sent INTEGER DEFAULT 0,
    total_likes_received INTEGER DEFAULT 0,
    total_retweets_received INTEGER DEFAULT 0,
    avg_sentiment FLOAT,  -- Average sentiment of interactions
    primary_topics VARCHAR(100)[],  -- Topics user engages with most
    engagement_score FLOAT DEFAULT 0.0,  -- Calculated engagement quality
    last_reply_at TIMESTAMP WITH TIME ZONE,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT user_id_unique UNIQUE (user_id),
    CONSTRAINT total_tweets_seen_non_negative CHECK (total_tweets_seen >= 0),
    CONSTRAINT total_replies_sent_non_negative CHECK (total_replies_sent >= 0),
    CONSTRAINT engagement_score_valid CHECK (engagement_score >= 0.0)
);

CREATE INDEX IF NOT EXISTS idx_user_engagement_user_id ON user_engagement(user_id);
CREATE INDEX IF NOT EXISTS idx_user_engagement_engagement_score ON user_engagement(engagement_score DESC);
CREATE INDEX IF NOT EXISTS idx_user_engagement_last_reply_at ON user_engagement(last_reply_at DESC);

-- ============================================================================
-- ANALYTICS & METRICS
-- ============================================================================

-- 9. Interaction Metrics: Track performance of replies
CREATE TABLE IF NOT EXISTS interaction_metrics (
    id SERIAL PRIMARY KEY,
    tweet_id BIGINT NOT NULL REFERENCES tweets(tweet_id) ON DELETE CASCADE,
    reply_id INTEGER REFERENCES agent_replies(id) ON DELETE CASCADE,
    engagement_type VARCHAR(50),  -- reply, like, retweet, quote
    metrics JSONB,  -- Flexible metrics storage
    measured_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_interaction_metrics_tweet_id ON interaction_metrics(tweet_id);
CREATE INDEX IF NOT EXISTS idx_interaction_metrics_reply_id ON interaction_metrics(reply_id);
CREATE INDEX IF NOT EXISTS idx_interaction_metrics_measured_at ON interaction_metrics(measured_at DESC);

-- ============================================================================
-- HELPER FUNCTIONS
-- ============================================================================

-- Function to calculate cosine similarity (helper for queries)
CREATE OR REPLACE FUNCTION cosine_similarity(a vector, b vector)
RETURNS float AS $$
    SELECT 1 - (a <=> b);
$$ LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE;

-- Function to clean old data (maintain 30-day window)
CREATE OR REPLACE FUNCTION cleanup_old_data(days_to_keep INTEGER DEFAULT 30)
RETURNS void AS $$
BEGIN
    -- Delete old tweets and cascade to related tables
    DELETE FROM tweets
    WHERE created_at < NOW() - INTERVAL '1 day' * days_to_keep;

    -- Clean up orphaned knowledge entries
    UPDATE knowledge_entries
    SET relevance_score = relevance_score * 0.9
    WHERE updated_at < NOW() - INTERVAL '1 day' * days_to_keep;

    RAISE NOTICE 'Cleaned up data older than % days', days_to_keep;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- COMMENTS FOR DOCUMENTATION
-- ============================================================================

COMMENT ON TABLE tweets IS 'Stores all tweets fetched from target accounts';
COMMENT ON TABLE agent_replies IS 'Tracks all replies Kaia has posted (deduplication)';
COMMENT ON TABLE conversations IS 'Full conversation thread tracking for context';
COMMENT ON TABLE tweet_embeddings IS 'Vector embeddings of tweets for semantic search (384-dim)';
COMMENT ON TABLE response_patterns IS 'Tracks response patterns to prevent repetition';
COMMENT ON TABLE knowledge_entries IS 'Knowledge base built from interactions';
COMMENT ON TABLE user_profiles IS 'Information about users we interact with';
COMMENT ON TABLE user_engagement IS 'Relationship quality metrics per user';
COMMENT ON TABLE interaction_metrics IS 'Analytics on reply performance';

-- ============================================================================
-- INITIAL SETUP COMPLETE
-- ============================================================================

-- Verify pgvector extension
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
        RAISE EXCEPTION 'pgvector extension is not installed. Please install it first.';
    END IF;
    RAISE NOTICE 'pgvector extension is installed and ready';
END $$;
