import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Twitter API Configuration
GAME_TWITTER_ACCESS_TOKEN = os.getenv("GAME_TWITTER_ACCESS_TOKEN")

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Database Configuration (NeonDB)
DATABASE_URL = os.getenv("DATABASE_URL")

# Embedding Configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))

# Memory Configuration
MEMORY_WINDOW_DAYS = int(os.getenv("MEMORY_WINDOW_DAYS", "30"))
MAX_SIMILAR_CONTEXT = int(os.getenv("MAX_SIMILAR_CONTEXT", "5"))
RESPONSE_SIMILARITY_THRESHOLD = float(os.getenv("RESPONSE_SIMILARITY_THRESHOLD", "0.85"))

# Agent Configuration
AGENT_NAME = os.getenv("AGENT_NAME", "Kaia Carter")
TARGET_ACCOUNTS = os.getenv("TARGET_ACCOUNTS", "").split(",")
MAX_TWEETS_PER_ACCOUNT = int(os.getenv("MAX_TWEETS_PER_ACCOUNT", "10"))
REPLY_PROBABILITY = float(os.getenv("REPLY_PROBABILITY", "0.7"))

# Validate required environment variables
def validate_config():
    """Validate that all required configuration is present."""
    if not GAME_TWITTER_ACCESS_TOKEN:
        raise ValueError("GAME_TWITTER_ACCESS_TOKEN is required in .env file")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required in .env file")
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is required in .env file")
    if not TARGET_ACCOUNTS or TARGET_ACCOUNTS == [""]:
        raise ValueError("TARGET_ACCOUNTS is required in .env file")
    print("✓ Configuration validated successfully")
