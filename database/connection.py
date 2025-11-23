"""
Database connection management for NeonDB (PostgreSQL)

Handles connection pooling, SSL configuration, and session management.
"""

import os
from typing import Optional
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import NullPool
import logging

logger = logging.getLogger(__name__)

# Global engine and session factory
_engine = None
_SessionFactory = None


def get_database_url() -> str:
    """
    Get database URL from environment with proper SSL configuration for NeonDB.

    Returns:
        str: Database connection URL

    Raises:
        ValueError: If DATABASE_URL is not set
    """
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL environment variable is not set. "
            "Please add it to your .env file."
        )

    # NeonDB requires SSL connection
    if 'neon.tech' in database_url and 'sslmode' not in database_url:
        # Add SSL mode if connecting to Neon and not already specified
        separator = '&' if '?' in database_url else '?'
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


def get_db_engine(echo: bool = False):
    """
    Get or create the global SQLAlchemy engine.

    Args:
        echo: If True, log all SQL statements (useful for debugging)

    Returns:
        sqlalchemy.Engine: Database engine
    """
    global _engine

    if _engine is None:
        database_url = get_database_url()

        # Configure engine for NeonDB serverless
        _engine = create_engine(
            database_url,
            echo=echo,
            pool_size=5,  # Small pool for serverless
            max_overflow=2,  # Limited overflow
            pool_pre_ping=True,  # Verify connections before using
            pool_recycle=300,  # Recycle connections every 5 minutes
            connect_args={
                "connect_timeout": 10,  # 10 second timeout
                # Note: statement_timeout not supported by NeonDB pooler
            }
        )

        logger.info("Database engine created successfully")

    return _engine


def get_session_factory():
    """
    Get or create the global session factory.

    Returns:
        sessionmaker: SQLAlchemy session factory
    """
    global _SessionFactory

    if _SessionFactory is None:
        engine = get_db_engine()
        _SessionFactory = sessionmaker(
            bind=engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False
        )
        logger.info("Session factory created successfully")

    return _SessionFactory


def get_db_session() -> Session:
    """
    Create a new database session.

    Usage:
        session = get_db_session()
        try:
            # Do database operations
            session.commit()
        except Exception as e:
            session.rollback()
            raise
        finally:
            session.close()

    Returns:
        Session: SQLAlchemy session
    """
    SessionFactory = get_session_factory()
    return SessionFactory()


def test_connection() -> bool:
    """
    Test database connection and pgvector extension.

    Returns:
        bool: True if connection successful and pgvector is available

    Raises:
        Exception: If connection fails or pgvector is not installed
    """
    try:
        engine = get_db_engine()

        with engine.connect() as conn:
            # Test basic connection
            result = conn.execute(text("SELECT 1"))
            assert result.scalar() == 1
            logger.info("✓ Database connection successful")

            # Check pgvector extension
            result = conn.execute(text(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            ))
            has_pgvector = result.scalar()

            if not has_pgvector:
                raise Exception(
                    "pgvector extension is not installed. "
                    "Please install it on your NeonDB database."
                )

            logger.info("✓ pgvector extension is available")

            # Test vector operations
            result = conn.execute(text(
                "SELECT '[1,2,3]'::vector <=> '[4,5,6]'::vector AS distance"
            ))
            distance = result.scalar()
            logger.info(f"✓ Vector operations working (test distance: {distance:.4f})")

            return True

    except Exception as e:
        logger.error(f"✗ Database connection test failed: {e}")
        raise


def close_connection():
    """
    Close all database connections and dispose of the engine.
    Useful for cleanup and testing.
    """
    global _engine, _SessionFactory

    if _engine is not None:
        _engine.dispose()
        _engine = None
        logger.info("Database engine disposed")

    _SessionFactory = None
    logger.info("Session factory cleared")


class DatabaseSession:
    """
    Context manager for database sessions.

    Usage:
        with DatabaseSession() as session:
            # Do database operations
            session.add(some_object)
            # Automatically commits on success, rolls back on error
    """

    def __init__(self):
        self.session: Optional[Session] = None

    def __enter__(self) -> Session:
        self.session = get_db_session()
        return self.session

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is not None:
                # Exception occurred, rollback
                self.session.rollback()
                logger.error(f"Session rolled back due to error: {exc_val}")
            else:
                # No exception, commit
                try:
                    self.session.commit()
                except Exception as e:
                    self.session.rollback()
                    logger.error(f"Commit failed, rolled back: {e}")
                    raise
        finally:
            self.session.close()


# Convenience function for simple queries
def execute_query(query: str, params: dict = None):
    """
    Execute a raw SQL query and return results.

    Args:
        query: SQL query string
        params: Dictionary of parameters for the query

    Returns:
        List of results
    """
    engine = get_db_engine()

    with engine.connect() as conn:
        result = conn.execute(text(query), params or {})
        return result.fetchall()


if __name__ == "__main__":
    # Test the connection when run directly
    logging.basicConfig(level=logging.INFO)

    try:
        print("Testing database connection...")
        test_connection()
        print("\n✓ All database connection tests passed!")
    except Exception as e:
        print(f"\n✗ Database connection test failed: {e}")
        exit(1)
