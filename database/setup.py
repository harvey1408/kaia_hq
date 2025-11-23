"""
Database setup script for Kaia Carter AI Agent

Initializes the database schema, creates tables, and verifies pgvector extension.
"""

import os
import sys
from pathlib import Path
import logging
from sqlalchemy import text

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from database.connection import get_db_engine, test_connection
from database.models import Base
import dotenv

dotenv.load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_schema_sql() -> str:
    """
    Load the schema.sql file content.

    Returns:
        str: SQL schema content
    """
    schema_file = Path(__file__).parent / 'schema.sql'

    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    with open(schema_file, 'r') as f:
        return f.read()


def create_tables_from_sql():
    """
    Create database tables by executing schema.sql.

    This approach ensures all custom SQL (indexes, functions, etc.) is preserved.
    """
    try:
        logger.info("Loading schema from schema.sql...")
        schema_sql = load_schema_sql()

        engine = get_db_engine()

        with engine.connect() as conn:
            # Execute the entire schema file
            logger.info("Executing schema SQL...")
            conn.execute(text(schema_sql))
            conn.commit()

        logger.info("✓ Database schema created successfully from SQL file")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to create schema from SQL: {e}")
        raise


def create_tables_from_models():
    """
    Alternative: Create database tables using SQLAlchemy models.

    Note: This won't create custom functions and indexes from schema.sql.
    Use create_tables_from_sql() for complete setup.
    """
    try:
        logger.info("Creating tables from SQLAlchemy models...")
        engine = get_db_engine()

        Base.metadata.create_all(engine)

        logger.info("✓ Database tables created successfully from models")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to create tables from models: {e}")
        raise


def verify_tables():
    """
    Verify that all expected tables were created.

    Returns:
        bool: True if all tables exist
    """
    expected_tables = [
        'tweets',
        'agent_replies',
        'conversations',
        'tweet_embeddings',
        'response_patterns',
        'knowledge_entries',
        'user_profiles',
        'user_engagement',
        'interaction_metrics'
    ]

    try:
        engine = get_db_engine()

        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
            """))

            existing_tables = [row[0] for row in result]

        missing_tables = [t for t in expected_tables if t not in existing_tables]

        if missing_tables:
            logger.warning(f"⚠ Missing tables: {', '.join(missing_tables)}")
            return False

        logger.info(f"✓ All {len(expected_tables)} tables verified")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to verify tables: {e}")
        return False


def verify_indexes():
    """
    Verify that vector indexes were created.

    Returns:
        bool: True if vector indexes exist
    """
    expected_indexes = [
        'idx_tweet_embeddings_vector',
        'idx_response_patterns_vector',
        'idx_knowledge_entries_vector'
    ]

    try:
        engine = get_db_engine()

        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND indexname LIKE '%vector%'
            """))

            existing_indexes = [row[0] for row in result]

        missing_indexes = [i for i in expected_indexes if i not in existing_indexes]

        if missing_indexes:
            logger.warning(f"⚠ Missing indexes: {', '.join(missing_indexes)}")
            logger.info("Note: Vector indexes may take time to build on large datasets")
            return False

        logger.info(f"✓ All {len(expected_indexes)} vector indexes verified")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to verify indexes: {e}")
        return False


def get_database_stats():
    """
    Print database statistics.
    """
    try:
        engine = get_db_engine()

        with engine.connect() as conn:
            # Get table sizes
            result = conn.execute(text("""
                SELECT
                    schemaname,
                    tablename,
                    pg_size_pretty(pg_total_relation_size(schemaname||'.'||tablename)) AS size
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY pg_total_relation_size(schemaname||'.'||tablename) DESC
            """))

            logger.info("\nDatabase Statistics:")
            logger.info("-" * 60)

            total_size = 0
            for schema, table, size in result:
                logger.info(f"  {table:30s} {size}")

            # Get total database size
            result = conn.execute(text("""
                SELECT pg_size_pretty(pg_database_size(current_database()))
            """))
            db_size = result.scalar()
            logger.info("-" * 60)
            logger.info(f"  Total Database Size: {db_size}")

    except Exception as e:
        logger.error(f"✗ Failed to get database stats: {e}")


def reset_database():
    """
    WARNING: Drop all tables and recreate from scratch.

    This will delete ALL data!
    """
    response = input("\n⚠️  WARNING: This will delete ALL data. Are you sure? (yes/no): ")

    if response.lower() != 'yes':
        logger.info("Database reset cancelled")
        return False

    try:
        logger.info("Dropping all tables...")
        engine = get_db_engine()

        Base.metadata.drop_all(engine)

        logger.info("✓ All tables dropped")

        # Recreate
        logger.info("Recreating tables...")
        create_tables_from_sql()

        logger.info("✓ Database reset complete")
        return True

    except Exception as e:
        logger.error(f"✗ Failed to reset database: {e}")
        raise


def main():
    """
    Main setup function.
    """
    print("=" * 60)
    print("Kaia Carter AI Agent - Database Setup")
    print("=" * 60)

    # Step 1: Test connection
    try:
        logger.info("\n[1/5] Testing database connection...")
        test_connection()
    except Exception as e:
        logger.error(f"\nSetup failed: Could not connect to database")
        logger.error(f"Error: {e}")
        logger.error("\nPlease check:")
        logger.error("  1. DATABASE_URL is set in .env file")
        logger.error("  2. NeonDB project is running")
        logger.error("  3. Network connection is available")
        sys.exit(1)

    # Step 2: Create tables
    try:
        logger.info("\n[2/5] Creating database tables...")
        create_tables_from_sql()
    except Exception as e:
        logger.error(f"\nSetup failed: Could not create tables")
        logger.error(f"Error: {e}")
        sys.exit(1)

    # Step 3: Verify tables
    try:
        logger.info("\n[3/5] Verifying tables...")
        if not verify_tables():
            logger.warning("Some tables are missing, but continuing...")
    except Exception as e:
        logger.warning(f"Could not verify tables: {e}")

    # Step 4: Verify indexes
    try:
        logger.info("\n[4/5] Verifying vector indexes...")
        if not verify_indexes():
            logger.warning("Some indexes may be missing, but continuing...")
    except Exception as e:
        logger.warning(f"Could not verify indexes: {e}")

    # Step 5: Show stats
    try:
        logger.info("\n[5/5] Getting database statistics...")
        get_database_stats()
    except Exception as e:
        logger.warning(f"Could not get database stats: {e}")

    # Success message
    print("\n" + "=" * 60)
    print("✓ Database setup completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Download embedding model: python scripts/download_model.py")
    print("  2. Run the agent: python main.py")
    print("\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Setup database for Kaia Carter AI Agent')
    parser.add_argument('--reset', action='store_true', help='Reset database (delete all data)')
    parser.add_argument('--stats', action='store_true', help='Show database statistics only')

    args = parser.parse_args()

    if args.stats:
        get_database_stats()
    elif args.reset:
        reset_database()
    else:
        main()
