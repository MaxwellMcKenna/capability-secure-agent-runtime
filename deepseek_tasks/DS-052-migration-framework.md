id: DS-052
title: SQLite migration framework

Implement a lightweight migration framework for AI-native SQLite stores.

Modify ONLY:
- src/agent_environment_lab/ai_native/migrations.py
- tests/test_ai_native_migrations.py

Use stdlib only.

Requirements:
- Provide dataclasses:
  - Migration(id: str, description: str, statements: tuple[str, ...])
  - AppliedMigration(id: str, description: str, checksum: str, applied_at: str)
- Provide MigrationRunner(db_path: str | Path).
- The runner must create a metadata table named ai_native_migrations.
- The runner must support:
  - applied() -> list[AppliedMigration]
  - pending(migrations: Iterable[Migration]) -> list[Migration]
  - apply(migrations: Iterable[Migration]) -> list[AppliedMigration]
  - close() -> None
- Applying migrations must be idempotent: already-applied migrations are
  skipped.
- If a migration id was applied with a different checksum, raise a clear
  MigrationError.
- Apply all statements for a migration transactionally.
- Include helper checksum_migration(migration: Migration) -> str.
- Tests must cover ordering, idempotency, checksum mismatch, transactional
  failure, and persistence across runner instances.

Output full file blocks only, then === DONE ===
