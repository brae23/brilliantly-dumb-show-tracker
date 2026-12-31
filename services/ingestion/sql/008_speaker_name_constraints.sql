-- 008_speaker_name_constraints.sql
-- Defense-in-depth CHECK constraints ensuring speaker names stored in Postgres
-- cannot contain XML delimiters, newlines, or prompt-injection punctuation.
-- Uses NOT VALID so historical rows never block deployment while enforcing the
-- rule on all new INSERTs and UPDATEs.

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_speaker_corrections_suggested_speaker_safe'
    ) THEN
        ALTER TABLE speaker_corrections
            ADD CONSTRAINT chk_speaker_corrections_suggested_speaker_safe
            CHECK (suggested_speaker ~ '^[A-Za-z0-9][A-Za-z0-9 .''\-]{0,47}$')
            NOT VALID;
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_chunks_speaker_name_safe'
    ) THEN
        ALTER TABLE chunks
            ADD CONSTRAINT chk_chunks_speaker_name_safe
            CHECK (speaker_name ~ '^[A-Za-z0-9][A-Za-z0-9 .''\-_]{0,63}$')
            NOT VALID;
    END IF;
END $$;
