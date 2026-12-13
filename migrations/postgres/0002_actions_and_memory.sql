CREATE TABLE IF NOT EXISTS xeditai_ctx.action_summary (
    action_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    turn_start bigint NOT NULL,
    turn_end bigint NOT NULL,
    stage text NOT NULL CHECK (stage IN ('design', 'coding', 'testing', 'deployment')),
    predicted_next_stage text NOT NULL CHECK (predicted_next_stage IN ('design', 'coding', 'testing', 'deployment')),
    action_summary text NOT NULL,
    predicted_next_prompts text[] NOT NULL DEFAULT '{}',
    active_refs jsonb NOT NULL DEFAULT '[]'::jsonb,
    head_revision bigint NOT NULL DEFAULT 0,
    prewarmed_bundle jsonb,
    tsv tsvector NOT NULL DEFAULT ''::tsvector,
    embedding vector(1024),
    matched_count integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES xeditai_ctx.conversation (tenant_id, conversation_id) ON DELETE CASCADE
);

CREATE OR REPLACE FUNCTION xeditai_ctx.sync_action_summary_tsv() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.tsv := to_tsvector('english'::regconfig, NEW.action_summary || ' ' || array_to_string(NEW.predicted_next_prompts, ' '));
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS action_summary_tsv_trig ON xeditai_ctx.action_summary;
CREATE TRIGGER action_summary_tsv_trig
    BEFORE INSERT OR UPDATE OF action_summary, predicted_next_prompts ON xeditai_ctx.action_summary
    FOR EACH ROW EXECUTE FUNCTION xeditai_ctx.sync_action_summary_tsv();

CREATE INDEX IF NOT EXISTS action_lookup_idx
    ON xeditai_ctx.action_summary (tenant_id, conversation_id, turn_end DESC);

CREATE INDEX IF NOT EXISTS action_tsv_idx
    ON xeditai_ctx.action_summary USING gin (tsv);

CREATE INDEX IF NOT EXISTS action_vec_idx
    ON xeditai_ctx.action_summary USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS xeditai_ctx.memory_item (
    memory_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    owner_principal text NOT NULL DEFAULT 'default',
    visibility text NOT NULL DEFAULT 'tenant'
        CHECK (visibility IN ('private', 'team', 'tenant')),
    source_conversation text NOT NULL,
    source_turns bigint[] NOT NULL DEFAULT '{}',
    kind text NOT NULL CHECK (kind IN ('decision', 'constraint', 'bug_fix', 'pattern', 'fact')),
    topic_tags text[] NOT NULL DEFAULT '{}',
    content text NOT NULL,
    refs jsonb NOT NULL DEFAULT '[]'::jsonb,
    utility_score real NOT NULL DEFAULT 1.0,
    recall_count integer NOT NULL DEFAULT 0,
    status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'archived')),
    superseded_by uuid REFERENCES xeditai_ctx.memory_item (memory_id),
    authority_source text NOT NULL DEFAULT 'agent' CHECK (authority_source IN ('agent', 'human')),
    human_locked boolean NOT NULL DEFAULT false,
    external_md_path text,
    external_md_sha256 text,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, content)) STORED,
    embedding vector(1024),
    created_at timestamptz NOT NULL DEFAULT now(),
    last_recalled_at timestamptz
);

CREATE INDEX IF NOT EXISTS memory_tsv_idx
    ON xeditai_ctx.memory_item USING gin (tsv)
    WHERE status = 'active';

CREATE INDEX IF NOT EXISTS memory_vec_idx
    ON xeditai_ctx.memory_item USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL AND status = 'active';
