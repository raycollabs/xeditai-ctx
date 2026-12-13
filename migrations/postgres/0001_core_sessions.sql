CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS xeditai_ctx;

CREATE TABLE IF NOT EXISTS xeditai_ctx.conversation (
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    owner_principal text NOT NULL DEFAULT 'default',
    visibility text NOT NULL DEFAULT 'tenant'
        CHECK (visibility IN ('private', 'team', 'tenant')),
    title text,
    current_stage text NOT NULL DEFAULT 'design'
        CHECK (current_stage IN ('design', 'coding', 'testing', 'deployment')),
    predicted_next_stage text
        CHECK (predicted_next_stage IN ('design', 'coding', 'testing', 'deployment')),
    stage_confidence real NOT NULL DEFAULT 0.0,
    latest_turn bigint NOT NULL DEFAULT 0,
    covered_turn bigint NOT NULL DEFAULT 0,
    head_revision bigint NOT NULL DEFAULT 0,
    active_tokens integer NOT NULL DEFAULT 0,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_id),
    CHECK (covered_turn BETWEEN 0 AND latest_turn)
);

CREATE TABLE IF NOT EXISTS xeditai_ctx.turn (
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    turn_number bigint NOT NULL,
    external_msg_id text,
    role text NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
    sanitized_text text NOT NULL,
    token_count integer NOT NULL CHECK (token_count >= 0),
    path text,
    goal_id text,
    stage text CHECK (stage IN ('design', 'coding', 'testing', 'deployment')),
    is_constraint boolean NOT NULL DEFAULT false,
    is_pruned boolean NOT NULL DEFAULT false,
    digest text NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, sanitized_text)) STORED,
    embedding vector(1024),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_id, turn_number),
    UNIQUE (tenant_id, conversation_id, external_msg_id),
    FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES xeditai_ctx.conversation (tenant_id, conversation_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS turn_tsv_idx
    ON xeditai_ctx.turn USING gin (tsv);

CREATE INDEX IF NOT EXISTS turn_vec_idx
    ON xeditai_ctx.turn USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL AND NOT is_pruned;

CREATE TABLE IF NOT EXISTS xeditai_ctx.summary_node (
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    level integer NOT NULL CHECK (level BETWEEN 0 AND 8),
    first_turn bigint NOT NULL,
    last_turn bigint NOT NULL,
    body jsonb NOT NULL,
    token_count integer NOT NULL CHECK (token_count >= 0),
    digest text NOT NULL,
    tsv tsvector NOT NULL DEFAULT ''::tsvector,
    embedding vector(1024),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_id, level, first_turn, last_turn),
    CHECK (first_turn <= last_turn),
    FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES xeditai_ctx.conversation (tenant_id, conversation_id) ON DELETE CASCADE
);

CREATE OR REPLACE FUNCTION xeditai_ctx.sync_summary_node_tsv() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.tsv := to_tsvector('english'::regconfig, NEW.body::text);
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS summary_node_tsv_trig ON xeditai_ctx.summary_node;
CREATE TRIGGER summary_node_tsv_trig
    BEFORE INSERT OR UPDATE OF body ON xeditai_ctx.summary_node
    FOR EACH ROW EXECUTE FUNCTION xeditai_ctx.sync_summary_node_tsv();

CREATE INDEX IF NOT EXISTS summary_node_tsv_idx
    ON xeditai_ctx.summary_node USING gin (tsv);

CREATE INDEX IF NOT EXISTS summary_node_vec_idx
    ON xeditai_ctx.summary_node USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS xeditai_ctx.summary_head (
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    revision bigint NOT NULL,
    covered_turn bigint NOT NULL,
    head_body jsonb NOT NULL,
    input_digest text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, conversation_id, revision),
    FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES xeditai_ctx.conversation (tenant_id, conversation_id) ON DELETE CASCADE
);
