CREATE TABLE IF NOT EXISTS xeditai_ctx.ontology_node (
    node_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    owner_principal text NOT NULL DEFAULT 'default',
    visibility text NOT NULL DEFAULT 'tenant'
        CHECK (visibility IN ('private', 'team', 'tenant')),
    namespace text NOT NULL DEFAULT 'default',
    node_type text NOT NULL CHECK (node_type IN ('entity', 'module', 'table', 'api', 'invariant', 'metric')),
    canonical_name text NOT NULL,
    aliases text[] NOT NULL DEFAULT '{}',
    definition text NOT NULL,
    expression text,
    source_kind text NOT NULL DEFAULT 'conversation'
        CHECK (source_kind IN ('code', 'sql_ddl', 'query_log', 'conversation', 'human')),
    physical_refs jsonb NOT NULL DEFAULT '[]'::jsonb,
    status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'verified', 'deprecated')),
    authority_source text NOT NULL DEFAULT 'agent' CHECK (authority_source IN ('agent', 'human')),
    human_locked boolean NOT NULL DEFAULT false,
    external_md_path text,
    external_md_sha256 text,
    confidence real NOT NULL DEFAULT 0.5,
    tsv tsvector NOT NULL DEFAULT ''::tsvector,
    embedding vector(1024),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, namespace, node_type, canonical_name)
);

CREATE OR REPLACE FUNCTION xeditai_ctx.sync_ontology_node_tsv() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.tsv := to_tsvector('english'::regconfig, NEW.canonical_name || ' ' || array_to_string(NEW.aliases, ' ') || ' ' || NEW.definition);
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS ontology_node_tsv_trig ON xeditai_ctx.ontology_node;
CREATE TRIGGER ontology_node_tsv_trig
    BEFORE INSERT OR UPDATE OF canonical_name, aliases, definition ON xeditai_ctx.ontology_node
    FOR EACH ROW EXECUTE FUNCTION xeditai_ctx.sync_ontology_node_tsv();

CREATE INDEX IF NOT EXISTS ontology_node_tsv_idx
    ON xeditai_ctx.ontology_node USING gin (tsv)
    WHERE status <> 'deprecated';

CREATE INDEX IF NOT EXISTS ontology_node_vec_idx
    ON xeditai_ctx.ontology_node USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL AND status <> 'deprecated';

CREATE TABLE IF NOT EXISTS xeditai_ctx.ontology_edge (
    edge_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    from_node_id uuid NOT NULL REFERENCES xeditai_ctx.ontology_node (node_id) ON DELETE CASCADE,
    to_node_id uuid NOT NULL REFERENCES xeditai_ctx.ontology_node (node_id) ON DELETE CASCADE,
    relation text NOT NULL,
    weight real NOT NULL DEFAULT 1.0,
    evidence jsonb NOT NULL DEFAULT '[]'::jsonb,
    status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'verified', 'deprecated')),
    UNIQUE (tenant_id, from_node_id, to_node_id, relation)
);

CREATE TABLE IF NOT EXISTS xeditai_ctx.ontology_conflict (
    conflict_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    namespace text NOT NULL DEFAULT 'default',
    candidate_name text NOT NULL,
    source_a_ref jsonb NOT NULL,
    source_b_ref jsonb NOT NULL,
    reason text NOT NULL,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'resolved', 'dismissed')),
    resolved_node_id uuid REFERENCES xeditai_ctx.ontology_node (node_id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    resolved_at timestamptz
);

CREATE TABLE IF NOT EXISTS xeditai_ctx.architecture_opinion (
    opinion_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    owner_principal text NOT NULL DEFAULT 'default',
    visibility text NOT NULL DEFAULT 'tenant'
        CHECK (visibility IN ('private', 'team', 'tenant')),
    topic text NOT NULL,
    applicable_stages text[] NOT NULL,
    title text NOT NULL,
    guidance text NOT NULL,
    anti_patterns text,
    authority text NOT NULL DEFAULT 'advisory' CHECK (authority IN ('advisory', 'pinned')),
    authority_source text NOT NULL DEFAULT 'human' CHECK (authority_source IN ('agent', 'human')),
    tsv tsvector NOT NULL DEFAULT ''::tsvector,
    embedding vector(1024),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION xeditai_ctx.sync_architecture_opinion_tsv() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.tsv := to_tsvector('english'::regconfig, NEW.topic || ' ' || NEW.title || ' ' || NEW.guidance);
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS architecture_opinion_tsv_trig ON xeditai_ctx.architecture_opinion;
CREATE TRIGGER architecture_opinion_tsv_trig
    BEFORE INSERT OR UPDATE OF topic, title, guidance ON xeditai_ctx.architecture_opinion
    FOR EACH ROW EXECUTE FUNCTION xeditai_ctx.sync_architecture_opinion_tsv();

CREATE INDEX IF NOT EXISTS opinion_stage_gin
    ON xeditai_ctx.architecture_opinion USING gin (applicable_stages);

CREATE INDEX IF NOT EXISTS opinion_tsv_idx
    ON xeditai_ctx.architecture_opinion USING gin (tsv);

CREATE INDEX IF NOT EXISTS opinion_vec_idx
    ON xeditai_ctx.architecture_opinion USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL;
