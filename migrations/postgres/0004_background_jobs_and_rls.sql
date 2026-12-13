CREATE TABLE IF NOT EXISTS xeditai_ctx.background_job (
    job_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id text NOT NULL DEFAULT 'default',
    conversation_id text NOT NULL,
    job_kind text NOT NULL CHECK (job_kind IN (
        'curate_turn',
        'compact_tree',
        'predict_stage',
        'index_action',
        'prefetch_opinions',
        'draft_ontology',
        'promote_memory'
    )),
    payload jsonb NOT NULL DEFAULT '{}'::jsonb,
    state text NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'running', 'succeeded', 'failed', 'dead')),
    attempts integer NOT NULL DEFAULT 0,
    due_at timestamptz NOT NULL DEFAULT now(),
    lease_until timestamptz,
    worker_id text,
    last_error text,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);

CREATE INDEX IF NOT EXISTS job_claim_idx
    ON xeditai_ctx.background_job (tenant_id, due_at, job_kind)
    WHERE state IN ('pending', 'running');

DO $$
DECLARE
    tbl text;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'conversation',
        'memory_item',
        'ontology_node',
        'architecture_opinion'
    ] LOOP
        EXECUTE format('ALTER TABLE xeditai_ctx.%I ENABLE ROW LEVEL SECURITY', tbl);
        EXECUTE format('DROP POLICY IF EXISTS tenant_principal_scope ON xeditai_ctx.%I', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_principal_scope ON xeditai_ctx.%I '
            'USING (tenant_id = coalesce(nullif(current_setting(''xeditai_ctx.tenant_id'', true), ''''), ''default'') '
            'AND (visibility <> ''private'' OR owner_principal = coalesce(nullif(current_setting(''xeditai_ctx.principal_id'', true), ''''), ''default''))) '
            'WITH CHECK (tenant_id = coalesce(nullif(current_setting(''xeditai_ctx.tenant_id'', true), ''''), ''default''))',
            tbl
        );
    END LOOP;
END $$;
