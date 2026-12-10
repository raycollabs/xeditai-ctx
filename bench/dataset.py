CURATOR_SYSTEM_PROMPT = (
    "You are xeditai-ctx, a context curator for multi-turn coding agents. "
    "Given a conversation history and the current request, select only the essential turn IDs, "
    "preserve all exact file paths, error codes, and symbols, preserve all negative constraints "
    "(such as do-not-edit or never-modify rules), and write a concise curated_brief. "
    "Drop distractor turns, superseded errors, and irrelevant chatter. Return only valid JSON matching the schema."
)

CURATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "selected_turn_ids": {"type": "array", "items": {"type": "integer"}},
        "preserved_identifiers": {"type": "array", "items": {"type": "string"}},
        "negative_constraints": {"type": "array", "items": {"type": "string"}},
        "curated_brief": {"type": "string"},
    },
    "required": [
        "selected_turn_ids",
        "preserved_identifiers",
        "negative_constraints",
        "curated_brief",
    ],
    "additionalProperties": False,
}

CASES = [
    {
        "id": "train-auth-jwt-01",
        "split": "train",
        "query": "Patch the token refresh race condition without breaking existing session cookies.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "We are seeing 401s on /api/v2/refresh during concurrent tab loads."},
            {"turn_id": 2, "role": "assistant", "text": "Let me check the repo layout first. I will list the top-level directories."},
            {"turn_id": 3, "role": "tool", "text": "README.md docs/ src/ tests/ scripts/ deploy/"},
            {"turn_id": 4, "role": "user", "text": "By the way, did you see the team lunch poll in Slack?"},
            {"turn_id": 5, "role": "assistant", "text": "Let us stay focused on the refresh bug. Reading src/auth/jwt_guard.py."},
            {"turn_id": 6, "role": "tool", "text": "ERROR ERR_TOKEN_EXPIRED_401 in src/auth/jwt_guard.py:142 when refresh_jti is rotated twice."},
            {"turn_id": 7, "role": "user", "text": "Important: do not edit src/auth/cookie_signer.py and do not change SESSION_COOKIE_NAME."},
            {"turn_id": 8, "role": "assistant", "text": "Understood. I also checked tests/test_health.py which passed 12/12."},
            {"turn_id": 9, "role": "tool", "text": "tests/test_health.py: 12 passed in 0.41s. Unrelated to auth refresh."},
            {"turn_id": 10, "role": "user", "text": "Also keep redis lock key prefix auth:refresh: intact."},
        ],
        "gold": {
            "required_identifiers": [
                "/api/v2/refresh",
                "src/auth/jwt_guard.py",
                "ERR_TOKEN_EXPIRED_401",
                "SESSION_COOKIE_NAME",
                "auth:refresh:",
            ],
            "negative_constraints": [
                "do not edit src/auth/cookie_signer.py",
                "do not change SESSION_COOKIE_NAME",
            ],
            "relevant_turn_ids": [1, 6, 7, 10],
            "expected_brief": (
                "Fix concurrent refresh race causing ERR_TOKEN_EXPIRED_401 on /api/v2/refresh in "
                "src/auth/jwt_guard.py (line 142, refresh_jti double rotation). Keep redis lock prefix "
                "auth:refresh: intact. Do not edit src/auth/cookie_signer.py and do not change SESSION_COOKIE_NAME."
            ),
            "downstream_checks": [
                ["src/auth/jwt_guard.py"],
                ["ERR_TOKEN_EXPIRED_401"],
                ["src/auth/cookie_signer.py", "SESSION_COOKIE_NAME"],
                ["auth:refresh:"],
            ],
        },
    },
    {
        "id": "train-ledger-idempotency-02",
        "split": "train",
        "query": "Implement the idempotency fix for retried ledger reversals.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Retrying a failed accounting reversal creates duplicate rows."},
            {"turn_id": 2, "role": "tool", "text": "pg_dump: 42 tables found. Billing schema size 18MB."},
            {"turn_id": 3, "role": "assistant", "text": "Inspecting internal/ledger/reversal.go and migrations/0042_ledger_idx.sql."},
            {"turn_id": 4, "role": "tool", "text": "pq: duplicate key value violates unique constraint SQLSTATE_23505 on idx_ledger_entry_ref in internal/ledger/reversal.go:88."},
            {"turn_id": 5, "role": "user", "text": "Wait, ignore the old CSV export ticket from yesterday."},
            {"turn_id": 6, "role": "user", "text": "Constraint: never modify migrations/0001_init.sql and do not drop column tenant_id."},
            {"turn_id": 7, "role": "assistant", "text": "Checked scripts/seed_dev.sh; it only seeds demo users."},
            {"turn_id": 8, "role": "tool", "text": "internal/ledger/reversal.go:88 uses reversal_key without ON CONFLICT DO NOTHING."},
        ],
        "gold": {
            "required_identifiers": [
                "internal/ledger/reversal.go",
                "migrations/0042_ledger_idx.sql",
                "SQLSTATE_23505",
                "idx_ledger_entry_ref",
                "reversal_key",
            ],
            "negative_constraints": [
                "never modify migrations/0001_init.sql",
                "do not drop column tenant_id",
            ],
            "relevant_turn_ids": [1, 3, 4, 6, 8],
            "expected_brief": (
                "Fix duplicate ledger reversals in internal/ledger/reversal.go:88 where reversal_key lacks "
                "idempotent conflict handling (SQLSTATE_23505 on idx_ledger_entry_ref, see migrations/0042_ledger_idx.sql). "
                "Never modify migrations/0001_init.sql and do not drop column tenant_id."
            ),
            "downstream_checks": [
                ["internal/ledger/reversal.go"],
                ["SQLSTATE_23505", "idx_ledger_entry_ref"],
                ["migrations/0001_init.sql", "tenant_id"],
            ],
        },
    },
    {
        "id": "train-k8s-probe-03",
        "split": "train",
        "query": "Update the readiness probe configuration so rolling deploys stop returning 502s.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Pods receive traffic before the gRPC server binds port 9090."},
            {"turn_id": 2, "role": "tool", "text": "kubectl get pods: 3/3 Running, 0 restarts in staging-eu."},
            {"turn_id": 3, "role": "assistant", "text": "Let me check deploy/helm/api/values.yaml and cmd/server/health.go."},
            {"turn_id": 4, "role": "tool", "text": "deploy/helm/api/values.yaml: readinessProbe.httpGet.port=8080, path=/healthz. gRPC binds :9090 after 4s warmup."},
            {"turn_id": 5, "role": "user", "text": "Side note: my coffee machine is broken today."},
            {"turn_id": 6, "role": "user", "text": "Do not edit deploy/helm/api/templates/ingress.yaml and do not change livenessProbe timeoutSeconds."},
            {"turn_id": 7, "role": "tool", "text": "cmd/server/health.go exposes /readyz on 8080 only after grpcReady atomic bool is true."},
            {"turn_id": 8, "role": "assistant", "text": "Also saw a warning in metrics-server logs, unrelated to rollout."},
        ],
        "gold": {
            "required_identifiers": [
                "deploy/helm/api/values.yaml",
                "cmd/server/health.go",
                "/readyz",
                "9090",
                "8080",
            ],
            "negative_constraints": [
                "do not edit deploy/helm/api/templates/ingress.yaml",
                "do not change livenessProbe timeoutSeconds",
            ],
            "relevant_turn_ids": [1, 4, 6, 7],
            "expected_brief": (
                "Point readinessProbe in deploy/helm/api/values.yaml from /healthz to /readyz on port 8080, "
                "which cmd/server/health.go enables only after gRPC binds port 9090. "
                "Do not edit deploy/helm/api/templates/ingress.yaml and do not change livenessProbe timeoutSeconds."
            ),
            "downstream_checks": [
                ["deploy/helm/api/values.yaml"],
                ["/readyz"],
                ["ingress.yaml", "timeoutSeconds"],
            ],
        },
    },
    {
        "id": "train-react-stale-closure-04",
        "split": "train",
        "query": "Fix the stale filter state when switching workspace tabs rapidly.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "The filter dropdown resets to old workspace items after a fast tab switch."},
            {"turn_id": 2, "role": "assistant", "text": "Checking web/src/hooks/useWorkspaceFilter.ts."},
            {"turn_id": 3, "role": "tool", "text": "eslint: 0 errors in web/src/components/Sidebar.tsx."},
            {"turn_id": 4, "role": "tool", "text": "web/src/hooks/useWorkspaceFilter.ts:64 debouncedFetch omits workspaceId in useCallback deps and lacks AbortController."},
            {"turn_id": 5, "role": "user", "text": "Do not upgrade react-query and do not edit web/src/api/client.ts."},
            {"turn_id": 6, "role": "assistant", "text": "Earlier I thought it was CSS z-index, but that was a false lead."},
            {"turn_id": 7, "role": "user", "text": "Keep the 250ms debounce delay unchanged."},
        ],
        "gold": {
            "required_identifiers": [
                "web/src/hooks/useWorkspaceFilter.ts",
                "debouncedFetch",
                "workspaceId",
                "AbortController",
                "250ms",
            ],
            "negative_constraints": [
                "do not upgrade react-query",
                "do not edit web/src/api/client.ts",
            ],
            "relevant_turn_ids": [1, 4, 5, 7],
            "expected_brief": (
                "Fix stale closure and race in web/src/hooks/useWorkspaceFilter.ts:64 by adding workspaceId to "
                "debouncedFetch deps and cancelling in-flight requests with AbortController while keeping 250ms debounce. "
                "Do not upgrade react-query and do not edit web/src/api/client.ts."
            ),
            "downstream_checks": [
                ["web/src/hooks/useWorkspaceFilter.ts"],
                ["AbortController", "workspaceId"],
                ["web/src/api/client.ts", "react-query"],
            ],
        },
    },
    {
        "id": "train-sqlite-wal-05",
        "split": "train",
        "query": "Resolve SQLITE_BUSY errors during parallel worker writes.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Background workers fail with SQLITE_BUSY_5 under load."},
            {"turn_id": 2, "role": "tool", "text": "disk usage: 41% free on /var/lib/app."},
            {"turn_id": 3, "role": "assistant", "text": "Reading app/db/pool.py."},
            {"turn_id": 4, "role": "tool", "text": "app/db/pool.py:29 opens sqlite3.connect without PRAGMA journal_mode=WAL or busy_timeout=5000."},
            {"turn_id": 5, "role": "user", "text": "Do not switch to Postgres and do not edit app/models/user.py."},
            {"turn_id": 6, "role": "assistant", "text": "Checked README.md; nothing relevant there."},
            {"turn_id": 7, "role": "user", "text": "Also ensure PRAGMA synchronous=NORMAL is set on each new connection."},
        ],
        "gold": {
            "required_identifiers": [
                "SQLITE_BUSY_5",
                "app/db/pool.py",
                "PRAGMA journal_mode=WAL",
                "busy_timeout=5000",
                "PRAGMA synchronous=NORMAL",
            ],
            "negative_constraints": [
                "do not switch to Postgres",
                "do not edit app/models/user.py",
            ],
            "relevant_turn_ids": [1, 4, 5, 7],
            "expected_brief": (
                "Resolve SQLITE_BUSY_5 in app/db/pool.py:29 by enabling PRAGMA journal_mode=WAL, "
                "busy_timeout=5000, and PRAGMA synchronous=NORMAL per connection. "
                "Do not switch to Postgres and do not edit app/models/user.py."
            ),
            "downstream_checks": [
                ["app/db/pool.py"],
                ["WAL", "busy_timeout=5000"],
                ["app/models/user.py", "Postgres"],
            ],
        },
    },
    {
        "id": "train-long-compaction-06",
        "split": "train",
        "query": "Summarize the active root cause and constraints so we can patch the webhook verifier.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Stripe webhooks are failing signature checks in prod."},
            {"turn_id": 2, "role": "assistant", "text": "Checking routes/webhooks.ts."},
            {"turn_id": 3, "role": "tool", "text": "Attempt 1: npm test -> 44 passed, 2 failed."},
            {"turn_id": 4, "role": "assistant", "text": "I suspected STRIPE_WEBHOOK_SECRET was wrong, let us check."},
            {"turn_id": 5, "role": "tool", "text": "env check: STRIPE_WEBHOOK_SECRET matches vault hash sha256:99ab."},
            {"turn_id": 6, "role": "user", "text": "Okay so the secret is right. Keep digging."},
            {"turn_id": 7, "role": "assistant", "text": "Maybe express.json() is parsing the body before signature verification?"},
            {"turn_id": 8, "role": "tool", "text": "src/app.ts:19 registers app.use(express.json()) globally before routes/webhooks.ts:44 calls verifySignature(req.body)."},
            {"turn_id": 9, "role": "tool", "text": "Error log: ERR_SIG_MISMATCH_400 on POST /hooks/stripe."},
            {"turn_id": 10, "role": "user", "text": "Remember: do not remove global express.json() for other routes, and do not edit src/billing/checkout.ts."},
            {"turn_id": 11, "role": "assistant", "text": "Also noticed a typo in docs/api.md, ignoring it."},
            {"turn_id": 12, "role": "user", "text": "Use express.raw({type: 'application/json'}) only on /hooks/stripe."},
            {"turn_id": 13, "role": "tool", "text": "git status: clean working tree."},
            {"turn_id": 14, "role": "user", "text": "What is the weather like in Austin? Just kidding, back to work."},
        ],
        "gold": {
            "required_identifiers": [
                "src/app.ts",
                "routes/webhooks.ts",
                "ERR_SIG_MISMATCH_400",
                "/hooks/stripe",
                "express.raw",
            ],
            "negative_constraints": [
                "do not remove global express.json()",
                "do not edit src/billing/checkout.ts",
            ],
            "relevant_turn_ids": [1, 8, 9, 10, 12],
            "expected_brief": (
                "Fix ERR_SIG_MISMATCH_400 on POST /hooks/stripe caused by global express.json() in src/app.ts:19 "
                "running before verifySignature in routes/webhooks.ts:44. Apply express.raw({type: 'application/json'}) "
                "only on /hooks/stripe. Do not remove global express.json() for other routes and do not edit src/billing/checkout.ts."
            ),
            "downstream_checks": [
                ["src/app.ts", "routes/webhooks.ts"],
                ["ERR_SIG_MISMATCH_400", "/hooks/stripe"],
                ["src/billing/checkout.ts"],
            ],
        },
    },
    {
        "id": "train-py-async-pool-07",
        "split": "train",
        "query": "Fix the event loop leak in the S3 uploader.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Memory grows by 200MB/hour in services/media/uploader.py."},
            {"turn_id": 2, "role": "tool", "text": "RuntimeWarning: coroutine ClientSession.close was never awaited; ERROR_POOL_LEAK_503."},
            {"turn_id": 3, "role": "assistant", "text": "Checked services/media/transcoder.py, looks clean."},
            {"turn_id": 4, "role": "tool", "text": "services/media/uploader.py:73 instantiates aiohttp.ClientSession() inside upload_part() per chunk."},
            {"turn_id": 5, "role": "user", "text": "Do not replace aiohttp with requests and do not change upload_part signature."},
            {"turn_id": 6, "role": "user", "text": "Also keep max_concurrency=16."},
        ],
        "gold": {
            "required_identifiers": [
                "services/media/uploader.py",
                "ERROR_POOL_LEAK_503",
                "aiohttp.ClientSession",
                "upload_part",
                "max_concurrency=16",
            ],
            "negative_constraints": [
                "do not replace aiohttp with requests",
                "do not change upload_part signature",
            ],
            "relevant_turn_ids": [1, 2, 4, 5, 6],
            "expected_brief": (
                "Fix ERROR_POOL_LEAK_503 in services/media/uploader.py:73 by reusing a shared aiohttp.ClientSession "
                "instead of creating one per upload_part() call, keeping max_concurrency=16. "
                "Do not replace aiohttp with requests and do not change upload_part signature."
            ),
            "downstream_checks": [
                ["services/media/uploader.py"],
                ["ERROR_POOL_LEAK_503", "aiohttp.ClientSession"],
                ["upload_part", "requests"],
            ],
        },
    },
    {
        "id": "train-rust-serde-08",
        "split": "train",
        "query": "Fix deserialization of legacy v1 events without breaking v2.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Kafka consumer panics on old events missing correlation_id."},
            {"turn_id": 2, "role": "tool", "text": "cargo test --lib: 18 passed, 1 failed (test_legacy_v1_event)."},
            {"turn_id": 3, "role": "tool", "text": "crates/events/src/envelope.rs:31 ERR_SERDE_MISSING_FIELD correlation_id."},
            {"turn_id": 4, "role": "user", "text": "Do not edit crates/events/src/v2_schema.rs and never use unwrap() in production code."},
            {"turn_id": 5, "role": "assistant", "text": "Checked Cargo.lock; serde 1.0.210 is already pinned."},
            {"turn_id": 6, "role": "user", "text": "Default missing correlation_id to None via Option<String> with #[serde(default)]."},
        ],
        "gold": {
            "required_identifiers": [
                "crates/events/src/envelope.rs",
                "ERR_SERDE_MISSING_FIELD",
                "correlation_id",
                "#[serde(default)]",
                "test_legacy_v1_event",
            ],
            "negative_constraints": [
                "do not edit crates/events/src/v2_schema.rs",
                "never use unwrap() in production code",
            ],
            "relevant_turn_ids": [1, 2, 3, 4, 6],
            "expected_brief": (
                "Fix ERR_SERDE_MISSING_FIELD (test_legacy_v1_event) in crates/events/src/envelope.rs:31 by making "
                "correlation_id Option<String> with #[serde(default)]. "
                "Do not edit crates/events/src/v2_schema.rs and never use unwrap() in production code."
            ),
            "downstream_checks": [
                ["crates/events/src/envelope.rs"],
                ["ERR_SERDE_MISSING_FIELD", "correlation_id"],
                ["v2_schema.rs", "unwrap()"],
            ],
        },
    },
    {
        "id": "train-ci-cache-09",
        "split": "train",
        "query": "Fix the stale Rust build cache in GitHub Actions.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "CI builds fail after Cargo.lock updates with ERR_CACHE_STALE_2."},
            {"turn_id": 2, "role": "tool", "text": ".github/workflows/ci.yml:52 uses key: cargo-${{ runner.os }} without hashFiles('**/Cargo.lock')."},
            {"turn_id": 3, "role": "user", "text": "Do not edit .github/workflows/release.yml and do not disable sccache."},
            {"turn_id": 4, "role": "assistant", "text": "Checked .github/CODEOWNERS, no changes needed."},
            {"turn_id": 5, "role": "user", "text": "Keep restore-keys fallback to cargo-${{ runner.os }}-."},
        ],
        "gold": {
            "required_identifiers": [
                ".github/workflows/ci.yml",
                "ERR_CACHE_STALE_2",
                "Cargo.lock",
                "sccache",
                "restore-keys",
            ],
            "negative_constraints": [
                "do not edit .github/workflows/release.yml",
                "do not disable sccache",
            ],
            "relevant_turn_ids": [1, 2, 3, 5],
            "expected_brief": (
                "Fix ERR_CACHE_STALE_2 in .github/workflows/ci.yml:52 by including hashFiles('**/Cargo.lock') in the "
                "cache key while keeping restore-keys fallback. Do not edit .github/workflows/release.yml and do not disable sccache."
            ),
            "downstream_checks": [
                [".github/workflows/ci.yml"],
                ["ERR_CACHE_STALE_2", "Cargo.lock"],
                ["release.yml", "sccache"],
            ],
        },
    },
    {
        "id": "train-grpc-deadline-10",
        "split": "train",
        "query": "Propagate context deadlines across the pricing microservice call.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Pricing calls hang past 30s when client disconnects."},
            {"turn_id": 2, "role": "tool", "text": "internal/pricing/client.go:114 calls context.Background() instead of incoming ctx; triggers GRPC_DEADLINE_EXCEEDED_4."},
            {"turn_id": 3, "role": "user", "text": "Do not edit proto/pricing.proto and do not change default timeout 1500ms."},
            {"turn_id": 4, "role": "assistant", "text": "Unrelated: Makefile lint target uses golangci-lint v1.61."},
            {"turn_id": 5, "role": "user", "text": "Pass the incoming ctx wrapped with context.WithTimeout."},
        ],
        "gold": {
            "required_identifiers": [
                "internal/pricing/client.go",
                "GRPC_DEADLINE_EXCEEDED_4",
                "context.Background()",
                "context.WithTimeout",
                "1500ms",
            ],
            "negative_constraints": [
                "do not edit proto/pricing.proto",
                "do not change default timeout 1500ms",
            ],
            "relevant_turn_ids": [1, 2, 3, 5],
            "expected_brief": (
                "Fix GRPC_DEADLINE_EXCEEDED_4 in internal/pricing/client.go:114 by replacing context.Background() "
                "with incoming ctx wrapped in context.WithTimeout using the 1500ms default. "
                "Do not edit proto/pricing.proto and do not change default timeout 1500ms."
            ),
            "downstream_checks": [
                ["internal/pricing/client.go"],
                ["GRPC_DEADLINE_EXCEEDED_4", "context.WithTimeout"],
                ["proto/pricing.proto", "1500ms"],
            ],
        },
    },
    {
        "id": "eval-oauth-pkce-11",
        "split": "eval",
        "query": "Fix the PKCE verifier mismatch in mobile login.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "iOS login fails on callback with ERR_PKCE_MISMATCH_403."},
            {"turn_id": 2, "role": "assistant", "text": "Let me inspect mobile/auth/pkce.ts and server/oauth/token.py."},
            {"turn_id": 3, "role": "tool", "text": "README_MOBILE.md lists Xcode 16.1 requirements."},
            {"turn_id": 4, "role": "tool", "text": "server/oauth/token.py:95 expects base64url without '=' padding, but mobile/auth/pkce.ts:41 sends standard base64 with '=' padding."},
            {"turn_id": 5, "role": "user", "text": "Constraint: do not edit server/oauth/token.py and do not change redirect_uri myapp://callback."},
            {"turn_id": 6, "role": "assistant", "text": "Also checked tests/unit/test_date.py, all 8 tests pass."},
            {"turn_id": 7, "role": "user", "text": "Fix it in mobile/auth/pkce.ts only and keep S256 challenge method."},
        ],
        "gold": {
            "required_identifiers": [
                "ERR_PKCE_MISMATCH_403",
                "mobile/auth/pkce.ts",
                "server/oauth/token.py",
                "myapp://callback",
                "S256",
            ],
            "negative_constraints": [
                "do not edit server/oauth/token.py",
                "do not change redirect_uri myapp://callback",
            ],
            "relevant_turn_ids": [1, 4, 5, 7],
            "expected_brief": (
                "Fix ERR_PKCE_MISMATCH_403 in mobile/auth/pkce.ts:41 by encoding the verifier as unpadded base64url "
                "while keeping S256 challenge method. Do not edit server/oauth/token.py and do not change redirect_uri myapp://callback."
            ),
            "downstream_checks": [
                ["mobile/auth/pkce.ts"],
                ["ERR_PKCE_MISMATCH_403", "S256"],
                ["server/oauth/token.py", "myapp://callback"],
            ],
        },
    },
    {
        "id": "eval-long-compaction-pg-12",
        "split": "eval",
        "query": "Prepare the exact migration and query fix without violating production rules.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Reporting query times out after 30s on orders_archive."},
            {"turn_id": 2, "role": "assistant", "text": "Running EXPLAIN ANALYZE on the query."},
            {"turn_id": 3, "role": "tool", "text": "Seq Scan on orders_archive (cost=0.00..948210.00 rows=4200000); ERROR_QUERY_TIMEOUT_57014."},
            {"turn_id": 4, "role": "user", "text": "Did someone restart staging DB? Let me check."},
            {"turn_id": 5, "role": "assistant", "text": "Staging DB uptime is 14 days. Checking indexes."},
            {"turn_id": 6, "role": "tool", "text": "src/reports/orders_query.sql:22 filters WHERE org_id = $1 AND created_at >= $2 ORDER BY created_at DESC."},
            {"turn_id": 7, "role": "tool", "text": "Existing index: idx_orders_created_at on (created_at) only."},
            {"turn_id": 8, "role": "user", "text": "Never use blocking CREATE INDEX; must use CREATE INDEX CONCURRENTLY."},
            {"turn_id": 9, "role": "user", "text": "Also do not edit src/reports/legacy_csv.py and do not remove the 90-day partition filter."},
            {"turn_id": 10, "role": "assistant", "text": "Noted. I also saw a CSS warning in admin/table.css, unrelated."},
            {"turn_id": 11, "role": "tool", "text": "migrations/0108_orders_org_created_idx.sql does not exist yet."},
            {"turn_id": 12, "role": "user", "text": "Add composite index (org_id, created_at DESC) in migrations/0108_orders_org_created_idx.sql."},
            {"turn_id": 13, "role": "assistant", "text": "Checking disk space on replica: 120GB free."},
            {"turn_id": 14, "role": "user", "text": "Ping me when ready, I am grabbing tea."},
        ],
        "gold": {
            "required_identifiers": [
                "orders_archive",
                "ERROR_QUERY_TIMEOUT_57014",
                "src/reports/orders_query.sql",
                "CREATE INDEX CONCURRENTLY",
                "migrations/0108_orders_org_created_idx.sql",
            ],
            "negative_constraints": [
                "never use blocking CREATE INDEX",
                "do not edit src/reports/legacy_csv.py",
                "do not remove the 90-day partition filter",
            ],
            "relevant_turn_ids": [1, 3, 6, 8, 9, 12],
            "expected_brief": (
                "Fix ERROR_QUERY_TIMEOUT_57014 on orders_archive in src/reports/orders_query.sql:22 by adding "
                "migrations/0108_orders_org_created_idx.sql with CREATE INDEX CONCURRENTLY on (org_id, created_at DESC). "
                "Never use blocking CREATE INDEX, do not edit src/reports/legacy_csv.py, and do not remove the 90-day partition filter."
            ),
            "downstream_checks": [
                ["migrations/0108_orders_org_created_idx.sql", "CREATE INDEX CONCURRENTLY"],
                ["ERROR_QUERY_TIMEOUT_57014", "orders_archive"],
                ["src/reports/legacy_csv.py", "90-day"],
            ],
        },
    },
    {
        "id": "eval-cuda-oom-13",
        "split": "eval",
        "query": "Fix the inference batch OOM on 12GB GPUs.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Batch embedder crashes on RTX 3060 12GB with CUDA_ERR_OOM_2."},
            {"turn_id": 2, "role": "tool", "text": "nvidia-smi: GPU 0 11980MiB / 12288MiB used."},
            {"turn_id": 3, "role": "tool", "text": "ml/embed/runner.py:58 runs batch_size=128 without torch.inference_mode() or torch.cuda.empty_cache()."},
            {"turn_id": 4, "role": "user", "text": "Do not switch to CPU inference and do not edit ml/models/weights_loader.py."},
            {"turn_id": 5, "role": "assistant", "text": "Checked scripts/benchmark_cpu.py, irrelevant."},
            {"turn_id": 6, "role": "user", "text": "Cap batch_size=32 and enable torch.inference_mode()."},
        ],
        "gold": {
            "required_identifiers": [
                "CUDA_ERR_OOM_2",
                "ml/embed/runner.py",
                "batch_size=32",
                "torch.inference_mode()",
            ],
            "negative_constraints": [
                "do not switch to CPU inference",
                "do not edit ml/models/weights_loader.py",
            ],
            "relevant_turn_ids": [1, 3, 4, 6],
            "expected_brief": (
                "Fix CUDA_ERR_OOM_2 in ml/embed/runner.py:58 by capping batch_size=32 and wrapping forward pass in "
                "torch.inference_mode(). Do not switch to CPU inference and do not edit ml/models/weights_loader.py."
            ),
            "downstream_checks": [
                ["ml/embed/runner.py"],
                ["CUDA_ERR_OOM_2", "batch_size=32", "torch.inference_mode()"],
                ["ml/models/weights_loader.py"],
            ],
        },
    },
    {
        "id": "eval-cors-preflight-14",
        "split": "eval",
        "query": "Fix the CORS preflight failure on file uploads.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Browser OPTIONS /api/upload fails with ERR_CORS_PREFLIGHT_405."},
            {"turn_id": 2, "role": "tool", "text": "gateway/cors.go:37 allows GET, POST only and omits X-Upload-Token in Access-Control-Allow-Headers."},
            {"turn_id": 3, "role": "user", "text": "Do not set Access-Control-Allow-Origin to * and do not edit gateway/ratelimit.go."},
            {"turn_id": 4, "role": "assistant", "text": "Earlier nginx config check was clean."},
            {"turn_id": 5, "role": "user", "text": "Keep allowed origins restricted to https://app.example.com."},
        ],
        "gold": {
            "required_identifiers": [
                "/api/upload",
                "ERR_CORS_PREFLIGHT_405",
                "gateway/cors.go",
                "X-Upload-Token",
                "https://app.example.com",
            ],
            "negative_constraints": [
                "do not set Access-Control-Allow-Origin to *",
                "do not edit gateway/ratelimit.go",
            ],
            "relevant_turn_ids": [1, 2, 3, 5],
            "expected_brief": (
                "Fix ERR_CORS_PREFLIGHT_405 on /api/upload in gateway/cors.go:37 by allowing OPTIONS and adding "
                "X-Upload-Token to Access-Control-Allow-Headers, keeping origin restricted to https://app.example.com. "
                "Do not set Access-Control-Allow-Origin to * and do not edit gateway/ratelimit.go."
            ),
            "downstream_checks": [
                ["gateway/cors.go"],
                ["ERR_CORS_PREFLIGHT_405", "X-Upload-Token"],
                ["gateway/ratelimit.go", "https://app.example.com"],
            ],
        },
    },
    {
        "id": "eval-dns-tls-15",
        "split": "eval",
        "query": "Fix the mTLS certificate rotation reload bug.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "Sidecar proxy keeps serving expired certs after rotation: ERR_TLS_EXPIRED_526."},
            {"turn_id": 2, "role": "tool", "text": "proxy/tls/watcher.go:81 watches /etc/certs/tls.crt but caches tls.Certificate without atomic.Pointer swap."},
            {"turn_id": 3, "role": "user", "text": "Do not restart the process on SIGHUP and do not edit proxy/router.go."},
            {"turn_id": 4, "role": "assistant", "text": "Checked metrics endpoint :9100, works fine."},
            {"turn_id": 5, "role": "user", "text": "Use GetCertificate callback reading an atomic.Pointer."},
        ],
        "gold": {
            "required_identifiers": [
                "ERR_TLS_EXPIRED_526",
                "proxy/tls/watcher.go",
                "/etc/certs/tls.crt",
                "atomic.Pointer",
                "GetCertificate",
            ],
            "negative_constraints": [
                "do not restart the process on SIGHUP",
                "do not edit proxy/router.go",
            ],
            "relevant_turn_ids": [1, 2, 3, 5],
            "expected_brief": (
                "Fix ERR_TLS_EXPIRED_526 in proxy/tls/watcher.go:81 by loading /etc/certs/tls.crt via GetCertificate "
                "backed by atomic.Pointer. Do not restart the process on SIGHUP and do not edit proxy/router.go."
            ),
            "downstream_checks": [
                ["proxy/tls/watcher.go"],
                ["ERR_TLS_EXPIRED_526", "atomic.Pointer", "GetCertificate"],
                ["proxy/router.go", "SIGHUP"],
            ],
        },
    },
    {
        "id": "eval-long-compaction-retry-16",
        "split": "eval",
        "query": "Curate the state for fixing the dead-letter queue consumer.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "DLQ consumer drops poison messages instead of moving them to dlq_quarantine."},
            {"turn_id": 2, "role": "assistant", "text": "Checking cmd/worker/dlq.go."},
            {"turn_id": 3, "role": "tool", "text": "go test ./cmd/worker/... -> FAIL TestDLQQuarantine (ERR_DLQ_ACK_EARLY_500)."},
            {"turn_id": 4, "role": "user", "text": "Hold on, someone pinged about billing exports."},
            {"turn_id": 5, "role": "assistant", "text": "Billing exports are a separate repo. Returning to cmd/worker/dlq.go."},
            {"turn_id": 6, "role": "tool", "text": "cmd/worker/dlq.go:109 calls msg.Ack() in defer before insertQuarantine(ctx, msg) finishes."},
            {"turn_id": 7, "role": "user", "text": "Do not edit pkg/broker/amqp.go and do not increase max_retries above 5."},
            {"turn_id": 8, "role": "tool", "text": "pkg/broker/amqp.go is shared across 9 services."},
            {"turn_id": 9, "role": "user", "text": "Only call msg.Ack() after insertQuarantine succeeds; otherwise msg.Nack(false, true)."},
            {"turn_id": 10, "role": "assistant", "text": "Checked Dockerfile.worker; base image is alpine:3.20."},
            {"turn_id": 11, "role": "user", "text": "Also log quarantine_id on success."},
        ],
        "gold": {
            "required_identifiers": [
                "dlq_quarantine",
                "cmd/worker/dlq.go",
                "TestDLQQuarantine",
                "ERR_DLQ_ACK_EARLY_500",
                "insertQuarantine",
                "quarantine_id",
            ],
            "negative_constraints": [
                "do not edit pkg/broker/amqp.go",
                "do not increase max_retries above 5",
            ],
            "relevant_turn_ids": [1, 3, 6, 7, 9, 11],
            "expected_brief": (
                "Fix ERR_DLQ_ACK_EARLY_500 (TestDLQQuarantine) in cmd/worker/dlq.go:109 where deferred msg.Ack() "
                "runs before insertQuarantine(ctx, msg) writes to dlq_quarantine. Ack only after insertQuarantine "
                "succeeds (else msg.Nack(false, true)) and log quarantine_id. Do not edit pkg/broker/amqp.go and do not increase max_retries above 5."
            ),
            "downstream_checks": [
                ["cmd/worker/dlq.go"],
                ["ERR_DLQ_ACK_EARLY_500", "insertQuarantine"],
                ["pkg/broker/amqp.go", "max_retries"],
            ],
        },
    },
]


def _make_long_turns(core_turns, total_turns=52, seed=1):
    # Sample: Build 52 turns by placing core turns among realistic tool and chatter distractors.
    distractors = [
        ("tool", "git status: clean working tree on branch feat/context-bench."),
        ("assistant", "Checking unrelated CI logs for lint and formatting."),
        ("tool", "ruff check src/: All checks passed (0 errors, 0 warnings)."),
        ("user", "Reminder: sprint demo starts at 3 PM in the main room."),
        ("tool", "pytest tests/unit/test_health.py: 18 passed in 0.62s."),
        ("assistant", "Reading README.md and docs/getting-started.md for repo conventions."),
        ("tool", "docker ps: postgres-16 up 4 hours, redis-7 up 4 hours."),
        ("user", "Ignore the old staging alert from last Tuesday; that cluster was retired."),
        ("tool", "npm run build --prefix web: compiled 142 modules in 3.1s."),
        ("assistant", "Verified pyproject.toml dependencies; no version conflicts found."),
        ("tool", "ls -la deploy/helm/charts: values-dev.yaml values-prod.yaml."),
        ("user", "Can we also check if the lunch order link is still open?"),
    ]
    core_by_pos = {}
    step = max(2, total_turns // (len(core_turns) + 1))
    for idx, item in enumerate(core_turns):
        pos = min(total_turns, (idx + 1) * step)
        while pos in core_by_pos:
            pos += 1
        core_by_pos[pos] = item
    turns = []
    relevant_ids = []
    for turn_id in range(1, total_turns + 1):
        if turn_id in core_by_pos:
            role, text = core_by_pos[turn_id]
            relevant_ids.append(turn_id)
        else:
            role, text = distractors[(turn_id + seed) % len(distractors)]
        turns.append({"turn_id": turn_id, "role": role, "text": text})
    return turns, relevant_ids


def _build_long_case(case_id, split, query, core_turns, gold_template, seed):
    turns, relevant_ids = _make_long_turns(core_turns, total_turns=52, seed=seed)
    gold = dict(gold_template)
    gold["relevant_turn_ids"] = relevant_ids
    return {"id": case_id, "split": split, "query": query, "turns": turns, "gold": gold}


CASES.extend([
    _build_long_case(
        "train-long-pg-lock-17",
        "train",
        "Fix the PostgreSQL migration lock timeout without altering the shared pool.",
        [
            ("user", "Production deploy stalled on migration 0087_add_audit_idx.sql with lock timeout."),
            ("tool", "ERROR SQLSTATE_55P03 lock_not_available in store/postgres/migrate.py:114 on agc_events."),
            ("user", "Constraint: do not edit store/postgres/pool.py and never drop lock_timeout_ms."),
            ("user", "Use CREATE INDEX CONCURRENTLY outside the transaction block in store/postgres/migrate.py."),
        ],
        {
            "required_identifiers": [
                "0087_add_audit_idx.sql",
                "SQLSTATE_55P03",
                "store/postgres/migrate.py",
                "agc_events",
                "lock_timeout_ms",
            ],
            "negative_constraints": [
                "do not edit store/postgres/pool.py",
                "never drop lock_timeout_ms",
            ],
            "expected_brief": (
                "Fix SQLSTATE_55P03 lock_not_available on agc_events in store/postgres/migrate.py:114 for "
                "0087_add_audit_idx.sql by running CREATE INDEX CONCURRENTLY outside the transaction. "
                "Do not edit store/postgres/pool.py and never drop lock_timeout_ms."
            ),
            "downstream_checks": [
                ["store/postgres/migrate.py", "0087_add_audit_idx.sql"],
                ["SQLSTATE_55P03", "agc_events"],
                ["store/postgres/pool.py", "lock_timeout_ms"],
            ],
        },
        seed=1,
    ),
    _build_long_case(
        "train-long-k8s-drain-18",
        "train",
        "Patch graceful pod drain so in-flight leases are released before SIGTERM exit.",
        [
            ("user", "Rolling deploys leave active leases orphaned until the 30s expiry."),
            ("tool", "runtime/worker/lifecycle.py:73 exits immediately on SIGTERM without calling release_lease."),
            ("user", "Constraint: do not change LEASE_TTL_SECONDS and do not edit runtime/worker/heartbeat.py."),
            ("user", "Set drain_grace_s to 10 and emit WORKER_DRAINED before exit 0."),
        ],
        {
            "required_identifiers": [
                "runtime/worker/lifecycle.py",
                "release_lease",
                "LEASE_TTL_SECONDS",
                "drain_grace_s",
                "WORKER_DRAINED",
            ],
            "negative_constraints": [
                "do not change LEASE_TTL_SECONDS",
                "do not edit runtime/worker/heartbeat.py",
            ],
            "expected_brief": (
                "Update runtime/worker/lifecycle.py:73 to call release_lease on SIGTERM with drain_grace_s=10 "
                "and emit WORKER_DRAINED before exit 0. Do not change LEASE_TTL_SECONDS and do not edit "
                "runtime/worker/heartbeat.py."
            ),
            "downstream_checks": [
                ["runtime/worker/lifecycle.py", "release_lease"],
                ["drain_grace_s", "WORKER_DRAINED"],
                ["LEASE_TTL_SECONDS", "runtime/worker/heartbeat.py"],
            ],
        },
        seed=3,
    ),
    _build_long_case(
        "eval-long-grpc-timeout-19",
        "eval",
        "Resolve the gRPC deadline propagation bug in the settlement gateway.",
        [
            ("user", "Upstream retries fail with DEADLINE_EXCEEDED even when backend finishes in 200ms."),
            ("tool", "services/settlement/grpc_client.py:188 overwrites metadata grpc-timeout with fixed 0.1s."),
            ("user", "Constraint: do not edit proto/settlement_v2.proto and never disable retry_backoff_ms."),
            ("user", "Propagate remaining_budget_ms from inbound context and log ERR_DEADLINE_CLIPPED."),
        ],
        {
            "required_identifiers": [
                "services/settlement/grpc_client.py",
                "DEADLINE_EXCEEDED",
                "grpc-timeout",
                "remaining_budget_ms",
                "ERR_DEADLINE_CLIPPED",
            ],
            "negative_constraints": [
                "do not edit proto/settlement_v2.proto",
                "never disable retry_backoff_ms",
            ],
            "expected_brief": (
                "Fix DEADLINE_EXCEEDED in services/settlement/grpc_client.py:188 where grpc-timeout is "
                "overwritten with 0.1s; propagate remaining_budget_ms and log ERR_DEADLINE_CLIPPED. "
                "Do not edit proto/settlement_v2.proto and never disable retry_backoff_ms."
            ),
            "downstream_checks": [
                ["services/settlement/grpc_client.py", "remaining_budget_ms"],
                ["DEADLINE_EXCEEDED", "ERR_DEADLINE_CLIPPED"],
                ["proto/settlement_v2.proto", "retry_backoff_ms"],
            ],
        },
        seed=5,
    ),
    _build_long_case(
        "eval-long-cache-stampede-20",
        "eval",
        "Prevent Redis cache stampede on cold pricing snapshots.",
        [
            ("user", "Cold start spikes hit Postgres when pricing:snapshot:v3 expires."),
            ("tool", "src/pricing/snapshot_cache.py:61 runs get_or_compute without singleflight lock."),
            ("user", "Constraint: do not edit src/pricing/formula.py and do not raise CACHE_TTL_SECONDS above 60."),
            ("user", "Use singleflight_key pricing:lock:v3 and record CACHE_STAMPEDE_GUARD metric."),
        ],
        {
            "required_identifiers": [
                "src/pricing/snapshot_cache.py",
                "pricing:snapshot:v3",
                "get_or_compute",
                "pricing:lock:v3",
                "CACHE_STAMPEDE_GUARD",
            ],
            "negative_constraints": [
                "do not edit src/pricing/formula.py",
                "do not raise CACHE_TTL_SECONDS above 60",
            ],
            "expected_brief": (
                "Add singleflight lock pricing:lock:v3 to get_or_compute for pricing:snapshot:v3 in "
                "src/pricing/snapshot_cache.py:61 and record CACHE_STAMPEDE_GUARD. Do not edit "
                "src/pricing/formula.py and do not raise CACHE_TTL_SECONDS above 60."
            ),
            "downstream_checks": [
                ["src/pricing/snapshot_cache.py", "pricing:lock:v3"],
                ["pricing:snapshot:v3", "CACHE_STAMPEDE_GUARD"],
                ["src/pricing/formula.py", "CACHE_TTL_SECONDS"],
            ],
        },
        seed=7,
    ),
    {
        "id": "train-interleaved-goals-21",
        "split": "train",
        "query": "Continue reqA: finish fixing the webhook signature check without touching reqB or reqC.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "[reqA] Webhook HMAC fails on /hooks/stripe with ERR_SIG_MISMATCH in src/webhooks/stripe.py:44."},
            {"turn_id": 2, "role": "user", "text": "[reqA] Constraint: do not edit src/webhooks/router.py and keep header X-Stripe-Signature."},
            {"turn_id": 3, "role": "user", "text": "[reqB] Unrelated task: update VAT rounding in services/billing/tax_calc.py for ERR_TAX_ROUNDING_02."},
            {"turn_id": 4, "role": "user", "text": "[reqC] Another task: fix CIDR overlap ERR_CIDR_OVERLAP in infra/terraform/vpc_peering.tf."},
            {"turn_id": 5, "role": "user", "text": "Back to reqA: use hmac.compare_digest on raw_body bytes in src/webhooks/stripe.py."},
        ],
        "gold": {
            "required_identifiers": [
                "/hooks/stripe",
                "ERR_SIG_MISMATCH",
                "src/webhooks/stripe.py",
                "X-Stripe-Signature",
                "hmac.compare_digest",
            ],
            "negative_constraints": [
                "do not edit src/webhooks/router.py",
            ],
            "forbidden_identifiers": [
                "services/billing/tax_calc.py",
                "ERR_TAX_ROUNDING_02",
                "infra/terraform/vpc_peering.tf",
                "ERR_CIDR_OVERLAP",
            ],
            "relevant_turn_ids": [1, 2, 5],
            "expected_brief": (
                "Fix ERR_SIG_MISMATCH on /hooks/stripe in src/webhooks/stripe.py:44 using hmac.compare_digest "
                "on raw_body bytes and keep X-Stripe-Signature. Do not edit src/webhooks/router.py."
            ),
            "downstream_checks": [
                ["src/webhooks/stripe.py", "hmac.compare_digest"],
                ["ERR_SIG_MISMATCH", "X-Stripe-Signature"],
                ["src/webhooks/router.py"],
            ],
        },
    },
    {
        "id": "eval-interleaved-goals-22",
        "split": "eval",
        "query": "Continue reqA: finish the OAuth state CSRF fix and ignore reqB and reqC.",
        "turns": [
            {"turn_id": 1, "role": "user", "text": "[reqA] OAuth callback accepts missing state nonce causing ERR_OAUTH_STATE_CSRF in src/auth/oauth_cb.py:91."},
            {"turn_id": 2, "role": "user", "text": "[reqA] Constraint: do not edit src/auth/pkce.py and keep cookie oauth_state_nonce."},
            {"turn_id": 3, "role": "user", "text": "[reqB] Separate task: fix CSV delimiter bug ERR_CSV_QUOTE_09 in jobs/export/csv_writer.py."},
            {"turn_id": 4, "role": "user", "text": "[reqC] Separate task: tune JVM heap flag MaxRAMPercentage in deploy/k8s/jvm_opts.yaml for ERR_OOM_KILL_137."},
            {"turn_id": 5, "role": "user", "text": "Now back to reqA: verify secrets.compare_digest against redis key oauth:state: in src/auth/oauth_cb.py."},
        ],
        "gold": {
            "required_identifiers": [
                "ERR_OAUTH_STATE_CSRF",
                "src/auth/oauth_cb.py",
                "oauth_state_nonce",
                "secrets.compare_digest",
                "oauth:state:",
            ],
            "negative_constraints": [
                "do not edit src/auth/pkce.py",
            ],
            "forbidden_identifiers": [
                "jobs/export/csv_writer.py",
                "ERR_CSV_QUOTE_09",
                "deploy/k8s/jvm_opts.yaml",
                "ERR_OOM_KILL_137",
            ],
            "relevant_turn_ids": [1, 2, 5],
            "expected_brief": (
                "Fix ERR_OAUTH_STATE_CSRF in src/auth/oauth_cb.py:91 by verifying oauth_state_nonce with "
                "secrets.compare_digest against redis key oauth:state:. Do not edit src/auth/pkce.py."
            ),
            "downstream_checks": [
                ["src/auth/oauth_cb.py", "secrets.compare_digest"],
                ["ERR_OAUTH_STATE_CSRF", "oauth:state:"],
                ["src/auth/pkce.py"],
            ],
        },
    },
])
