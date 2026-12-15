-- Multi-tenant schema. Every tenant table carries brand_id and is guarded by row-level security keyed on the
-- transaction-local setting app.brand_id, which the API sets from the signed request token. Application code
-- runs as lml_app, which owns nothing and cannot bypass RLS. The simulator's hidden ground truth lives in the
-- sim schema, which lml_app cannot read.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$ BEGIN
  CREATE ROLE lml_app NOLOGIN;
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE SCHEMA IF NOT EXISTS sim;

CREATE OR REPLACE FUNCTION app_brand() RETURNS int LANGUAGE sql STABLE AS
$$ SELECT NULLIF(current_setting('app.brand_id', true), '')::int $$;

CREATE TABLE IF NOT EXISTS brands (
  id                serial PRIMARY KEY,
  slug              text UNIQUE NOT NULL,
  name              text NOT NULL,
  vertical          text NOT NULL,
  salt              text NOT NULL,
  messaging_platform text NOT NULL,
  voice             jsonb NOT NULL DEFAULT '{}',  -- tone, signature words, call to action, avoided and banned phrases
  budget_per_member numeric(10,4),          -- weekly discount budget per ML-arm member, set from the rules period
  created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS offers (
  id           serial PRIMARY KEY,
  brand_id     int NOT NULL REFERENCES brands(id),
  code         text NOT NULL,
  title        text NOT NULL,
  value_phrase text NOT NULL,
  offer_type   text NOT NULL,              -- amount_off, percent_off, free_item, bogo, points_multiplier
  amount       numeric(8,2),
  percent      int,
  threshold    numeric(8,2),
  multiplier   int,
  items        text[] NOT NULL DEFAULT '{}',
  exclusions   text,
  face_value   numeric(8,2) NOT NULL,       -- expected discount cost of one redemption
  eligibility  jsonb NOT NULL DEFAULT '{}',
  rules_role   text,                        -- which RFM segment the business-as-usual rules give it to
  active       boolean NOT NULL DEFAULT true,
  UNIQUE (brand_id, code)
);

CREATE TABLE IF NOT EXISTS catalog_items (
  id        serial PRIMARY KEY,
  brand_id  int NOT NULL REFERENCES brands(id),
  name      text NOT NULL,
  price     numeric(8,2) NOT NULL,
  active    boolean NOT NULL DEFAULT true,
  UNIQUE (brand_id, name)
);

CREATE TABLE IF NOT EXISTS members (
  id             bigserial PRIMARY KEY,
  brand_id       int NOT NULL REFERENCES brands(id),
  member_key     text NOT NULL,             -- per-brand salted hash of the loyalty ID; no names or contact data
  joined_week    int NOT NULL,
  app_user       boolean NOT NULL,
  email_engaged  boolean NOT NULL,
  morning_share  real NOT NULL,
  UNIQUE (brand_id, member_key)
);
CREATE INDEX IF NOT EXISTS members_brand ON members (brand_id);

CREATE TABLE IF NOT EXISTS holdout_assignments (
  brand_id   int NOT NULL REFERENCES brands(id),
  member_id  bigint NOT NULL REFERENCES members(id),
  label      text NOT NULL,
  arm        text NOT NULL CHECK (arm IN ('ml', 'rules', 'no_offer')),
  assigned_week int NOT NULL,
  PRIMARY KEY (member_id, label)
);
CREATE INDEX IF NOT EXISTS holdout_brand ON holdout_assignments (brand_id, label);

-- Weekly transaction aggregate per member (the warehouse table the loyalty feed lands in).
CREATE TABLE IF NOT EXISTS member_weeks (
  brand_id   int NOT NULL,
  member_id  bigint NOT NULL,
  week       int NOT NULL,
  visits     int NOT NULL,
  margin     numeric(10,2) NOT NULL,        -- gross margin before discounts
  discount   numeric(10,2) NOT NULL,
  redeemed   boolean NOT NULL,
  PRIMARY KEY (brand_id, week, member_id)
);
CREATE INDEX IF NOT EXISTS member_weeks_member ON member_weeks (member_id, week);

CREATE TABLE IF NOT EXISTS models (
  id            serial PRIMARY KEY,
  brand_id      int NOT NULL REFERENCES brands(id),
  version       text NOT NULL,
  kind          text NOT NULL,              -- uplift or naive
  trained_week  int NOT NULL,
  n_train_rows  int NOT NULL,
  offer_codes   text[] NOT NULL,
  features      text[] NOT NULL,
  margin_model  text NOT NULL,              -- LightGBM model string
  redeem_model  text NOT NULL,
  status        text NOT NULL DEFAULT 'candidate',  -- candidate, live, rejected, retired
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (brand_id, version)
);

CREATE TABLE IF NOT EXISTS decisions (
  brand_id       int NOT NULL,
  member_id      bigint NOT NULL,
  week           int NOT NULL,
  arm            text NOT NULL,             -- ml, rules, no_offer, pre_program
  offer_id       int REFERENCES offers(id), -- null means no offer
  rules_offer_id int REFERENCES offers(id), -- what the rules would have sent, logged for every member
  explored       boolean NOT NULL DEFAULT false,
  propensity     real,                      -- logged only for explored decisions
  policy         text NOT NULL,             -- rules, explore, model:<version>, none
  predicted_incr real,
  expected_cost  real,
  features       real[],                    -- logged at decision time for explored rows, the training set
  PRIMARY KEY (brand_id, week, member_id)
);
CREATE INDEX IF NOT EXISTS decisions_explored ON decisions (brand_id, week) WHERE explored;

CREATE TABLE IF NOT EXISTS gate_runs (
  id                 serial PRIMARY KEY,
  brand_id           int NOT NULL REFERENCES brands(id),
  week               int NOT NULL,
  candidate_version  text NOT NULL,
  incumbent          text NOT NULL,
  n_eval_rows        int NOT NULL,
  dr_candidate       real NOT NULL,
  dr_incumbent       real NOT NULL,
  diff               real NOT NULL,
  ci_low             real NOT NULL,
  ci_high            real NOT NULL,
  promoted           boolean NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS allocations (
  brand_id       int NOT NULL,
  week           int NOT NULL,
  policy         text NOT NULL,
  lambda         real NOT NULL,
  budget         real NOT NULL,
  expected_spend real NOT NULL,
  n_members      int NOT NULL,
  offer_counts   jsonb NOT NULL,
  PRIMARY KEY (brand_id, week)
);

CREATE TABLE IF NOT EXISTS export_batches (
  id         serial PRIMARY KEY,
  brand_id   int NOT NULL,
  week       int NOT NULL,
  platform   text NOT NULL,
  path       text NOT NULL,
  n_rows     int NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (brand_id, week)
);

CREATE TABLE IF NOT EXISTS readouts (
  id          serial PRIMARY KEY,
  brand_id    int NOT NULL,
  as_of_week  int NOT NULL,
  payload     jsonb NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS brand_docs (
  id        serial PRIMARY KEY,
  brand_id  int NOT NULL REFERENCES brands(id),
  kind      text NOT NULL,                  -- voice_guide, catalog, legal, past_campaign
  title     text NOT NULL,
  body      text NOT NULL
);

CREATE TABLE IF NOT EXISTS doc_chunks (
  id          serial PRIMARY KEY,
  brand_id    int NOT NULL,
  doc_id      int NOT NULL REFERENCES brand_docs(id),
  chunk_index int NOT NULL,
  kind        text NOT NULL,
  text        text NOT NULL,
  embedding   vector(256) NOT NULL,
  tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS doc_chunks_tsv ON doc_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS doc_chunks_brand ON doc_chunks (brand_id);

CREATE TABLE IF NOT EXISTS campaigns (
  id          serial PRIMARY KEY,
  brand_id    int NOT NULL,
  offer_id    int NOT NULL REFERENCES offers(id),
  audience    text NOT NULL,
  channels    text[] NOT NULL,
  send_date   date NOT NULL,
  notes       text NOT NULL DEFAULT '',
  created_at  timestamptz NOT NULL DEFAULT now(),
  approved_at timestamptz
);

CREATE TABLE IF NOT EXISTS drafts (
  id               serial PRIMARY KEY,
  brand_id         int NOT NULL,
  campaign_id      int NOT NULL REFERENCES campaigns(id),
  prompt_version   text NOT NULL,
  provider         text NOT NULL,
  attempts         int NOT NULL,
  payload          jsonb NOT NULL,
  attempt_log      jsonb NOT NULL,          -- failures of each attempt, so a retry is auditable
  checks_passed    boolean NOT NULL,
  judge            jsonb NOT NULL,
  retrieved        jsonb NOT NULL,
  status           text NOT NULL,           -- ready, flagged, approved
  latency_ms       int NOT NULL,
  cost_usd         numeric(10,5) NOT NULL,
  approved_payload jsonb,
  edit_distance    int,
  first_pass       boolean,
  created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS alerts (
  id         serial PRIMARY KEY,
  brand_id   int NOT NULL,
  kind       text NOT NULL,
  detail     jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_log (
  id       bigserial PRIMARY KEY,
  brand_id int NOT NULL,
  actor    text NOT NULL,
  action   text NOT NULL,
  detail   jsonb NOT NULL,
  at       timestamptz NOT NULL DEFAULT now()
);

-- Platform-level evaluation tables (not tenant data; lml_app has no grant on them).
CREATE TABLE IF NOT EXISTS judge_labels (
  id          serial PRIMARY KEY,
  brand_id    int NOT NULL REFERENCES brands(id),
  offer_id    int NOT NULL REFERENCES offers(id),
  payload     jsonb NOT NULL,
  labels      jsonb NOT NULL                -- marketer pass/fail per criterion
);

CREATE TABLE IF NOT EXISTS judge_calibrations (
  id             serial PRIMARY KEY,
  rubric_version text NOT NULL,
  criterion      text NOT NULL,
  kappa          real NOT NULL,
  agreement      real NOT NULL,
  n              int NOT NULL,
  automated      boolean NOT NULL,
  run_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS golden_briefs (
  id        serial PRIMARY KEY,
  brand_id  int NOT NULL REFERENCES brands(id),
  offer_id  int NOT NULL REFERENCES offers(id),
  audience  text NOT NULL,
  tag       text NOT NULL,
  notes     text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id               serial PRIMARY KEY,
  prompt_version   text NOT NULL,
  provider         text NOT NULL,
  n                int NOT NULL,
  hard_pass_rate   real NOT NULL,
  judge_pass_rate  real NOT NULL,
  p95_latency_s    real NOT NULL,
  cost_per_draft   real NOT NULL,
  run_at           timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_results (
  run_id     int NOT NULL REFERENCES eval_runs(id),
  brief_id   int NOT NULL REFERENCES golden_briefs(id),
  attempts   int NOT NULL,
  hard_pass  boolean NOT NULL,
  judge_pass boolean NOT NULL,
  failures   jsonb NOT NULL,
  latency_s  real NOT NULL,
  cost_usd   real NOT NULL,
  PRIMARY KEY (run_id, brief_id)
);

CREATE TABLE IF NOT EXISTS gate_decisions (
  id          serial PRIMARY KEY,
  candidate   text NOT NULL,
  incumbent   text NOT NULL,
  passed      boolean NOT NULL,
  detail      jsonb NOT NULL,
  run_at      timestamptz NOT NULL DEFAULT now()
);

-- Simulator ground truth: latent traits the models never see.
CREATE TABLE IF NOT EXISTS sim.member_traits (
  member_id        bigint PRIMARY KEY,
  brand_id         int NOT NULL,
  base_rate        real NOT NULL,           -- visits per week without offers
  margin_per_visit real NOT NULL,
  sensitivity      real NOT NULL
);

-- Row-level security on every tenant table.
DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['offers','catalog_items','members','holdout_assignments','member_weeks','models',
                           'decisions','gate_runs','allocations','export_batches','readouts','brand_docs',
                           'doc_chunks','campaigns','drafts','alerts','audit_log'] LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON %I', t);
    EXECUTE format('CREATE POLICY tenant_isolation ON %I USING (brand_id = app_brand()) WITH CHECK (brand_id = app_brand())', t);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON %I TO lml_app', t);
  END LOOP;
END $$;

ALTER TABLE brands ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON brands;
CREATE POLICY tenant_isolation ON brands USING (id = app_brand());
GRANT SELECT ON brands TO lml_app;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO lml_app;
REVOKE ALL ON SCHEMA sim FROM lml_app;

-- The copy guard needs to know whether a draft names another brand's product without giving the tenant role
-- the other catalogs. This function runs as the owner and returns only names that already appear in the text.
CREATE OR REPLACE FUNCTION catalog_mentions(copy_text text)
RETURNS TABLE (name text, own_brand boolean, active boolean)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS
$$ SELECT c.name, c.brand_id = app_brand(), c.active
     FROM catalog_items c
    WHERE position(lower(c.name) IN lower(copy_text)) > 0 $$;
REVOKE ALL ON FUNCTION catalog_mentions(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION catalog_mentions(text) TO lml_app;
