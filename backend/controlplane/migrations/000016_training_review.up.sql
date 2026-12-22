CREATE TABLE IF NOT EXISTS control_training_review_frames (
  frame_id text PRIMARY KEY,
  model_key text NOT NULL REFERENCES control_training_models(model_key),
  resource_id text NOT NULL REFERENCES control_resources(resource_id) ON DELETE CASCADE,
  owner_user_id text NOT NULL,
  source_name text NOT NULL,
  source_sha256 text NOT NULL,
  width integer NOT NULL CHECK (width > 0),
  height integer NOT NULL CHECK (height > 0),
  provenance text NOT NULL,
  proposals jsonb NOT NULL DEFAULT '[]',
  annotations jsonb NOT NULL DEFAULT '[]',
  status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'complete')),
  revision bigint NOT NULL DEFAULT 1 CHECK (revision > 0),
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (owner_user_id, model_key, source_sha256)
);
CREATE INDEX IF NOT EXISTS control_training_review_owner_idx
  ON control_training_review_frames(owner_user_id, model_key, created_at, frame_id);
CREATE TABLE IF NOT EXISTS control_training_review_receipts (
  frame_id text NOT NULL REFERENCES control_training_review_frames(frame_id) ON DELETE CASCADE,
  mutation_id text NOT NULL,
  request_hash text NOT NULL,
  receipt jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (frame_id, mutation_id)
);
