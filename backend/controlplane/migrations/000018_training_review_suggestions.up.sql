ALTER TABLE control_training_review_frames ADD COLUMN IF NOT EXISTS suggestion jsonb;
CREATE INDEX IF NOT EXISTS control_training_review_jobs ON control_training_jobs (model_key, owner_user_id, created_at DESC) WHERE params ? 'review_pool_digest';
