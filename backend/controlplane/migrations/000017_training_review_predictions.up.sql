ALTER TABLE control_training_review_frames
  ADD COLUMN IF NOT EXISTS prediction_source jsonb;
