class Settings:
    # Database
    database_url = "postgresql+asyncpg://vocal:vocal@localhost:5432/vocal_id"

    # Voice encoder
    model_source = "speechbrain/spkrec-ecapa-voxceleb"
    model_cache_dir = "pretrained_models/spkrec-ecapa-voxceleb"
    embedding_dim = 192

    # Fine-tuned projection head (trained by training.ipynb).
    # Loaded on top of the frozen pretrained backbone when the file exists
    # and use_fine_tuned is True. Unsets `use_fine_tuned` to disable.
    fine_tuned_checkpoint = "fine_tuned_model/best_model.pt"
    use_fine_tuned = True
    encoder_version = "ecapa-voxceleb+proj-v1"  # bump this when retraining the head

    # Audio processing
    sample_rate = 16000
    min_speech_duration_sec = 1.5
    max_audio_duration_sec = 30.0
    vad_threshold = 0.5

    # Authentication
    similarity_threshold = 0.25  # cosine distance; similarity = 1 - distance
    max_voice_profiles = 5
    enrollment_recordings = 3

    # Door controller
    door_auto_close_sec = 5.0


settings = Settings()
