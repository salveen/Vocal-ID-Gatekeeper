class Settings:
    # Database
    database_url = "postgresql+asyncpg://vocal:vocal@localhost:5432/vocal_id"

    # Voice encoder
    model_source = "speechbrain/spkrec-ecapa-voxceleb"
    model_cache_dir = "pretrained_models/spkrec-ecapa-voxceleb"
    embedding_dim = 192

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
