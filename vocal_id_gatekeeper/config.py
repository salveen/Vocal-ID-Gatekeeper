from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VIG_",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # Database
    database_url: str = "postgresql+asyncpg://vocal:vocal@localhost:5432/vocal_id"
    database_url_sync: str = "postgresql://vocal:vocal@localhost:5432/vocal_id"

    # Voice encoder
    model_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    model_cache_dir: str = "pretrained_models/spkrec-ecapa-voxceleb"
    embedding_dim: int = 192

    # Audio processing
    sample_rate: int = 16000
    min_speech_duration_sec: float = 1.5
    max_audio_duration_sec: float = 30.0
    vad_threshold: float = 0.5

    # Authentication
    similarity_threshold: float = 0.25  # cosine distance; similarity = 1 - distance
    max_voice_profiles: int = 5
    enrollment_recordings: int = 3

    # Door controller
    door_controller_type: str = "simulated"  # "simulated" | "mqtt" | "rest" | "gpio"
    door_auto_close_sec: float = 5.0

    # API
    api_prefix: str = "/api"


settings = Settings()
