# Vocal ID Gatekeeper

> Voice biometric authentication system — like Face ID, but for your voice.

Enroll up to 5 voice profiles, then authenticate by speaking. When a matching voice is recognized, the door opens. Built with production practices: pretrained ECAPA-TDNN speaker embeddings, PostgreSQL + pgvector for similarity search, a full training pipeline for fine-tuning with ArcFace loss, and a clean Reflex-based UI.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│  Browser (Reflex UI)                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐  │
│  │   Enroll     │  │ Authenticate │  │   Manage       │  │
│  │   Page       │  │    Page      │  │   Profiles     │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬───────┘  │
│         │  MediaRecorder  │  JS Audio          │         │
└─────────┼─────────────────┼────────────────────┼─────────┘
          │                 │                    │
          ▼                 ▼                    ▼
┌──────────────────────────────────────────────────────────┐
│  Python Backend                                          │
│                                                          │
│  ┌─────────────────────────┐   ┌───────────────────────┐ │
│  │  Audio Processor        │   │  REST API (FastAPI)   │ │
│  │  - Decode (WAV/WebM)    │   │  POST /api/enroll     │ │
│  │  - Resample to 16kHz    │   │  POST /api/authenticate│ │
│  │  - Silero VAD           │   │  GET  /api/profiles   │ │
│  │  - Validate             │   │  DELETE /api/profiles  │ │
│  └──────────┬──────────────┘   └───────────────────────┘ │
│             ▼                                            │
│  ┌─────────────────────────┐   ┌───────────────────────┐ │
│  │  Voice Encoder          │   │  Door Controller      │ │
│  │  ECAPA-TDNN (SpeechBrain)│   │  (Simulated / GPIO   │ │
│  │  192-dim embeddings     │   │   / MQTT / REST)      │ │
│  └──────────┬──────────────┘   └───────────────────────┘ │
│             ▼                                            │
│  ┌─────────────────────────┐                             │
│  │  Similarity Engine      │                             │
│  │  Cosine similarity      │                             │
│  │  Threshold = 0.75       │                             │
│  └──────────┬──────────────┘                             │
│             ▼                                            │
│  ┌─────────────────────────┐                             │
│  │  PostgreSQL + pgvector  │                             │
│  │  Voice embeddings       │                             │
│  │  Auth logs              │                             │
│  └─────────────────────────┘                             │
└──────────────────────────────────────────────────────────┘
```

## Project Structure

```
Vocal-ID-Gatekeeper/
├── pyproject.toml                 # Dependencies & build config
├── rxconfig.py                    # Reflex configuration
├── docker-compose.yml             # PostgreSQL + pgvector + app
├── Dockerfile                     # Multi-stage build
├── alembic.ini                    # Migration config
├── alembic/                       # Database migrations
│   ├── env.py
│   └── versions/
├── assets/
│   └── recorder.js                # Browser audio recording (MediaRecorder API)
├── vocal_id_gatekeeper/
│   ├── config.py                  # Pydantic settings (env vars)
│   ├── vocal_id_gatekeeper.py     # Reflex app entry point
│   ├── core/
│   │   ├── audio_processor.py     # Decode, resample, VAD, validate
│   │   ├── voice_encoder.py       # ECAPA-TDNN embedding extraction
│   │   ├── similarity.py          # Cosine similarity + auth decision
│   │   └── door_controller.py     # Abstract + simulated door lock
│   ├── db/
│   │   ├── models.py              # SQLAlchemy models (VoiceProfile, AuthLog)
│   │   ├── session.py             # Async session factory
│   │   └── repository.py          # CRUD + pgvector nearest-neighbor search
│   ├── api/
│   │   └── routes.py              # FastAPI REST endpoints
│   ├── pages/
│   │   ├── enroll.py              # Voice enrollment UI
│   │   ├── authenticate.py        # Voice authentication UI
│   │   └── manage.py              # Profile management UI
│   ├── state/
│   │   ├── enroll_state.py        # Enrollment state management
│   │   ├── auth_state.py          # Authentication state management
│   │   └── manage_state.py        # Profile management state
│   └── training/
│       ├── data_prep.py           # Video → audio, speaker diarization
│       ├── dataset.py             # PyTorch Dataset with augmentation
│       ├── losses.py              # ArcFace loss implementation
│       ├── train.py               # Fine-tuning script
│       └── evaluate.py            # EER evaluation
├── scripts/
│   └── download_model.py          # Download pretrained ECAPA-TDNN
└── tests/
    ├── conftest.py
    ├── test_audio_processor.py
    ├── test_similarity.py
    ├── test_door_controller.py
    ├── test_losses.py
    └── test_api.py
```

## Quick Start

### Prerequisites

- Python 3.11+
- PostgreSQL 16+ with [pgvector](https://github.com/pgvector/pgvector) extension
- ffmpeg (for audio decoding)

### 1. Start PostgreSQL with pgvector

```bash
docker compose up db -d
```

### 2. Install dependencies

```bash
pip install -e ".[dev]"
```

### 3. Download the pretrained model

```bash
python scripts/download_model.py
```

### 4. Initialize the database

```bash
# Option A: Auto-create tables on startup (built-in)
# Option B: Use Alembic
alembic upgrade head
```

### 5. Run the app

```bash
reflex run
```

Open http://localhost:3000 in your browser.

### 6. Run the REST API standalone (optional)

```bash
uvicorn vocal_id_gatekeeper.api.routes:api_app --host 0.0.0.0 --port 8000
```

API docs at http://localhost:8000/api/docs

---

## Docker (full stack)

```bash
docker compose up --build
```

This starts PostgreSQL + pgvector and the application.

---

## Configuration

All settings are controlled via environment variables (prefix `VIG_`) or a `.env` file:

| Variable | Default | Description |
|---|---|---|
| `VIG_DATABASE_URL` | `postgresql+asyncpg://vocal:vocal@localhost:5432/vocal_id` | Async DB connection |
| `VIG_SIMILARITY_THRESHOLD` | `0.25` | Cosine distance threshold (lower = stricter) |
| `VIG_MAX_VOICE_PROFILES` | `5` | Maximum enrolled voice profiles |
| `VIG_ENROLLMENT_RECORDINGS` | `3` | Number of recordings per enrollment |
| `VIG_DOOR_CONTROLLER_TYPE` | `simulated` | Door controller backend |
| `VIG_DOOR_AUTO_CLOSE_SEC` | `5.0` | Auto-close delay (seconds) |
| `VIG_MODEL_SOURCE` | `speechbrain/spkrec-ecapa-voxceleb` | Pretrained model |

See `.env.example` for the full list.

---

## REST API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/enroll` | Enroll a voice (multipart: `label` + `audio` file) |
| `POST` | `/api/authenticate` | Authenticate a voice (multipart: `audio` file) |
| `GET` | `/api/profiles` | List all enrolled profiles |
| `DELETE` | `/api/profiles/{id}` | Delete a profile |
| `GET` | `/api/door/status` | Get door lock status |

### Examples

```bash
# Enroll
curl -X POST http://localhost:8000/api/enroll \
  -F "label=Alice" \
  -F "audio=@recording.wav"

# Authenticate
curl -X POST http://localhost:8000/api/authenticate \
  -F "audio=@test_voice.wav"

# List profiles
curl http://localhost:8000/api/profiles

# Delete profile
curl -X DELETE http://localhost:8000/api/profiles/1

# Door status
curl http://localhost:8000/api/door/status
```

---

## Training Pipeline

Fine-tune the ECAPA-TDNN model on custom speaker data for better accuracy in your environment.

### 1. Prepare data from videos

```python
from vocal_id_gatekeeper.training.data_prep import prepare_dataset_from_videos

# Extracts audio, runs speaker diarization, and saves per-speaker segments
speaker_files = prepare_dataset_from_videos(
    video_dir="raw_videos/",
    output_dir="training_data/",
    hf_token="hf_...",  # HuggingFace token for pyannote
)
```

### 2. Fine-tune with ArcFace loss

```bash
python -m vocal_id_gatekeeper.training.train training_data/ \
    --output-dir fine_tuned_model \
    --epochs 20 \
    --batch-size 32 \
    --lr 1e-4 \
    --margin 0.5
```

### 3. Evaluate (EER)

```python
from vocal_id_gatekeeper.training.evaluate import evaluate_directory

results = evaluate_directory("training_data/")
print(f"EER: {results['eer_pct']}%")
```

---

## How It Works

1. **Enrollment**: User records their voice 3 times. Each recording is preprocessed (resampled to 16kHz, silence removed via Silero VAD). The ECAPA-TDNN model extracts a 192-dimensional speaker embedding from each recording. The 3 embeddings are averaged and L2-normalized to create a robust voice profile, which is stored in PostgreSQL via pgvector.

2. **Authentication**: User speaks into the microphone. The audio goes through the same preprocessing and embedding pipeline. The resulting embedding is compared against all enrolled profiles using cosine similarity. If the best match has cosine distance ≤ 0.25 (similarity ≥ 0.75), access is granted and the door opens.

3. **Door Control**: An abstract `DoorController` interface supports pluggable backends. The included `SimulatedDoorController` logs actions and auto-closes after a configurable timeout. Implement `DoorController` for your hardware (GPIO relay, MQTT, REST webhook).

---

## Tests

```bash
# Unit tests (no DB required)
pytest tests/ -v

# With PostgreSQL running (for integration tests)
pytest tests/ -v --no-header
```

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| **ECAPA-TDNN** over WavLM/wav2vec2 | Purpose-built for speaker verification, 192-dim (smaller), ~25MB model, excellent OOB performance on VoxCeleb |
| **ArcFace loss** for fine-tuning | Best angular margin loss for discriminative embeddings; proven in face/speaker verification |
| **Cosine similarity ≥ 0.75** threshold | SpeechBrain's recommended threshold; configurable per deployment |
| **3 recordings per enrollment** | Averaged embedding is more robust against recording variance |
| **Silero VAD** | Torch-native, no C dependencies, fast and accurate |
| **pgvector** | Production-grade vector storage; no index needed for ≤5 profiles |
| **Simulated door controller** | Abstract interface allows drop-in hardware integration |

---

## Security Considerations

- **No anti-spoofing in v1**: A recording of someone's voice could bypass authentication. Production deployments should add liveness detection.
- **No TLS by default**: Use a reverse proxy (nginx, Caddy) for HTTPS in production.
- **Embeddings are biometric data**: Treat the database as sensitive. Use encryption at rest.
- **Rate limiting**: Not included. Add via middleware or reverse proxy for production.

---

## License

MIT