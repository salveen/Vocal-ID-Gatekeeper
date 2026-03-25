# Vocal ID Gatekeeper

Voice biometric authentication system — like Face ID, but for your voice.

Enroll up to 5 voice profiles, then authenticate by speaking. When a matching voice is recognized, the door opens. Uses pretrained ECAPA-TDNN speaker embeddings, PostgreSQL + pgvector for similarity search, and includes a training pipeline for fine-tuning with ArcFace loss.

---

## Project Structure

```
Vocal-ID-Gatekeeper/
├── requirements.txt               # Python dependencies
├── rxconfig.py                    # Reflex configuration
├── docker-compose.yml             # PostgreSQL + pgvector
├── assets/
│   └── recorder.js                # Browser audio recording
├── vocal_id_gatekeeper/
│   ├── config.py                  # Hardcoded settings
│   ├── vocal_id_gatekeeper.py     # Reflex app entry point
│   ├── core/
│   │   ├── audio_processor.py     # Decode, resample, VAD, validate
│   │   ├── voice_encoder.py       # ECAPA-TDNN embedding extraction
│   │   ├── similarity.py          # Cosine similarity + auth decision
│   │   └── door_controller.py     # Simulated door lock
│   ├── db/
│   │   ├── models.py              # SQLAlchemy models (VoiceProfile, AuthLog)
│   │   ├── session.py             # Async session factory
│   │   └── repository.py          # CRUD + pgvector nearest-neighbor search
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
└── scripts/
    └── download_model.py          # Download pretrained ECAPA-TDNN
```

## Setup

### Prerequisites

- Python 3.11+
- Docker (for PostgreSQL + pgvector)
- ffmpeg (`brew install ffmpeg` on macOS)

### 1. Start the database

```bash
docker compose up -d
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the pretrained model

```bash
python scripts/download_model.py
```

### 4. Run the app

```bash
reflex run
```

Open http://localhost:3000. Tables are created automatically on first startup.

---

## How It Works

1. **Enrollment**: Record your voice 3 times. Each recording is preprocessed (resampled to 16kHz, silence removed via Silero VAD). The ECAPA-TDNN model extracts a 192-dim speaker embedding from each. The 3 embeddings are averaged and L2-normalized, then stored in PostgreSQL via pgvector.

2. **Authentication**: Speak into the mic. Same preprocessing + embedding pipeline. The embedding is compared against all enrolled profiles using cosine similarity. If cosine distance ≤ 0.25 (similarity ≥ 0.75), access is granted.

3. **Door Control**: A simulated door controller logs open/close actions and auto-closes after 5 seconds.

---

## Training Pipeline

Fine-tune the ECAPA-TDNN model on custom speaker data.

### 1. Prepare data from videos

```python
from vocal_id_gatekeeper.training.data_prep import prepare_dataset_from_videos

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

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| **ECAPA-TDNN** | Purpose-built for speaker verification, 192-dim embeddings, ~25MB model |
| **ArcFace loss** | Best angular margin loss for discriminative speaker embeddings |
| **Cosine similarity ≥ 0.75** | SpeechBrain's recommended threshold |
| **3 recordings per enrollment** | Averaged embedding is more robust |
| **Silero VAD** | Torch-native, no C dependencies, fast and accurate |
| **pgvector** | Vector similarity search in PostgreSQL |