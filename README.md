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
├── data_preparation.ipynb         # Video → per-speaker audio segments
├── training.ipynb                 # Fine-tune ECAPA-TDNN with ArcFace loss
├── evaluation.ipynb               # Compute EER and plot results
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
│   └── state/
│       ├── enroll_state.py        # Enrollment state management
│       ├── auth_state.py          # Authentication state management
│       └── manage_state.py        # Profile management state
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

## Training Pipeline (Notebooks)

The training pipeline lives in three Jupyter notebooks in the project root. Open them in VS Code or JupyterLab and run cell by cell.

| Notebook | What it does |
|---|---|
| **data_preparation.ipynb** | Takes raw videos, extracts audio with ffmpeg, runs speaker diarization (pyannote), and splits into per-speaker WAV segments |
| **training.ipynb** | Loads the segments, builds a PyTorch Dataset with augmentation, fine-tunes ECAPA-TDNN using ArcFace loss, saves the best checkpoint |
| **evaluation.ipynb** | Computes speaker embeddings, generates same/different speaker pairs, calculates Equal Error Rate (EER), and plots score distributions + ROC curve |

Each notebook has settings at the top (paths, hyperparameters) — edit those to match your setup, then run all cells.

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