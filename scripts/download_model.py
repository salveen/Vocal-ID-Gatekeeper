"""Download the pretrained ECAPA-TDNN model from SpeechBrain."""

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_DIR = "pretrained_models/spkrec-ecapa-voxceleb"


def main():
    logger.info("Downloading model: %s", MODEL_SOURCE)

    from speechbrain.inference.speaker import SpeakerRecognition

    model = SpeakerRecognition.from_hparams(source=MODEL_SOURCE, savedir=MODEL_DIR)
    logger.info("Model downloaded and cached successfully.")

    import torch
    test_wav = torch.randn(1, 16000)
    embedding = model.encode_batch(test_wav)
    logger.info("Embedding shape: %s (expected [1, 1, 192])", list(embedding.shape))


if __name__ == "__main__":
    main()
