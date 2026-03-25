"""Download the pretrained ECAPA-TDNN model from SpeechBrain."""

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    from vocal_id_gatekeeper.config import settings

    logger.info("Downloading model: %s", settings.model_source)
    logger.info("Cache directory: %s", settings.model_cache_dir)

    from speechbrain.inference.speaker import SpeakerRecognition

    model = SpeakerRecognition.from_hparams(
        source=settings.model_source,
        savedir=settings.model_cache_dir,
    )
    logger.info("Model downloaded and cached successfully.")

    # Quick sanity check
    import torch

    test_wav = torch.randn(1, 16000)
    embedding = model.encode_batch(test_wav)
    logger.info("Embedding shape: %s (expected [1, 1, 192])", list(embedding.shape))


if __name__ == "__main__":
    main()
