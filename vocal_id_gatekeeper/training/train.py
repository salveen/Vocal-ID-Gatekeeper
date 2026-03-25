"""Fine-tune ECAPA-TDNN with ArcFace loss on custom speaker data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from vocal_id_gatekeeper.training.dataset import SpeakerDataset
from vocal_id_gatekeeper.training.losses import ArcFaceLoss

logger = logging.getLogger(__name__)


class SpeakerEncoder(nn.Module):
    """Wraps the SpeechBrain ECAPA-TDNN feature extractor for fine-tuning."""

    def __init__(self, model_source: str, savedir: str) -> None:
        super().__init__()
        from speechbrain.inference.speaker import SpeakerRecognition

        self.base_model = SpeakerRecognition.from_hparams(
            source=model_source, savedir=savedir
        )
        # Freeze most layers, fine-tune only the last few
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Unfreeze the embedding layer and the last TDNN block
        for name, param in self.base_model.named_parameters():
            if "embedding_model" in name:
                param.requires_grad = True

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Extract embeddings from waveforms.

        Args:
            waveforms: (batch, time) raw audio at 16kHz.

        Returns:
            (batch, 192) L2-normalized embeddings.
        """
        with torch.set_grad_enabled(self.training):
            embeddings = self.base_model.encode_batch(waveforms)
        # Shape: (batch, 1, 192) → (batch, 192)
        embeddings = embeddings.squeeze(1)
        return nn.functional.normalize(embeddings, dim=1)


def train(
    data_dir: str,
    output_dir: str = "fine_tuned_model",
    model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
    model_cache: str = "pretrained_models/spkrec-ecapa-voxceleb",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    margin: float = 0.5,
    scale: float = 30.0,
    val_split: float = 0.1,
    device: str | None = None,
) -> Path:
    """Fine-tune the ECAPA-TDNN model on custom speaker data.

    Args:
        data_dir: Directory with speaker subdirectories containing WAV files.
        output_dir: Where to save the fine-tuned model.
        model_source: SpeechBrain pretrained model source.
        model_cache: Local cache directory.
        epochs: Number of training epochs.
        batch_size: Batch size.
        lr: Learning rate.
        margin: ArcFace angular margin.
        scale: ArcFace logit scale.
        val_split: Fraction of data for validation.
        device: "cuda", "mps", or "cpu". Auto-detected if None.

    Returns:
        Path to the saved model checkpoint.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    logger.info("Using device: %s", device)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Dataset
    full_dataset = SpeakerDataset(data_dir, augment=True)
    num_speakers = full_dataset.num_speakers
    logger.info("Dataset: %d samples, %d speakers", len(full_dataset), num_speakers)

    if num_speakers < 2:
        raise ValueError("Need at least 2 speakers for contrastive learning.")

    val_size = max(1, int(len(full_dataset) * val_split))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # Model
    encoder = SpeakerEncoder(model_source, model_cache).to(device)
    criterion = ArcFaceLoss(
        embedding_dim=192, num_classes=num_speakers, margin=margin, scale=scale
    ).to(device)

    # Optimizer — only optimize unfrozen encoder params + ArcFace weights
    trainable_params = [
        {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": lr},
        {"params": criterion.parameters(), "lr": lr * 10},  # higher LR for classification head
    ]
    optimizer = torch.optim.AdamW(trainable_params, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # --- Train ---
        encoder.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for waveforms, labels in train_loader:
            waveforms = waveforms.to(device)
            labels = labels.to(device)

            embeddings = encoder(waveforms)
            loss = criterion(embeddings, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * waveforms.size(0)

            # Accuracy
            with torch.no_grad():
                w = nn.functional.normalize(criterion.weight, dim=1)
                logits = nn.functional.linear(embeddings, w)
                preds = logits.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)

        scheduler.step()
        train_loss /= train_total
        train_acc = train_correct / train_total * 100

        # --- Validate ---
        encoder.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for waveforms, labels in val_loader:
                waveforms = waveforms.to(device)
                labels = labels.to(device)

                embeddings = encoder(waveforms)
                loss = criterion(embeddings, labels)
                val_loss += loss.item() * waveforms.size(0)

                w = nn.functional.normalize(criterion.weight, dim=1)
                logits = nn.functional.linear(embeddings, w)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1) * 100

        logger.info(
            "Epoch %d/%d — Train Loss: %.4f Acc: %.1f%% — Val Loss: %.4f Acc: %.1f%%",
            epoch, epochs, train_loss, train_acc, val_loss, val_acc,
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = output_path / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state_dict": encoder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "num_speakers": num_speakers,
                },
                ckpt_path,
            )
            logger.info("  → Saved best model (val_loss=%.4f)", val_loss)

    # Save final model
    final_path = output_path / "final_model.pt"
    torch.save(
        {
            "epoch": epochs,
            "encoder_state_dict": encoder.state_dict(),
            "num_speakers": num_speakers,
        },
        final_path,
    )
    logger.info("Training complete. Best val loss: %.4f", best_val_loss)
    return output_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Fine-tune ECAPA-TDNN for speaker verification")
    parser.add_argument("data_dir", help="Directory with speaker subdirectories")
    parser.add_argument("--output-dir", default="fine_tuned_model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=30.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        scale=args.scale,
        device=args.device,
    )


if __name__ == "__main__":
    main()
