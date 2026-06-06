"""CTC training loop (speechocean762 bootstrap).

Config-driven (configs/train.yaml). Uses accelerate (fp16), gradient
checkpointing, gradient accumulation, and
`torch.nn.CTCLoss(blank=0, zero_infinity=True)`. The encoder is frozen for
`freeze_encoder_steps`, then unfrozen. Logs to TensorBoard, evaluates PER on the
test split each epoch, and saves the best checkpoint.

Run (from repo root):
  python -m train.training.trainer --config train/configs/train.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from train.models.decoder import decode_ids
from train.models.whisper_ctc import WhisperCTC
from train.preprocessing.vocab import load_vocab
from train.training.datamodule import build_dataloaders
from train.training.metrics import phoneme_error_rate


def _split_targets(targets: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    flat = targets.cpu().tolist()
    out, offset = [], 0
    for length in lengths.tolist():
        out.append(flat[offset : offset + length])
        offset += length
    return out


@torch.no_grad()
def evaluate(model, loader, vocab: dict, blank_id: int) -> float:
    model.eval()
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    for batch in loader:
        logits = model(batch["input_features"])
        preds = logits.argmax(-1).cpu().tolist()
        lengths = batch["input_lengths"].cpu().tolist()
        # Decode only the real (unpadded) frames, matching inference.
        hyps.extend(decode_ids(seq[:n], blank_id) for seq, n in zip(preds, lengths))
        refs.extend(_split_targets(batch["targets"], batch["target_lengths"]))
    model.train()
    return phoneme_error_rate(refs, hyps, vocab)


def save_checkpoint(path: Path, accelerator, model, vocab: dict, cfg) -> None:
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    torch.save(
        {
            "model_state": unwrapped.state_dict(),
            "model_name": cfg.model.name,
            "num_classes": vocab["num_classes"],
        },
        path,
    )


def train(cfg) -> None:
    accelerator = Accelerator(
        mixed_precision="fp16" if cfg.training.fp16 else "no",
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
    )
    vocab = load_vocab(cfg.data.vocab_path)
    blank_id = cfg.training.blank_id

    model = WhisperCTC(
        model_name=cfg.model.name,
        num_classes=vocab["num_classes"],
        gradient_checkpointing=cfg.model.gradient_checkpointing,
    )

    # Phase 2: warm-start from a prior checkpoint (e.g. the Phase 1 best) so
    # native-data training continues rather than restarting from the bare encoder.
    init_from = cfg.training.get("init_from", None)
    if init_from and Path(init_from).exists():
        ckpt = torch.load(init_from, map_location="cpu")
        if ckpt["num_classes"] != vocab["num_classes"]:
            raise ValueError(
                f"init_from class count {ckpt['num_classes']} != vocab "
                f"{vocab['num_classes']}; vocab changed since that checkpoint."
            )
        model.load_state_dict(ckpt["model_state"])
        print(f"Warm-started from {init_from}")

    train_loader, eval_loader = build_dataloaders(cfg, vocab)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    steps_per_epoch = len(train_loader) // cfg.training.gradient_accumulation_steps
    total_steps = max(1, steps_per_epoch * cfg.training.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, cfg.training.warmup_steps, total_steps
    )

    model, optimizer, train_loader, eval_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, eval_loader, scheduler
    )
    ctc_loss = torch.nn.CTCLoss(blank=blank_id, zero_infinity=cfg.training.zero_infinity)

    writer = (
        SummaryWriter(cfg.logging.tensorboard_dir)
        if accelerator.is_main_process
        else None
    )
    accelerator.unwrap_model(model).freeze_encoder(cfg.model.freeze_encoder_steps > 0)

    output_dir = Path(cfg.training.output_dir)
    global_step = 0
    best_per = float("inf")

    for epoch in range(cfg.training.epochs):
        model.train()
        progress = tqdm(
            train_loader,
            disable=not accelerator.is_main_process,
            desc=f"epoch {epoch + 1}/{cfg.training.epochs}",
        )
        for batch in progress:
            # Unfreeze the encoder once the warmup window has elapsed.
            unwrapped = accelerator.unwrap_model(model)
            if global_step >= cfg.model.freeze_encoder_steps and unwrapped.encoder_frozen:
                unwrapped.freeze_encoder(False)

            with accelerator.accumulate(model):
                logits = model(batch["input_features"])  # [B, T, V]
                log_probs = logits.log_softmax(-1).transpose(0, 1)  # [T, B, V]
                loss = ctc_loss(
                    log_probs,
                    batch["targets"],
                    batch["input_lengths"],
                    batch["target_lengths"],
                )
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if writer and global_step % cfg.logging.log_every == 0:
                    writer.add_scalar("train/loss", loss.item(), global_step)
                    writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                    progress.set_postfix(loss=f"{loss.item():.3f}")

        per = evaluate(model, eval_loader, vocab, blank_id)
        if accelerator.is_main_process:
            print(f"[epoch {epoch + 1}] PER = {per:.4f}")
            if writer:
                writer.add_scalar("eval/per", per, global_step)
            if per < best_per:
                best_per = per
                save_checkpoint(output_dir / "best.pt", accelerator, model, vocab, cfg)
                print(f"  new best PER {best_per:.4f} -> saved best.pt")

    save_checkpoint(output_dir / "last.pt", accelerator, model, vocab, cfg)
    if writer:
        writer.close()
    accelerator.print(f"Done. best PER = {best_per:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WhisperCTC on speechocean762.")
    parser.add_argument("--config", default="train/configs/train.yaml")
    args = parser.parse_args()
    train(OmegaConf.load(args.config))


if __name__ == "__main__":
    main()
