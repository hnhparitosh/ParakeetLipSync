"""CTC + frame-CE training loop.

Config-driven (see `configs/`). Uses accelerate (fp16),
gradient checkpointing, gradient accumulation, and:

  * `torch.nn.CTCLoss(blank=0, zero_infinity=True)` — the sequence objective.
  * optional frame-level `CrossEntropyLoss` from MFA `phone_spans`
    (`training.frame_ce_weight`) — the direct boundary/identity signal. Frames
    outside phone spans (silence, padding) use `ignore_index=-100`.
  * optional 10 ms output (`model.output_hop_ms: 10`), halving the timing
    quantisation floor.

Model selection uses the **speaker-disjoint dev split**, never test. Each epoch
logs PER split into substitution/deletion/insertion, median refined phone
duration, posterior calibration on **real (unpadded) frames**, and — when
`data.aligned_dev_dirs` is configured — boundary precision/recall/F1@20 ms and
mean boundary error vs MFA pseudo-gold.

Run (from repo root):
  python -m train.training.trainer --config train/configs/train.yaml
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from train.exports.export_onnx import export_onnx
from train.models.decoder import decode_ids, greedy_ctc_collapse, refine_segments
from train.models.whisper_ctc import WhisperCTC
from train.preprocessing.vocab import load_vocab
from train.training.datamodule import IGNORE_INDEX, build_dataloaders
from train.training.metrics import (
    boundary_abs_errors,
    boundary_prf,
    per_breakdown,
    phoneme_error_rate,
    posterior_stats,
)

#: Below this mean predictive entropy (nats) the model is considered
#: memorised/overconfident. Padded logits can score near 0.07; after slicing to
#: real frames healthy models sit around 0.3-1.0.
ENTROPY_WARN_NATS = 0.1


def _split_targets(targets: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    flat = targets.cpu().tolist()
    out, offset = [], 0
    for length in lengths.tolist():
        out.append(flat[offset : offset + length])
        offset += length
    return out


def _real_frame_logits(logits: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """Concatenate only the non-padded frames of a [B, T, V] logits tensor."""
    real = [seq[:n] for seq, n in zip(logits, lengths) if n > 0]
    if not real:
        return logits[:0]
    return torch.cat(real, dim=0)


@torch.no_grad()
def evaluate(model, loader, vocab: dict, blank_id: int, hop_ms: int = 20) -> dict:
    """PER + per-error-type breakdown + calibration + refined phone duration."""
    model.eval()
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    durations_ms: list[float] = []
    post_batches = 0
    entropy_sum = 0.0
    max_post_sum = 0.0
    for batch in loader:
        if batch["target_lengths"].numel() == 0:
            continue  # collator dropped every clip in this batch
        logits = model(batch["input_features"])
        lengths = batch["input_lengths"].cpu().tolist()
        preds = logits.argmax(-1).cpu().tolist()
        # Decode only the real (unpadded) frames, matching inference.
        hyps.extend(decode_ids(seq[:n], blank_id) for seq, n in zip(preds, lengths))
        refs.extend(_split_targets(batch["targets"], batch["target_lengths"]))

        # Calibration on real frames only — padded blank frames otherwise drag
        # entropy to ~0.02 nats and make the memorisation warning meaningless.
        if post_batches % 8 == 0:
            stats = posterior_stats(_real_frame_logits(logits, lengths))
            entropy_sum += stats["mean_entropy_nats"]
            max_post_sum += stats["mean_max_posterior"]
        post_batches += 1

        # Median phone duration after refinement (spike detector).
        for seq, n in zip(preds, lengths):
            segs = greedy_ctc_collapse(seq[:n], blank_id)
            refined = refine_segments(segs, n)
            durations_ms.extend((e - s) * hop_ms for _, s, e in refined)
    model.train()

    durations_ms.sort()
    median_ms = durations_ms[len(durations_ms) // 2] if durations_ms else 0.0
    n_stats = max(1, (post_batches + 7) // 8)
    out = {
        "per": phoneme_error_rate(refs, hyps, vocab),
        "median_phone_ms": median_ms,
        "mean_entropy": entropy_sum / n_stats,
        "mean_max_posterior": max_post_sum / n_stats,
    }
    out.update(per_breakdown(refs, hyps, vocab))
    return out


@torch.no_grad()
def evaluate_aligned(
    model,
    loader,
    vocab: dict,
    blank_id: int,
    hop_ms: int = 20,
) -> dict:
    """PER + boundary metrics on held-out MFA-aligned utterances."""
    model.eval()
    symbols = vocab["symbols"]
    frame_duration = hop_ms / 1000.0
    refs: list[list[int]] = []
    hyps: list[list[int]] = []
    argmax_errors: list[float] = []
    mid_errors: list[float] = []
    ref_boundaries: list[float] = []
    hyp_argmax_boundaries: list[float] = []
    hyp_mid_boundaries: list[float] = []
    durations_ms: list[float] = []

    for batch in loader:
        if batch["target_lengths"].numel() == 0:
            continue
        logits = model(batch["input_features"])
        lengths = batch["input_lengths"].cpu().tolist()
        preds = logits.argmax(-1).cpu().tolist()
        hyps.extend(decode_ids(seq[:n], blank_id) for seq, n in zip(preds, lengths))
        refs.extend(_split_targets(batch["targets"], batch["target_lengths"]))

        for i, (seq, n) in enumerate(zip(preds, lengths)):
            segs = greedy_ctc_collapse(seq[:n], blank_id)
            refined = refine_segments(segs, n)
            durations_ms.extend((e - s) * hop_ms for _, s, e in refined)
            hyp_symbols = [symbols[tok] for tok, _, _ in segs]
            argmax_spans = [
                [s * frame_duration, e * frame_duration] for _, s, e in segs
            ]
            mid_spans = [
                [s * frame_duration, e * frame_duration] for _, s, e in refined
            ]
            phones = batch["phones"][i]
            spans = batch["phone_spans"][i]
            if not spans:
                continue
            argmax_errors.extend(
                boundary_abs_errors(phones, spans, hyp_symbols, argmax_spans)
            )
            mid_errors.extend(
                boundary_abs_errors(phones, spans, hyp_symbols, mid_spans)
            )
            ref_boundaries.extend(float(span[0]) for span in spans)
            hyp_argmax_boundaries.extend(
                s * frame_duration for _, s, _ in segs
            )
            hyp_mid_boundaries.extend(
                s * frame_duration for _, s, _ in refined
            )
    model.train()

    def _mean(xs: list[float]) -> float:
        return 1000.0 * sum(xs) / len(xs) if xs else float("nan")

    prf_argmax = boundary_prf(ref_boundaries, hyp_argmax_boundaries, 0.02)
    prf_mid = boundary_prf(ref_boundaries, hyp_mid_boundaries, 0.02)
    durations_ms.sort()
    return {
        "per": phoneme_error_rate(refs, hyps, vocab),
        "boundary_err_argmax_ms": _mean(argmax_errors),
        "boundary_err_midpoint_ms": _mean(mid_errors),
        "boundary_f1_argmax": prf_argmax["f1"],
        "boundary_p_argmax": prf_argmax["precision"],
        "boundary_r_argmax": prf_argmax["recall"],
        "boundary_f1_midpoint": prf_mid["f1"],
        "boundary_p_midpoint": prf_mid["precision"],
        "boundary_r_midpoint": prf_mid["recall"],
        "median_phone_ms": durations_ms[len(durations_ms) // 2] if durations_ms else 0.0,
        "n_boundary_pairs": float(len(argmax_errors)),
    }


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
            "output_hop_ms": unwrapped.output_hop_ms,
        },
        path,
    )


def load_checkpoint(model: WhisperCTC, init_from: str, vocab: dict) -> None:
    """Warm-start, tolerating the new 10 ms upsampler missing from old ckpts."""
    ckpt = torch.load(init_from, map_location="cpu")
    if ckpt["num_classes"] != vocab["num_classes"]:
        raise ValueError(
            f"init_from class count {ckpt['num_classes']} != vocab "
            f"{vocab['num_classes']}; vocab changed since that checkpoint."
        )
    ckpt_hop = int(ckpt.get("output_hop_ms", 20))
    if ckpt_hop != model.output_hop_ms:
        print(
            f"Warm-start hop {ckpt_hop} ms -> model hop {model.output_hop_ms} ms; "
            "new upsampler weights will be randomly initialised."
        )
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError:
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        allowed_missing = {k for k in missing if k.startswith("upsample.")}
        if set(missing) - allowed_missing or unexpected:
            raise
        print(f"Warm-started with new modules: {sorted(allowed_missing)}")
    print(f"Warm-started from {init_from}")


def _make_scheduler(name: str, optimizer, warmup: int, total_steps: int):
    """LR schedule by config key: 'linear' (legacy) or 'cosine' (recommended —
    linear-to-zero over a short run leaves the last epochs learning nothing)."""
    if name == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
    return get_linear_schedule_with_warmup(optimizer, warmup, total_steps)


def train(cfg, export_onnx_path: str | None = None) -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    accelerator = Accelerator(
        mixed_precision="fp16" if cfg.training.fp16 else "no",
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
    )
    vocab = load_vocab(cfg.data.vocab_path)
    blank_id = cfg.training.blank_id
    hop_ms = int(cfg.model.get("output_hop_ms", 20))

    model = WhisperCTC(
        model_name=cfg.model.name,
        num_classes=vocab["num_classes"],
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        dropout=cfg.model.get("dropout", 0.0),
        attention_dropout=cfg.model.get("attention_dropout", 0.0),
        activation_dropout=cfg.model.get("activation_dropout", 0.0),
        output_hop_ms=hop_ms,
    )

    # Warm-start from a prior checkpoint so training continues rather than
    # restarting from the pretrained encoder.
    init_from = cfg.training.get("init_from", None)
    if init_from:
        if Path(init_from).exists():
            load_checkpoint(model, init_from, vocab)
        else:
            print(
                f"WARNING: init_from={init_from} does not exist; training from "
                "the pretrained encoder instead."
            )

    train_loader, dev_loader, test_loader, aligned_dev_loader = build_dataloaders(
        cfg, vocab
    )

    # Differential LR: the pretrained encoder is fine-tuned an order of
    # magnitude more gently than the randomly-initialised head. Unfreezing at
    # peak LR previously produced a transient CTC blank-collapse (93% deletions)
    # when the encoder was first unfrozen at step 500.
    encoder_lr = float(
        cfg.training.get("encoder_learning_rate", cfg.training.learning_rate)
    )
    encoder_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = AdamW(
        [
            {"params": encoder_params, "lr": encoder_lr},
            {"params": head_params, "lr": cfg.training.learning_rate},
        ],
        weight_decay=cfg.training.weight_decay,
    )
    steps_per_epoch = max(1, len(train_loader) // cfg.training.gradient_accumulation_steps)
    total_steps = max(1, steps_per_epoch * cfg.training.epochs)
    scheduler = _make_scheduler(
        cfg.training.get("scheduler", "linear"),
        optimizer,
        cfg.training.warmup_steps,
        total_steps,
    )

    model, optimizer, train_loader, dev_loader, test_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, dev_loader, test_loader, scheduler
    )
    if aligned_dev_loader is not None:
        aligned_dev_loader = accelerator.prepare(aligned_dev_loader)

    ctc_loss = torch.nn.CTCLoss(blank=blank_id, zero_infinity=cfg.training.zero_infinity)
    ctc_weight = float(cfg.training.get("ctc_weight", 1.0))
    frame_ce_weight = float(cfg.training.get("frame_ce_weight", 0.0))
    max_grad_norm = float(cfg.training.get("max_grad_norm", 1.0))
    frame_ce_loss = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    writer = (
        SummaryWriter(cfg.logging.tensorboard_dir)
        if accelerator.is_main_process
        else None
    )
    accelerator.unwrap_model(model).freeze_encoder(cfg.model.freeze_encoder_steps > 0)

    output_dir = Path(cfg.training.output_dir)
    promote_best = cfg.training.get("promote_best", None)
    global_step = 0
    best_dev_per = float("inf")
    warned_entropy = False

    for epoch in range(cfg.training.epochs):
        model.train()
        progress = tqdm(
            train_loader,
            disable=not accelerator.is_main_process,
            desc=f"epoch {epoch + 1}/{cfg.training.epochs}",
        )
        for batch in progress:
            if batch["target_lengths"].numel() == 0:
                continue  # whole batch dropped by the collator's guards

            # Unfreeze the encoder once the warmup window has elapsed.
            unwrapped = accelerator.unwrap_model(model)
            if global_step >= cfg.model.freeze_encoder_steps and unwrapped.encoder_frozen:
                unwrapped.freeze_encoder(False)

            with accelerator.accumulate(model):
                logits = model(batch["input_features"])  # [B, T, V]
                log_probs = logits.log_softmax(-1).transpose(0, 1)  # [T, B, V]
                ctc = ctc_loss(
                    log_probs,
                    batch["targets"],
                    batch["input_lengths"],
                    batch["target_lengths"],
                )
                loss = ctc_weight * ctc
                frame_ce = None
                if frame_ce_weight > 0 and "frame_targets" in batch:
                    ft = batch["frame_targets"]
                    if (ft != IGNORE_INDEX).any():
                        frame_ce = frame_ce_loss(
                            logits.reshape(-1, logits.shape[-1]),
                            ft.reshape(-1),
                        )
                        loss = loss + frame_ce_weight * frame_ce
                accelerator.backward(loss)
                if max_grad_norm and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if writer and global_step % cfg.logging.log_every == 0:
                    writer.add_scalar("train/ctc_loss", ctc.item(), global_step)
                    if frame_ce is not None:
                        writer.add_scalar("train/frame_ce", frame_ce.item(), global_step)
                    writer.add_scalar("train/loss", loss.item(), global_step)
                    writer.add_scalar("train/lr", max(scheduler.get_last_lr()), global_step)
                    postfix = {"loss": f"{loss.item():.3f}"}
                    if frame_ce is not None:
                        postfix["ce"] = f"{frame_ce.item():.3f}"
                    progress.set_postfix(postfix)

        # --- epoch evaluation: dev decides best.pt, test is reported only ---
        dev = evaluate(model, dev_loader, vocab, blank_id, hop_ms)
        test = evaluate(model, test_loader, vocab, blank_id, hop_ms) if writer else dev
        aligned = (
            evaluate_aligned(model, aligned_dev_loader, vocab, blank_id, hop_ms)
            if aligned_dev_loader is not None and writer
            else None
        )

        if accelerator.is_main_process:
            print(
                f"[epoch {epoch + 1}] dev PER = {dev['per']:.4f} "
                f"(sub {dev['sub']:.3f} / del {dev['del']:.3f} / ins {dev['ins']:.3f}) "
                f"| test PER = {test['per']:.4f} "
                f"| median phone {dev['median_phone_ms']:.0f} ms "
                f"| entropy {dev['mean_entropy']:.2f} nats"
            )
            if aligned is not None:
                print(
                    f"          aligned dev PER = {aligned['per']:.4f} "
                    f"| boundary F1@20ms = midpoint {aligned['boundary_f1_midpoint']:.3f} "
                    f"/ argmax {aligned['boundary_f1_argmax']:.3f} "
                    f"| boundary err = midpoint {aligned['boundary_err_midpoint_ms']:.1f} ms "
                    f"(n={int(aligned['n_boundary_pairs'])})"
                )
            if writer:
                for split, tag in ((dev, "dev"), (test, "test")):
                    writer.add_scalar(f"eval/{tag}_per", split["per"], global_step)
                    for k in ("sub", "del", "ins"):
                        writer.add_scalar(f"eval/{tag}_{k}", split[k], global_step)
                writer.add_scalar("eval/median_phone_ms", dev["median_phone_ms"], global_step)
                writer.add_scalar("eval/mean_entropy", dev["mean_entropy"], global_step)
                writer.add_scalar("eval/mean_max_posterior", dev["mean_max_posterior"], global_step)
                if aligned is not None:
                    for k, v in aligned.items():
                        if k != "n_boundary_pairs":
                            writer.add_scalar(f"aligned_dev/{k}", v, global_step)

            if dev["mean_entropy"] < ENTROPY_WARN_NATS and not warned_entropy:
                warned_entropy = True
                print(
                    f"  WARNING: mean posterior entropy {dev['mean_entropy']:.3f} nats "
                    f"< {ENTROPY_WARN_NATS} — the model is memorising (over-confident). "
                    "Add dropout/SpecAugment or more data before training longer."
                )

            if dev["per"] < best_dev_per:
                best_dev_per = dev["per"]
                best_path = output_dir / "best.pt"
                save_checkpoint(best_path, accelerator, model, vocab, cfg)
                print(f"  new best dev PER {best_dev_per:.4f} -> saved {best_path}")
                if promote_best:
                    Path(promote_best).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_path, promote_best)
                    print(f"  promoted best.pt -> {promote_best}")

    save_checkpoint(output_dir / "last.pt", accelerator, model, vocab, cfg)

    onnx_path = export_onnx_path or cfg.training.get("export_onnx", None)
    if onnx_path and accelerator.is_main_process:
        best_path = output_dir / "best.pt"
        export_onnx(best_path if best_path.exists() else output_dir / "last.pt", onnx_path)

    if writer:
        writer.close()
    accelerator.print(
        f"Done. best dev PER = {best_dev_per:.4f} (test PER of that epoch is "
        "the number to report, not the best test epoch)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WhisperCTC on CTC + frame CE.")
    parser.add_argument("--config", default="train/configs/train.yaml")
    parser.add_argument(
        "--export-onnx",
        default=None,
        metavar="PATH",
        help="Export the best checkpoint to ONNX at this path after training.",
    )
    args = parser.parse_args()
    train(OmegaConf.load(args.config), export_onnx_path=args.export_onnx)


if __name__ == "__main__":
    main()
