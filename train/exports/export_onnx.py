"""Export a trained Whisper-CTC checkpoint to ONNX.

Run:
    uv run --project train python -m train.exports.export_onnx \
        --checkpoint train/checkpoints/phase2_l2/best.pt \
        --output train/checkpoints/phase2_l2/model.onnx

The exported graph maps ``input_features`` [batch, 80, 3000] (16 kHz log-mel,
30 s window) to ``logits`` [batch, T, num_classes], where T is 1500 for a
20 ms checkpoint or 3000 for a 10 ms checkpoint.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch

from train.models.whisper_ctc import WhisperCTC

SAMPLE_RATE = 16000
INPUT_FEATURES = 80
INPUT_FRAMES = 3000


def export_onnx(
    checkpoint: str | Path,
    output: str | Path,
    opset: int = 17,
    validate: bool = True,
    model_id: str | None = None,
) -> Path:
    """Export ``checkpoint`` to ``output`` and return the output path."""
    checkpoint = Path(checkpoint)
    output = Path(output)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    output.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hop_ms = int(ckpt.get("output_hop_ms", 20))
    model = WhisperCTC(
        model_name=ckpt["model_name"],
        num_classes=ckpt["num_classes"],
        output_hop_ms=hop_ms,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, INPUT_FEATURES, INPUT_FRAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            (dummy,),
            str(output),
            input_names=["input_features"],
            output_names=["logits"],
            dynamic_axes={
                "input_features": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # Attach inference metadata used by the app.
    import onnx

    proto = onnx.load(str(output))
    meta = {
        "model_name": str(ckpt["model_name"]),
        "num_classes": str(int(ckpt["num_classes"])),
        "output_hop_ms": str(hop_ms),
        "blank_id": "0",
        "sample_rate": str(SAMPLE_RATE),
        "input_frames": str(INPUT_FRAMES),
    }
    if model_id:
        meta["model_id"] = model_id
    existing = {p.key: p for p in proto.metadata_props}
    for key, value in meta.items():
        if key in existing:
            existing[key].value = value
        else:
            prop = proto.metadata_props.add()
            prop.key, prop.value = key, value
    onnx.save(proto, str(output))

    if validate:
        _validate(output, model, dummy, hop_ms, ckpt["num_classes"])
    print(f"Exported ONNX ({hop_ms} ms): {output}")
    return output


def _validate(path: Path, model: WhisperCTC, dummy: torch.Tensor, hop_ms: int, num_classes: int) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping ONNX parity check")
        return
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {"input_features": dummy.numpy()})[0]
    with torch.no_grad():
        ref = model(dummy).numpy()
    expected_t = 1500 if hop_ms == 20 else 3000
    if out.shape != (1, expected_t, num_classes):
        raise RuntimeError(f"unexpected ONNX output shape {out.shape}")
    diff = float(np.max(np.abs(out - ref)))
    if diff > 1e-3:
        raise RuntimeError(f"ONNX parity failed: max abs diff {diff}")
    print(f"ONNX parity ok: max abs diff {diff:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Whisper-CTC to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-validate", action="store_true")
    parser.add_argument("--model-id", default=None, help="Release model name metadata.")
    args = parser.parse_args()
    export_onnx(
        args.checkpoint,
        args.output,
        opset=args.opset,
        validate=not args.skip_validate,
        model_id=args.model_id,
    )


if __name__ == "__main__":
    main()
