from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ECPN MLEEP weights to a fixed 512x512 ONNX model")
    parser.add_argument("--weights", type=Path, help="Override the checkpoint for the selected model")
    parser.add_argument("--output", type=Path, help="Override the ONNX export path")
    parser.add_argument("--multi", action="store_true", help="Export the seven-image/21-channel model")
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import timm

    model_root = Path(__file__).resolve().parent / "backend" / "models" / "ecpn"
    weights_name = "MLEEP(multi-inputs).pth" if args.multi else "MLEEP(max-input).pth"
    output_name = "MLEEP-multi.onnx" if args.multi else "MLEEP-single.onnx"
    weights = args.weights or model_root / weights_name
    output = args.output or model_root / output_name
    sys.path.insert(0, str(model_root))
    from model.model_CSv2 import MLEEP

    original_create_model = timm.create_model

    def create_model_without_download(*model_args, **model_kwargs):
        model_kwargs["pretrained"] = False
        return original_create_model(*model_args, **model_kwargs)

    timm.create_model = create_model_without_download
    try:
        model = MLEEP(cuda_num=0, multi_inputs=args.multi, upsample_type="Transpose-conv", decoder_type="Bidecoder")
    finally:
        timm.create_model = original_create_model
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    class ProbabilityModel(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, value):
            return torch.sigmoid(self.inner(value)[-1])

    channels = 21 if args.multi else 3
    example = torch.zeros(1, channels, 512, 512, dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            ProbabilityModel(model),
            example,
            str(output),
            input_names=["image"],
            output_names=["probability"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"Exported {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
