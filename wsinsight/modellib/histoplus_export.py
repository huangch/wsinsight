"""Export an authorized local HistoPLUS checkpoint as a WSInsight model bundle."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import torch


class SwiGLU(torch.nn.Module):
    """Pure-PyTorch twin of ``xformers.ops.SwiGLU`` with packed ``w12`` weights.

    Keeps checkpoint keys identical and traces to plain ``aten`` ops, so the
    export works without xformers and the bundle has no xformers dependency.
    """

    def __init__(self, in_features, hidden_features, out_features=None, bias=True):
        super().__init__()
        out_features = out_features or in_features
        self.w12 = torch.nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = torch.nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(torch.nn.functional.silu(x1) * x2)


def _provide_swiglu_without_xformers() -> None:
    if "xformers.ops" in sys.modules or importlib.util.find_spec("xformers"):
        return
    package = ModuleType("xformers")
    ops = ModuleType("xformers.ops")
    ops.SwiGLU = SwiGLU
    package.ops = ops
    sys.modules["xformers"] = package
    sys.modules["xformers.ops"] = ops


def export_bundle(weights: Path, output: Path, magnification: str) -> None:
    """Use upstream model construction only at export time."""
    if not weights.is_file():
        raise FileNotFoundError(f"HistoPLUS checkpoint not found: {weights}")
    if output.exists():
        raise FileExistsError(f"Choose a new model bundle directory: {output}")

    _provide_swiglu_without_xformers()
    from histoplus.helpers.constants import INFERENCE_TILE_OVERLAP
    from histoplus.helpers.constants import INFERENCE_TILE_SIZE
    from histoplus.helpers.hub import histoplus_cellvit_segmentor_20x
    from histoplus.helpers.hub import histoplus_cellvit_segmentor_40x

    variant = {
        "20x": histoplus_cellvit_segmentor_20x,
        "40x": histoplus_cellvit_segmentor_40x,
    }[magnification]
    size = INFERENCE_TILE_SIZE
    class_names = [variant.class_mapping[i] for i in range(len(variant.class_mapping))]
    # Use the factory, not the pretrained wrapper, so no Hub loader is invoked.
    model = variant.module_fn(
        variant.class_mapping,
        variant.mpp,
        variant.output_layers,
        variant.train_image_size,
        size,
    )
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    example = torch.rand(1, 3, size, size)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, strict=False)
        batch = torch.rand(2, 3, size, size)
        predictions = traced(batch)
        counts = {"np": 2, "hv": 2, "tp": len(class_names)}
        for name, channels in counts.items():
            if predictions[name].shape != (2, channels, size, size):
                raise ValueError(
                    f"Invalid HistoPLUS output for {name}: {predictions[name].shape}"
                )
        torch.testing.assert_close(predictions, model(batch))

    external_ops = [
        op
        for op in torch.jit.export_opnames(traced)
        if not op.startswith(("aten::", "prim::"))
    ]
    if external_ops:
        raise ValueError(
            f"TorchScript would require non-PyTorch operators: {', '.join(external_ops)}"
        )

    config = {
        "spec_version": "1.0",
        "architecture": "histoplus",
        "num_classes": len(class_names),
        "class_names": class_names,
        "patch_size_pixels": size,
        "spacing_um_px": variant.mpp,
        "transform": [
            {"name": "Resize", "arguments": {"size": size}},
            {"name": "ToTensor"},
            {
                "name": "Normalize",
                "arguments": {"mean": variant.mean, "std": variant.std},
            },
        ],
        "object_based": True,
        "object_detection": {"name": "end2end"},
        # HistoPLUS emits full-tile maps; blend shared pixels rather than
        # declaring a cropped output, which would shrink the prediction maps.
        "halo_size_pixels": 0,
        "overlap_size_pixels": 2 * INFERENCE_TILE_OVERLAP,
        "mixed_precision": False,
        "stain_normalization": False,
    }
    output.mkdir(parents=True)
    traced.save(str(output / "torchscript_model.pt"))
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--magnification", choices=("20x", "40x"), required=True)
    args = parser.parse_args()
    try:
        export_bundle(args.weights, args.output, args.magnification)
    except ImportError as exc:
        parser.exit(
            1,
            f"Install HistoPLUS and its dependencies in the export environment: {exc}\n",
        )
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        parser.exit(1, f"HistoPLUS checkpoint export failed: {exc}\n")


if __name__ == "__main__":
    main()
