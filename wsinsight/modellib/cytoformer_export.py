"""Export an authorized local CytoFormer checkpoint as a WSInsight crop-classifier bundle.

CytoFormer classifies one nucleus at a time from a 56 µm crop resized to 224 px;
it does not detect nuclei. The bundle therefore declares a detector
(StarDist or Cellpose) that WSInsight runs first, and WSInsight crops one
patch centred on every detected nucleus before calling the model.
"""

import argparse
import json
import os
from pathlib import Path

import torch

FOV_UM = 56.0
INPUT_PX = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class OrganCellClassifier(torch.nn.Module):
    """CytoFormer restricted to one organ's head.

    Upstream pads out-of-organ logits with -1e4, so softmax over this head's
    logits equals upstream's softmax restricted to the organ's cell types.
    """

    def __init__(self, net: torch.nn.Module, organ_index: int):
        super().__init__()
        self.encoder = net.uni_encoder
        self.feat_norm = net.feat_norm
        self.head = net.head.heads[organ_index]

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.head(self.feat_norm(self.encoder(batch)))


def _detector_config(detector: str, cellpose_model: str | None) -> dict:
    if detector == "stardist":
        return {
            "name": "stardist",
            "normalization_pmin": 1.0,
            "normalization_pmax": 99.8,
        }
    if not cellpose_model:
        raise ValueError("--cellpose-model is required with --detector cellpose")
    return {
        "name": "cellpose",
        "model": cellpose_model,
        "diameter_um": None,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "batch_size": 8,
    }


def export_bundle(
    model_dir: Path,
    output: Path,
    organ: str,
    detector: str = "stardist",
    cellpose_model: str | None = None,
) -> None:
    """Use upstream model construction only at export time."""
    weights = model_dir / "checkpoint.pth"
    organ_map = model_dir / "organ_celltype_map.json"
    for path in (weights, organ_map):
        if not path.is_file():
            raise FileNotFoundError(f"CytoFormer file not found: {path}")
    if output.exists():
        raise FileExistsError(f"Choose a new model bundle directory: {output}")
    detection = _detector_config(detector, cellpose_model)

    # Upstream reads the taxonomy at import time, so point it at the map
    # shipped with these weights before importing.
    os.environ["CYTOFORMER_ORGAN_MAP"] = str(organ_map)
    # Never load UNI2-h foundation weights; the checkpoint holds the full network.
    os.environ["CYTOFORMER_UNI2_WEIGHTS"] = ""
    from cytoformer import common
    from cytoformer.model import CellClassifier

    if organ not in common.ORGAN_IDX:
        raise ValueError(
            f"Unknown organ {organ!r}; choose from {', '.join(common.ORGANS)}"
        )
    organ_index = common.ORGAN_IDX[organ]
    class_names = list(common.ORGAN_CELLTYPES[organ])

    net = CellClassifier()
    net.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    net.eval()
    model = OrganCellClassifier(net, organ_index).eval()

    example = torch.rand(1, 3, INPUT_PX, INPUT_PX)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        batch = torch.rand(2, 3, INPUT_PX, INPUT_PX)
        logits = traced(batch)
        if logits.shape != (2, len(class_names)):
            raise ValueError(f"Invalid CytoFormer output shape: {tuple(logits.shape)}")
        organ_ids = torch.full((2,), organ_index, dtype=torch.long)
        upstream = net(batch, organ_ids)
        global_index = [common.CLASS_IDX[name] for name in class_names]
        torch.testing.assert_close(logits, upstream[:, global_index])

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
        "architecture": "cytoformer",
        "organ": organ,
        "num_classes": len(class_names),
        "class_names": class_names,
        "patch_size_pixels": INPUT_PX,
        # 224 px at this spacing spans upstream's 56 µm field of view.
        "spacing_um_px": FOV_UM / INPUT_PX,
        "transform": [
            {"name": "Resize", "arguments": {"size": INPUT_PX}},
            {"name": "ToTensor"},
            {
                "name": "Normalize",
                "arguments": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            },
        ],
        "object_based": True,
        "object_detection": detection,
        "mixed_precision": False,
        "stain_normalization": False,
    }
    output.mkdir(parents=True)
    traced.save(str(output / "torchscript_model.pt"))
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory with checkpoint.pth and organ_celltype_map.json",
    )
    parser.add_argument("--organ", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--detector", choices=("stardist", "cellpose"), default="stardist"
    )
    parser.add_argument("--cellpose-model", help="Local Cellpose checkpoint path")
    args = parser.parse_args()
    try:
        export_bundle(
            args.model_dir, args.output, args.organ, args.detector, args.cellpose_model
        )
    except ImportError as exc:
        parser.exit(
            1,
            f"Install CytoFormer and its dependencies in the export environment: {exc}\n",
        )
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        parser.exit(1, f"CytoFormer checkpoint export failed: {exc}\n")


if __name__ == "__main__":
    main()
