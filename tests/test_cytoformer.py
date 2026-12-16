import json
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch
from wsinfer_zoo.client import ModelConfiguration

from wsinsight.modellib.cytoformer_export import export_bundle
from wsinsight.modellib.models import LocalModelTorchScript
from wsinsight.modellib.models import get_pretrained_torch_module

ORGANS = ["breast", "lung"]
GLOBAL = ["Endothelium", "Lymphocyte", "Stroma", "tumor"]
ORGAN_CELLTYPES = {
    "breast": ["Lymphocyte", "Stroma", "tumor"],
    "lung": ["Endothelium", "tumor"],
}


class FakeCellClassifier(torch.nn.Module):
    """Same routing contract as upstream: per-organ heads padded with -1e4."""

    def __init__(self):
        super().__init__()
        self.uni_encoder = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 6)
        )
        self.feat_norm = torch.nn.LayerNorm(6)
        self.head = torch.nn.Module()
        self.head.heads = torch.nn.ModuleList(
            torch.nn.Linear(6, len(ORGAN_CELLTYPES[o])) for o in ORGANS
        )

    def forward(self, img, organ_ids):
        feat = self.feat_norm(self.uni_encoder(img))
        out = feat.new_full((img.shape[0], len(GLOBAL)), -1e4)
        for oid in torch.unique(organ_ids).tolist():
            rows = (organ_ids == oid).nonzero(as_tuple=True)[0]
            cols = torch.tensor([GLOBAL.index(c) for c in ORGAN_CELLTYPES[ORGANS[oid]]])
            out[rows.unsqueeze(1), cols.unsqueeze(0)] = self.head.heads[oid](feat[rows])
        return out


@pytest.fixture
def cytoformer_dir(tmp_path, monkeypatch):
    torch.manual_seed(0)
    original = FakeCellClassifier().eval()
    model_dir = tmp_path / "cytoformer"
    model_dir.mkdir()
    torch.save(original.state_dict(), model_dir / "checkpoint.pth")
    (model_dir / "organ_celltype_map.json").write_text("{}")

    common = SimpleNamespace(
        ORGANS=ORGANS,
        ORGAN_IDX={o: i for i, o in enumerate(ORGANS)},
        ORGAN_CELLTYPES=ORGAN_CELLTYPES,
        CLASS_IDX={c: i for i, c in enumerate(GLOBAL)},
    )
    package = ModuleType("cytoformer")
    package.common = common
    monkeypatch.setitem(sys.modules, "cytoformer", package)
    monkeypatch.setitem(sys.modules, "cytoformer.common", common)
    monkeypatch.setitem(
        sys.modules,
        "cytoformer.model",
        SimpleNamespace(CellClassifier=FakeCellClassifier),
    )
    monkeypatch.setattr("wsinsight.modellib.cytoformer_export.INPUT_PX", 8)
    return model_dir, original


def test_cytoformer_bundle_is_organ_crop_classifier(cytoformer_dir, tmp_path):
    model_dir, original = cytoformer_dir
    bundle = tmp_path / "bundle"
    export_bundle(model_dir, bundle, "breast")

    config = json.loads((bundle / "config.json").read_text())
    model_config = ModelConfiguration.from_dict(config)
    assert model_config.class_names == ["Lymphocyte", "Stroma", "tumor"]
    assert config["object_based"] is True
    assert config["object_detection"]["name"] == "stardist"
    # The crop must span upstream's 56 µm field of view.
    assert config["patch_size_pixels"] * config["spacing_um_px"] == pytest.approx(56.0)

    handle = LocalModelTorchScript(
        config=model_config, model_path=str(bundle / "torchscript_model.pt")
    )
    exported = get_pretrained_torch_module(handle)
    batch = torch.rand(3, 3, 8, 8)
    with torch.no_grad():
        upstream = original(batch, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(exported(batch), upstream[:, [1, 2, 3]])


def test_cytoformer_rejects_unknown_organ_and_cellpose_without_model(
    cytoformer_dir, tmp_path
):
    model_dir, _ = cytoformer_dir
    with pytest.raises(ValueError, match="Unknown organ"):
        export_bundle(model_dir, tmp_path / "a", "heart")
    with pytest.raises(ValueError, match="--cellpose-model"):
        export_bundle(model_dir, tmp_path / "b", "breast", detector="cellpose")
