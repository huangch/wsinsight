import json
import sys
from types import SimpleNamespace

import torch
from wsinfer_zoo.client import ModelConfiguration

from wsinsight.modellib.histoplus_export import export_bundle
from wsinsight.modellib.models import LocalModelTorchScript
from wsinsight.modellib.models import get_pretrained_torch_module


class FakeHistoPLUS(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        return {"np": batch[:, :2] + self.bias, "hv": batch[:, :2], "tp": batch}


def test_histoplus_bundle_runs_through_native_model_loader(tmp_path, monkeypatch):
    original = FakeHistoPLUS().eval()
    with torch.no_grad():
        original.bias.fill_(0.75)
    checkpoint = tmp_path / "weights.pt"
    torch.save(original.state_dict(), checkpoint)

    variant = SimpleNamespace(
        class_mapping={2: "Lymphocytes", 0: "Background", 1: "Cancer cell"},
        mpp=0.25,
        output_layers=[3, 5, 7, 11],
        train_image_size=448,
        mean=(0.7, 0.6, 0.7),
        std=(0.2, 0.2, 0.2),
        module_fn=lambda *_: FakeHistoPLUS(),
    )
    with monkeypatch.context() as patches:
        patches.setitem(
            sys.modules,
            "histoplus.helpers.constants",
            SimpleNamespace(
                INFERENCE_TILE_SIZE=16,
                INFERENCE_TILE_OVERLAP=2,
            ),
        )
        patches.setitem(
            sys.modules,
            "histoplus.helpers.hub",
            SimpleNamespace(
                histoplus_cellvit_segmentor_20x=variant,
                histoplus_cellvit_segmentor_40x=variant,
            ),
        )
        bundle = tmp_path / "bundle"
        export_bundle(checkpoint, bundle, "40x")

    config = json.loads((bundle / "config.json").read_text())
    model_config = ModelConfiguration.from_dict(config)
    assert model_config.class_names == ["Background", "Cancer cell", "Lymphocytes"]
    assert model_config.spacing_um_px == 0.25
    assert config["object_detection"]["name"] == "end2end"
    assert config["halo_size_pixels"] == 0
    assert config["overlap_size_pixels"] == 4
    handle = LocalModelTorchScript(
        config=model_config, model_path=str(bundle / "torchscript_model.pt")
    )
    batch = torch.rand(3, 3, 16, 16)
    exported = get_pretrained_torch_module(handle)
    torch.testing.assert_close(exported(batch), original(batch))
