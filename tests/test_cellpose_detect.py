import logging

import click
import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image
from shapely.geometry import box

from wsinsight.patchlib.detect import detect_cellpose


class LabelSlide:
    """A slide whose red channel is a ground-truth nucleus label image."""

    def __init__(self, labels):
        self.labels = labels
        self.dimensions = (labels.shape[1], labels.shape[0])
        self.reads = []

    def read_region(self, location, level, size):
        assert level == 0
        x, y = location
        w, h = size
        self.reads.append((x, y, w, h))
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = self.labels[y : y + h, x : x + w]
        return Image.fromarray(rgb).convert("RGBA")


class EchoModel:
    def __init__(self):
        self.kwargs = []

    def eval(self, rgb, **kwargs):
        self.kwargs.append(kwargs)
        return rgb[..., 0].astype(np.int32), None, None


def test_cellpose_blocks_keep_each_nucleus_once_in_slide_coordinates():
    labels = np.zeros((40, 48), dtype=np.uint8)
    labels[4:8, 14:19] = 1  # straddles the x=16 block seam
    labels[20:24, 30:34] = 2
    labels[34:38, 2:6] = 3  # outside the tissue
    slide = LabelSlide(labels)
    model = EchoModel()

    centroids, contours = detect_cellpose(
        slide,
        tissue=box(0, 0, 48, 30),
        mpp=0.5,
        options={"block_size_px": 16, "context_px": 4, "diameter_um": 5.0},
        model=model,
    )

    assert centroids.tolist() == [[16, 6], [32, 22]]
    assert len(contours) == 2
    assert contours[0][:, 0].min() == 14 and contours[0][:, 0].max() == 18
    assert np.array_equal(contours[1][0], contours[1][-1])
    assert model.kwargs[0]["diameter"] == 10.0
    # Blocks wholly outside the tissue are never read.
    assert all(y < 30 for _, y, _, _ in slide.reads)


def test_cellpose_branch_writes_centred_crops_and_contours(tmp_path, monkeypatch):
    import h5py
    import tifffile

    from wsinsight.patchlib import pipeline
    from wsinsight.uri_path import URIPath

    slide_path = tmp_path / "slides" / "purple.tif"
    slide_path.parent.mkdir()
    pixels = np.empty((1024, 1024, 3), dtype=np.uint8)
    pixels[...] = [160, 32, 240]
    tifffile.imwrite(
        slide_path,
        data=pixels,
        tile=(256, 256),
        resolution=(40_000, 40_000),  # 0.25 um/px
        resolutionunit=tifffile.RESUNIT.CENTIMETER,
    )
    ring = np.array([[0, 0], [4, 0], [4, 4], [0, 0]], dtype=np.float32)
    seen = {}

    def fake_detect(slide, *, tissue, mpp, options):
        seen.update(mpp=mpp, options=options)
        return np.array([[300, 400], [600, 500]], dtype=np.int32), [ring, ring + 1]

    monkeypatch.setattr(pipeline, "detect_cellpose", fake_detect)
    options = {"name": "cellpose", "model": "/models/cpsam", "diameter_um": 8.0}
    pipeline.segment_and_patch_one_slide(
        slide_path=URIPath(slide_path),
        save_dir=URIPath(tmp_path / "out"),
        qupath_measurement_detection_dir=None,
        qupath_geojson_detection_dir=None,
        qupath_geojson_annotation_dir=None,
        patch_size_px=56,
        patch_spacing_um_px=0.5,
        object_based=True,
        object_detection="cellpose",
        object_detection_options=options,
    )

    assert seen == {"mpp": 0.25, "options": options}
    with h5py.File(tmp_path / "out" / "patches" / "purple.h5") as f:
        # 56 px at 0.5 um/px is 112 level-0 px, so crops start 56 px up-left.
        assert f["coords"][:].tolist() == [[244, 344], [544, 444]]
        assert f["coords"].attrs["patch_size"] == 112
        assert f["polygons/offsets"][:].tolist() == [0, 4, 8]


@pytest.mark.parametrize("show_cellpose_info", [False, True])
def test_cli_quiets_cellpose_info_by_default(show_cellpose_info, caplog, monkeypatch):
    from wsinsight.cli.cli import cli

    @click.command("cellpose-log-probe")
    def probe():
        logging.getLogger("cellpose.dynamics").info("No cell pixels found.")
        logging.getLogger("cellpose.dynamics").warning("No masks found.")
        logging.getLogger("wsinsight.patchlib.detect").info("Cellpose found 10 nuclei")

    monkeypatch.setitem(cli.commands, "cellpose-log-probe", probe)
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.NOTSET, logger="cellpose")

    flags = ["--log-level", "info"] if show_cellpose_info else []
    result = CliRunner().invoke(cli, [*flags, "cellpose-log-probe"])

    assert result.exit_code == 0, result.output
    assert ("No cell pixels found." in caplog.messages) is show_cellpose_info
    assert "No masks found." in caplog.messages
    assert "Cellpose found 10 nuclei" in caplog.messages
