"""Sen1Floods11 Otsu arm (C20) on a tiny synthetic v1.1 folder layout: label swap, split dir, no-data mapping."""

from __future__ import annotations

import numpy as np
import pytest

from harness_helpers import requires_torch

pytestmark = requires_torch

LOCS = ["Bolivia_000001", "Ghana_000002", "India_000003"]
BANDS = 13


@pytest.fixture
def s1f_root(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("terratorch")
    from rasterio.transform import from_origin

    root = tmp_path / "sen1floods11"
    base = root / "v1.1" / "data" / "flood_events" / "HandLabeled"
    for d in ("S2Hand", "LabelHand", "S1OtsuLabelHand"):
        (base / d).mkdir(parents=True)
    splits = root / "v1.1" / "splits" / "flood_handlabeled"
    splits.mkdir(parents=True)
    rng = np.random.default_rng(0)
    h = w = 16
    tr = from_origin(0, 0, 10, 10)
    for i, loc in enumerate(LOCS):
        img = rng.integers(0, 5000, (BANDS, h, w)).astype(np.int16)
        hand = (rng.random((h, w)) > 0.5).astype(np.int16)
        hand[0, :] = -1                       # hand labels: -1 no data
        otsu = 1 - hand                       # Otsu labels disagree everywhere, with 255 as its no-data code
        otsu[hand == -1] = 255
        for name, arr, nodata in ((f"{loc}_S2Hand.tif", img, None), (f"{loc}_LabelHand.tif", hand[None], -1),
                                  (f"{loc}_S1OtsuLabelHand.tif", otsu[None], 255)):
            sub = "S2Hand" if "S2Hand" in name else ("LabelHand" if "_LabelHand" in name else "S1OtsuLabelHand")
            with rasterio.open(base / sub / name, "w", driver="GTiff", height=h, width=w, count=arr.shape[0],
                               dtype=arr.dtype, transform=tr, crs="EPSG:4326", nodata=nodata) as dst:
                dst.write(arr)
    # GCS csv rows "<loc>_S1Hand.tif,<loc>_LabelHand.tif" -> TerraTorch txt files with one location per line (C20)
    gcs = root / "gcs_csv"
    gcs.mkdir()
    (gcs / "flood_train_data.csv").write_text("".join(f"{l}_S1Hand.tif,{l}_LabelHand.tif\n" for l in LOCS[:2]))
    (gcs / "flood_valid_data.csv").write_text(f"{LOCS[2]}_S1Hand.tif,{LOCS[2]}_LabelHand.tif\n")
    (gcs / "flood_test_data.csv").write_text(f"{LOCS[2]}_S1Hand.tif,{LOCS[2]}_LabelHand.tif\n")
    from geocv.data.sen1floods11 import convert_gcs_splits

    written = convert_gcs_splits(gcs, splits)
    assert sorted(p.name for p in written) == ["flood_test_data.txt", "flood_train_data.txt", "flood_valid_data.txt"]
    assert (splits / "flood_train_data.txt").read_text().split() == LOCS[:2]
    # a second, differently named split dir to prove split_dir is configurable
    alt = root / "my_splits"
    alt.mkdir()
    (alt / "flood_train_data.txt").write_text(f"{LOCS[0]}\n")
    (alt / "flood_valid_data.txt").write_text(f"{LOCS[1]}\n")
    (alt / "flood_test_data.txt").write_text(f"{LOCS[2]}\n")
    return root


def test_otsu_tiles_swap_labels_and_keep_hand_labels(s1f_root):
    import torch

    from geocv.data.sen1floods11 import Sen1Floods11Tiles

    kw = {"split_dir": "v1.1/splits/flood_handlabeled", "otsu_nodata_value": 255, "label_condition": "otsu"}
    bands = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
    train = Sen1Floods11Tiles(s1f_root, "train", bands, kw, ignore_index=-1)
    assert train.tile_ids == LOCS[:2]
    img, clean, noisy = train[0]
    assert img.shape == (6, 16, 16) and img.dtype == torch.float32 and img.abs().max() <= 0.5  # 1e-4 scaling
    assert noisy is not None and clean.shape == noisy.shape == (16, 16)
    valid = clean != -1
    assert (noisy[valid] == 1 - clean[valid]).all()          # swapped labels
    assert (noisy[~valid] == -1).all() and (clean[0] == -1).all()  # Otsu 255 no-data mapped to the hand -1
    clean_only = Sen1Floods11Tiles(s1f_root, "validation", bands, {**kw, "label_condition": "clean"}, ignore_index=-1)
    assert clean_only.tile_ids == [LOCS[2]] and clean_only[0][2] is None
    test = Sen1Floods11Tiles(s1f_root, "test", bands, kw, ignore_index=-1)
    assert test[0][2] is None  # the test split never sees weak labels


def test_split_dir_is_configurable_and_datamodule_subclass(s1f_root):
    from geocv.data.sen1floods11 import Sen1Floods11OtsuDataModule, Sen1Floods11Tiles

    kw = {"split_dir": "my_splits", "label_condition": "otsu", "otsu_nodata_value": 255}
    assert Sen1Floods11Tiles(s1f_root, "train", ["RED"], kw, -1).tile_ids == [LOCS[0]]
    assert Sen1Floods11Tiles(s1f_root, "val", ["RED"], kw, -1).tile_ids == [LOCS[1]]
    dm = Sen1Floods11OtsuDataModule(str(s1f_root), batch_size=1, bands=["RED", "GREEN", "BLUE"], label_condition="otsu",
                                    split_dir="my_splits", otsu_nodata_value=255)
    dm.setup("fit")
    dm.setup("test")
    assert dm.train_dataset.label_condition == "otsu" and dm.test_dataset.label_condition == "clean"
    sample = dm.train_dataset[0]
    assert sample["image"].shape == (3, 16, 16) and sample["mask"].shape == (16, 16)
    assert (sample["mask"][0] == -1).all()


def test_missing_otsu_folder_is_a_clear_error(s1f_root):
    import shutil

    from geocv.data.sen1floods11 import Sen1Floods11Tiles

    shutil.rmtree(s1f_root / "v1.1" / "data" / "flood_events" / "HandLabeled" / "S1OtsuLabelHand")
    with pytest.raises(FileNotFoundError, match="Otsu"):
        Sen1Floods11Tiles(s1f_root, "train", ["RED"], {"label_condition": "otsu"}, -1)
