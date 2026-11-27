"""Data path: subset generators, toy tiles, label replacement, crops, val targets, class weights."""

from __future__ import annotations

import json

import numpy as np
import pytest

from harness_helpers import ROOT, make_job, requires_torch

from geocv.data import subsets as S


def test_flair2_split_is_deterministic_and_disjoint():
    ids = [f"flair_{i:05d}" for i in range(1400)]
    a = S.flair2_train_val(ids)
    b = S.flair2_train_val(list(reversed(ids)))  # order of the input must not matter
    assert a == b
    assert len(a["train"]) == 1000 and len(a["val"]) == 250 and not set(a["train"]) & set(a["val"])
    assert a["seed"] == 0 and a["source_split"] == "train"
    assert S.flair2_train_val(ids, seed=1) != a
    with pytest.raises(ValueError):
        S.flair2_train_val(ids[:1200])


def test_clean25_and_memcrops_generators(tmp_path):
    ids = [f"t{i:03d}" for i in range(100)]
    sub = S.clean25("x", ids)
    assert len(sub) == 25 and len(set(sub)) == 25 and set(sub) <= set(ids)
    assert sub == S.clean25("x", list(reversed(ids)))
    mc = S.memcrops("x", ids, tile_size=512, crop_size=224)
    assert len(mc["crops"]) == 64
    assert all(0 <= c["y"] <= 288 and 0 <= c["x"] <= 288 and c["tile_id"] in ids for c in mc["crops"])
    assert mc == S.memcrops("x", ids, tile_size=512, crop_size=224)
    # round trip through the loaders
    S.write_id_list(tmp_path / "c.txt", sub, "hdr")
    assert S.read_id_list(tmp_path / "c.txt") == sub
    S.write_json(tmp_path / "m.json", mc)
    crops = S.read_memcrops(tmp_path / "m.json")
    assert crops[0].tile_id == mc["crops"][0]["tile_id"]
    S.write_json(tmp_path / "f.json", S.flair2_train_val([f"f{i}" for i in range(1300)]))
    tr, va = S.read_train_val_split(tmp_path / "f.json")
    assert len(tr) == 1000 and len(va) == 250


def test_shipped_toy_lists_match_generator():
    from geocv.data.toy import ToyTiles

    ids = ToyTiles("train", ["c0"], {"n_train": 24}, tile_size=64, num_classes=3, ignore_index=255).tile_ids
    assert S.read_id_list(ROOT / "configs/datasets/subsets/toy_clean25.txt") == S.clean25("toy", ids)
    shipped = json.loads((ROOT / "configs/datasets/subsets/toy_memcrops64.json").read_text())
    assert shipped == S.memcrops("toy", ids, tile_size=64, crop_size=32)


@requires_torch
def test_toy_tiles_deterministic():
    from geocv.data.toy import ToyTiles

    t = ToyTiles("train", ["c0", "c1", "c2", "c3"], {"n_train": 5}, tile_size=64, num_classes=3, ignore_index=255)
    img, mask, src_noisy = t[3]
    img2, mask2, _ = t[3]
    assert img.shape == (4, 64, 64) and mask.shape == (64, 64) and src_noisy is None
    assert (img == img2).all() and (mask == mask2).all()
    assert set(mask.unique().tolist()) <= {0, 1, 2, 255} and (mask[0] == 255).all()


@requires_torch
def test_label_replacement_crops_and_targets(toy_masks):
    import torch

    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule, TileDataset

    cfg = resolve(Job.from_dict(make_job("toy", "toy", condition="shift", level="L2")), ROOT)
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    assert dm.noisy is not None and len(dm.train_idx) == 24 and len(dm.val_idx) == 6 and len(dm.memcrops) == 64
    # train items: 32 px crops, noisy target, both labels carried
    torch.manual_seed(0)
    ds = TileDataset(dm.train_tiles, dm.train_idx, normaliser=dm.norm, noisy=dm.noisy, target="noisy", mode="train", crop_size=32)
    item = ds[0]
    assert item["image"].shape == (4, 32, 32) and item["mask"].shape == (32, 32)
    assert torch.equal(item["mask"], item["noisy"]) and not torch.equal(item["clean"], item["noisy"])
    tid = item["tile_id"]
    assert np.array_equal(dm.noisy.get(tid), toy_masks["noisy"][tid])
    # val items: full tiles, target = noisy unless val_labels=clean
    v = dm.val_dataloader()
    batch = next(iter(v))
    assert batch["image"].shape[-2:] == (64, 64) and torch.equal(batch["mask"], batch["noisy"])
    cfg_c = resolve(Job.from_dict(make_job("toy", "toy", condition="shift", level="L2", val_labels="clean")), ROOT)
    dm_c = GeoCVDataModule(cfg_c)
    dm_c.setup("fit")
    bc = next(iter(dm_c.val_dataloader()))
    assert torch.equal(bc["mask"], bc["clean"]) and not torch.equal(bc["mask"], bc["noisy"])
    # memcrops: fixed positions
    mb = next(iter(dm.memcrops_dataloader()))
    assert mb["image"].shape[-2:] == (32, 32) and int(mb["y"][0]) == dm.memcrops[0].y
    # test: clean only
    dm.setup("test")
    tb = next(iter(dm.test_dataloader()))
    assert torch.equal(tb["mask"], tb["clean"]) and torch.equal(tb["noisy"], tb["clean"])


@requires_torch
def test_clean_condition_has_identical_labels_and_class_weights():
    import torch

    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule

    cfg = resolve(Job.from_dict(make_job("toy", "toy", class_weighted=True, train_subset="clean25")), ROOT)
    dm = GeoCVDataModule(cfg)
    dm.setup("fit")
    assert dm.noisy is None and len(dm.train_idx) == 6
    assert all(c.tile_id in set(dm.train_ids) for c in dm.memcrops) and dm.n_memcrops_dropped > 0
    b = next(iter(dm.train_dataloader()))
    assert torch.equal(b["clean"], b["noisy"])
    w = dm.class_weights()
    assert w is not None and w.shape == (3,) and (w > 0).all()
    plain = GeoCVDataModule(resolve(Job.from_dict(make_job("toy", "toy")), ROOT))
    plain.setup("fit")
    assert plain.class_weights() is None and len(plain.train_idx) == 24


@requires_torch
def test_missing_tile_in_mask_file_is_an_error(toy_masks, tmp_path, monkeypatch):
    from geocv.config import Job, resolve
    from geocv.data.datamodule import GeoCVDataModule
    from geocv.noise.pack import build_header, pack_masks, write_npz

    partial = {k: v for k, v in list(toy_masks["noisy"].items())[:10]}
    hdr = build_header(partial, dataset="toy", noise_type="coarse", level="L1", knob=1.0, noise_seed=1,
                       clean_mask_sha=None, ignore_index=255)
    hdr, packed = pack_masks(partial, hdr)
    write_npz(toy_masks["data"] / "masks", hdr, packed)
    cfg = resolve(Job.from_dict(make_job("toy", "toy", condition="coarse", level="L1")), ROOT)
    with pytest.raises(KeyError, match="lacks"):
        GeoCVDataModule(cfg).setup("fit")


@requires_torch
def test_normaliser_and_tiled_offsets():
    import torch

    from geocv.data.labels import Normaliser
    from geocv.models.tiled import crop_offsets, tiled_logits

    n = Normaliser([0.5, 0.5], [0.25, 0.5], [1.0, 2.0])
    x = torch.ones(2, 4, 4)
    y = n(x)
    assert torch.allclose(y[0], torch.full((4, 4), 2.0)) and torch.allclose(y[1], torch.zeros(4, 4))
    assert crop_offsets(512, 224, 3) == [0, 144, 288] and crop_offsets(64, 32, 3) == [0, 16, 32]
    with pytest.raises(ValueError):
        crop_offsets(512, 100, 3)

    class Const(torch.nn.Module):
        def forward(self, x):  # logits = per-pixel input value, so averaging overlaps must reproduce the input
            return torch.stack([x[:, 0], -x[:, 0]], 1)

    t = torch.rand(1, 1, 512, 512)
    out = tiled_logits(Const(), t, 224, 3)
    assert out.shape == (1, 2, 512, 512) and torch.allclose(out[:, 0], t[:, 0], atol=1e-6)


# ----------------------------------------------------------------------------- hashes.txt from the subset CLI


@requires_torch
def test_subsets_cli_appends_grid_artefact_lines_to_hashes_txt(tmp_path):
    """`python -m geocv.data.subsets` records `<sha256>  <path relative to configs/>` exactly under the
    names configs/grid.yaml `artefacts.subset_paths` expects, so bind-masks needs no hand-written lines."""
    import hashlib
    import shutil

    import yaml

    from geocv import grid as G

    root = tmp_path / "repo"
    shutil.copytree(ROOT / "configs", root / "configs")
    out = root / "configs" / "datasets" / "subsets" / "toy_clean25.txt"
    out.unlink()
    assert S.main(["--repo-root", str(root), "clean25", "--dataset", "toy", "--out", str(out)]) == 0
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    hashes = root / "configs" / "hashes.txt"
    assert f"{sha}  datasets/subsets/toy_clean25.txt" in hashes.read_text().splitlines()
    # the grid's clean25 pattern names this very path, and the harness hashes this very file
    cfg = yaml.safe_load((ROOT / "configs" / "grid.yaml").read_text())
    assert cfg["artefacts"]["subset_paths"]["clean25"].format(dataset="toy") == "datasets/subsets/toy_clean25.txt"
    assert cfg["artefacts"]["subset_paths"]["flair2_full"] == "datasets/flair2_subset_1000_250.json"
    for ds in ("burn_scars", "flair2"):
        ds_y = yaml.safe_load((ROOT / "configs" / "datasets" / f"{ds}.yaml").read_text())
        assert ds_y["subsets"]["clean25"] == "configs/" + cfg["artefacts"]["subset_paths"]["clean25"].format(dataset=ds)
    flair = yaml.safe_load((ROOT / "configs" / "datasets" / "flair2.yaml").read_text())
    assert flair["subsets"]["train_val"] == "configs/" + cfg["artefacts"]["subset_paths"]["flair2_full"]
    assert G.parse_hashes_txt(hashes)["datasets/subsets/toy_clean25.txt"] == sha
    # idempotent re-run: no duplicate line; --hashes none skips the registry
    assert S.main(["--repo-root", str(root), "clean25", "--dataset", "toy", "--out", str(out)]) == 0
    assert hashes.read_text().count("toy_clean25.txt") == 1
    n = len(hashes.read_text().splitlines())
    assert S.main(["--repo-root", str(root), "--hashes", "none", "memcrops", "--dataset", "toy",
                   "--out", str(root / "configs" / "datasets" / "subsets" / "toy_memcrops64.json")]) == 0
    assert len(hashes.read_text().splitlines()) == n
