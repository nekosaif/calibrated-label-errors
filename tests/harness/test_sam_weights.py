"""SAM ViT-B mask-decoder initialisation of ``sam_lite`` (models/sam_weights.py): every mapped tensor equals its SAM
source, the head still returns [B, C, H, W] logits, loading is deterministic, and shape mismatches / forward
deviations are reported, not skipped silently. CPU only; the checkpoint tests skip when the pinned SAM weights are not
in the local HF cache (~/hf/hub)."""

from __future__ import annotations

import pytest

from harness_helpers import requires_torch

pytestmark = requires_torch

VIT_L = [1024] * 4
SAM_EXACT = {"depth": 2, "heads": 8, "mlp_dim": 2048}     # SAM ViT-B mask decoder widths
N10 = {"depth": 2, "heads": 8}                            # config.DECODER_CFG["sam_lite"]: mlp_dim stays at 1024
NECK = {"neck.0.weight", "neck.1.weight", "neck.1.bias"}


@pytest.fixture(scope="module")
def sam():
    from geocv.models.sam_weights import SAMWeightsNotCachedError, read_sam_tensors

    try:
        return read_sam_tensors()
    except SAMWeightsNotCachedError as e:
        pytest.skip(f"SAM checkpoint not cached: {e}")


def _decoder(nc: int, seed: int = 0, channels=VIT_L, **kw):
    import torch

    from geocv.models.decoder import build_decoder

    torch.manual_seed(seed)
    return build_decoder("sam_lite", channels, [256], num_classes=nc, **(kw or SAM_EXACT))


def _feats(size: int = 256, b: int = 2, seed: int = 1):
    import torch

    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, 1024, size // s, size // s, generator=g) for s in (4, 8, 16, 32)]


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def _sam_source(sam, src: str, nc: int):
    """The SAM tensor a report's source string names (mask tokens: row k mod 4 for class k)."""
    if src.endswith("[k mod 4]"):
        return sam[src.split("[")[0]][[k % 4 for k in range(nc)]]
    return sam[src]


@pytest.mark.parametrize("nc", [13, 2])
def test_sam_init_tensors_equal_checkpoint(sam, nc):
    """All 90 + 6 C SAM-mapped tensors load (168 at 13 classes, 102 at 2) and equal their SAM source; only the
    encoder-specific neck stays as initialised; every SAM mask-decoder tensor with a sam_lite role is used."""
    import torch

    from geocv.models.sam_weights import load_sam_decoder_weights

    dec = _decoder(nc)
    before = _state(dec)
    rep = load_sam_decoder_weights(dec)
    assert rep["n_mismatched"] == 0 and rep["mismatched"] == []
    assert rep["n_loaded"] == 90 + 6 * nc and rep["n_decoder_tensors"] == rep["n_loaded"] + 3
    assert set(rep["left_random"]) == NECK
    after = dec.state_dict()
    for name in NECK:
        assert torch.equal(after[name], before[name])
    for name, src in rep["loaded"].items():
        assert torch.equal(after[name], _sam_source(sam, src, nc)), name
    # spot checks written out by hand (independent of the mapping table)
    md = "mask_decoder."
    tr = md + "transformer."
    assert torch.equal(dec.iou_token.weight, sam[md + "iou_token.weight"])
    for k in range(nc):
        assert torch.equal(dec.mask_tokens.weight[k], sam[md + "mask_tokens.weight"][k % 4])
        for j, s in enumerate(("proj_in", "layers.0", "proj_out")):
            assert torch.equal(dec.hypernets[k].layers[j].weight, sam[f"{md}output_hypernetworks_mlps.{k % 4}.{s}.weight"])
            assert torch.equal(dec.hypernets[k].layers[j].bias, sam[f"{md}output_hypernetworks_mlps.{k % 4}.{s}.bias"])
    assert torch.equal(dec.blocks[0].self_attn.q_proj.weight, sam[tr + "layers.0.self_attn.q_proj.weight"])
    assert torch.equal(dec.blocks[1].cross_t2i.v_proj.weight, sam[tr + "layers.1.cross_attn_token_to_image.v_proj.weight"])
    assert torch.equal(dec.blocks[1].cross_i2t.k_proj.weight, sam[tr + "layers.1.cross_attn_image_to_token.k_proj.weight"])
    assert dec.blocks[1].cross_i2t.out_proj.weight.shape == (256, 128)       # SAM's downsample-2 internal width
    assert torch.equal(dec.blocks[0].mlp[0].weight, sam[tr + "layers.0.mlp.lin1.weight"])
    assert torch.equal(dec.blocks[1].mlp[2].bias, sam[tr + "layers.1.mlp.lin2.bias"])
    assert torch.equal(dec.blocks[1].norm4.weight, sam[tr + "layers.1.layer_norm4.weight"])
    assert torch.equal(dec.final_attn.out_proj.bias, sam[tr + "final_attn_token_to_image.out_proj.bias"])
    assert torch.equal(dec.norm_final.weight, sam[tr + "layer_norm_final_attn.weight"])
    assert torch.equal(dec.upscale[0].weight, sam[md + "upscale_conv1.weight"])
    assert torch.equal(dec.upscale[1].bias, sam[md + "upscale_layer_norm.bias"])
    assert torch.equal(dec.upscale[3].weight, sam[md + "upscale_conv2.weight"])
    # coverage: every SAM mask-decoder tensor except the IoU head (and hypernetwork MLPs >= C) is a source
    sources = {src.split("[")[0] for src in rep["loaded"].values()}
    expected = {k for k in sam if k.startswith(md) and ".iou_prediction_head." not in k
                and not (".output_hypernetworks_mlps." in k and int(k.split(".")[2]) >= nc)}
    assert sources == expected
    assert sum(".iou_prediction_head." in k for k in rep["unused_sam"]) == 6


@pytest.mark.parametrize("nc", [13, 2])
def test_sam_init_forward_logits(sam, nc):
    """After loading: [B, C, H/4, W/4] from the stride-16 map, [B, C, H, W] through SegModel (toy encoder), finite,
    with a gradient on every decoder parameter (the loaded tensors stay trainable)."""
    import torch

    from geocv.models.encoders import EncoderPyramid, ToyConvEncoder
    from geocv.config import EncoderSpec
    from geocv.models.sam_weights import load_sam_decoder_weights
    from geocv.models.segmodel import SegModel

    dec = _decoder(nc)
    load_sam_decoder_weights(dec)
    y = dec(_feats(256))
    assert y.shape == (2, nc, 64, 64) and torch.isfinite(y).all()

    spec = EncoderSpec(registry="toy", id="toy_conv", kwargs={}, feature_format="nchw", embed_dims=[8, 16, 32, 64],
                       pyramid="none", band_kwarg={"style": "in_chans"})
    enc = EncoderPyramid(ToyConvEncoder(3, 8), spec)
    dec = _decoder(nc, channels=enc.channels)
    rep = load_sam_decoder_weights(dec)
    assert rep["n_mismatched"] == 0 and set(rep["left_random"]) == NECK
    model = SegModel(enc, dec, nc)
    for hw in ((64, 64), (72, 56)):
        out = model(torch.randn(2, 3, *hw))
        assert out.shape == (2, nc, *hw) and torch.isfinite(out).all()
    loss = torch.nn.functional.cross_entropy(model(torch.randn(2, 3, 64, 64)), torch.randint(0, nc, (2, 64, 64)))
    loss.backward()
    assert all(p.grad is not None for p in dec.parameters())


def test_sam_init_deterministic(sam):
    """Loaded tensors do not depend on the decoder's init seed, reloading is idempotent (same state, same report),
    the global RNG is untouched, and two same-seed builds give bit-identical states and logits."""
    import torch

    from geocv.models.sam_weights import load_sam_decoder_weights

    a, b = _decoder(13, seed=0), _decoder(13, seed=123)
    rng = torch.random.get_rng_state()
    ra = load_sam_decoder_weights(a)
    assert torch.equal(rng, torch.random.get_rng_state())
    rb = load_sam_decoder_weights(b)
    assert ra == rb
    sa, sb = a.state_dict(), b.state_dict()
    for name in ra["loaded"]:
        assert torch.equal(sa[name], sb[name]), name
    first = _state(a)
    assert load_sam_decoder_weights(a) == ra
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in first.items())
    c = _decoder(13, seed=0)
    load_sam_decoder_weights(c)
    assert all(torch.equal(v, c.state_dict()[k]) for k, v in first.items())
    feats = _feats(128)
    with torch.no_grad():
        assert torch.equal(a(feats), c(feats))


def test_sam_init_n10_mlp_mismatch_reported(sam):
    """The N10 config keeps sam_lite's MLP at 1024 (SAM: 2048): the two transformer MLPs are reported (6 tensors with
    another shape, both MLP groups left as initialised, with the mlp_dim fix), warned about, and raised on under
    ``strict`` before anything is copied; everything else still loads."""
    import torch

    from geocv.models.sam_weights import load_sam_decoder_weights

    dec = _decoder(13, **N10)
    before = _state(dec)
    with pytest.warns(UserWarning, match="shape mismatch"):
        rep = load_sam_decoder_weights(dec)
    mlp = {f"blocks.{i}.mlp.{j}.{wb}" for i in (0, 1) for j in (0, 2) for wb in ("weight", "bias")}
    assert {m["sam_lite"] for m in rep["mismatched"]} == mlp - {"blocks.0.mlp.2.bias", "blocks.1.mlp.2.bias"}
    assert all("mlp_dim=2048" in m["fix"] for m in rep["mismatched"])
    assert all(2048 in m["sam_shape"] and 1024 in m["sam_lite_shape"] for m in rep["mismatched"])
    assert set(rep["left_random"]) == NECK | mlp and rep["n_loaded"] == 168 - 8
    after = dec.state_dict()
    assert all(torch.equal(after[n], before[n]) for n in mlp | NECK)
    assert sum(rep["unused_sam"][k].startswith("shape mismatch") for k in rep["unused_sam"]) == 8

    fresh = _decoder(13, **N10)
    snap = _state(fresh)
    with pytest.raises(ValueError, match="does not match the SAM mask decoder"):
        load_sam_decoder_weights(fresh, strict=True)
    assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in snap.items())


def test_sam_init_deviations_and_optional_tensors(sam):
    """Today's sam_lite differs from SAM in three ways shapes cannot show (first-block self-attention residual, sine
    image PE, no dense no-mask prompt), each reported with a fix. A decoder carrying the proposed fixes (SAM-form first
    block, a ``pe_gaussian`` buffer, a ``no_mask_embed`` embedding) gets SAM's PE matrix and no-mask embedding loaded
    and no deviation left. ``neck_norm`` sets the neck LayerNorm2d to SAM's image-embedding norm + no-mask prompt."""
    import torch

    from geocv.models.sam_weights import load_sam_decoder_weights

    rep = load_sam_decoder_weights(_decoder(2))
    assert [d["what"] for d in rep["deviations"]] == ["first-block self-attention residual", "image positional encoding",
                                                       "dense prompt embedding"]
    assert all(d["fix"] for d in rep["deviations"])

    dec = _decoder(2)
    blk = dec.blocks[0]

    def sam_form(tokens, image, tok_pe, img_pe):   # SAM TwoWayAttentionBlock with skip_first_layer_pe
        tokens = blk.norm1(blk.self_attn(tokens, tokens, tokens))
        q, k = tokens + tok_pe, image + img_pe
        tokens = blk.norm2(tokens + blk.cross_t2i(q, k, image))
        tokens = blk.norm3(tokens + blk.mlp(tokens))
        q, k = tokens + tok_pe, image + img_pe
        return tokens, blk.norm4(image + blk.cross_i2t(k, q, tokens))

    blk.forward = sam_form
    dec.register_buffer("pe_gaussian", torch.zeros(2, 128))
    dec.no_mask_embed = torch.nn.Embedding(1, 256)
    rep = load_sam_decoder_weights(dec)
    assert rep["deviations"] == [] and rep["n_mismatched"] == 0
    assert torch.equal(dec.pe_gaussian, sam["shared_image_embedding.positional_embedding"])
    assert torch.equal(dec.no_mask_embed.weight, sam["prompt_encoder.no_mask_embed.weight"])
    assert rep["n_loaded"] == 102 + 2

    dec = _decoder(13)
    rep = load_sam_decoder_weights(dec, neck_norm=True)
    assert set(rep["left_random"]) == {"neck.0.weight"}
    assert torch.equal(dec.neck[1].weight, sam["vision_encoder.neck.layer_norm2.weight"])
    assert torch.equal(dec.neck[1].bias, sam["vision_encoder.neck.layer_norm2.bias"] + sam["prompt_encoder.no_mask_embed.weight"][0])
    assert "dense prompt embedding" not in [d["what"] for d in rep["deviations"]]


def test_sam_init_missing_cache_and_wrong_decoder(tmp_path):
    """No checkpoint in the cache -> a clear SAMWeightsNotCachedError naming the pinned revision and the fetch command
    (offline, no network); a non-sam_lite decoder -> TypeError. Runs without the SAM cache."""
    from geocv.models.decoder import build_decoder
    from geocv.models.sam_weights import SAM_REVISION, SAMWeightsNotCachedError, load_sam_decoder_weights

    with pytest.raises(SAMWeightsNotCachedError, match=SAM_REVISION) as ei:
        load_sam_decoder_weights(_decoder(2), cache_dir=tmp_path / "empty_hub")
    assert "snapshot_download" in str(ei.value) and isinstance(ei.value, FileNotFoundError)
    m2f = build_decoder("mask2former_lite", VIT_L, [256], num_classes=2, num_queries=8, dec_layers=1, heads=8)
    with pytest.raises(TypeError, match="sam_lite"):
        load_sam_decoder_weights(m2f, cache_dir=tmp_path / "empty_hub")


def test_sam_pretrained_builder_config_n15():
    """N15's decoder config: SAM transformer and upscaling loaded, neck norm from SAM, class heads fresh and distinct."""
    import torch

    from geocv.config import DECODER_CFG
    from geocv.models.decoder import build_decoder
    from geocv.models.sam_weights import read_sam_tensors

    try:
        sam = read_sam_tensors(local_files_only=True)
    except Exception:
        pytest.skip("SAM weights not cached")
    cfg = {k: v for k, v in DECODER_CFG["sam_pretrained"].items() if k not in ("impl", "channels")}
    assert cfg["neck_norm"] is True and cfg["class_init"] == "random"
    torch.manual_seed(0)
    dec = build_decoder("sam_pretrained", [1024] * 4, [256], num_classes=13, **cfg)
    w = dec.blocks[0].cross_t2i.q_proj.weight
    assert torch.equal(w, sam["mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.weight"].to(w.dtype))
    assert torch.equal(dec.iou_token.weight, sam["mask_decoder.iou_token.weight"].to(dec.iou_token.weight.dtype))
    tok = dec.mask_tokens.weight
    assert not torch.allclose(tok[0], tok[4])            # fresh class tokens: no k mod 4 copies
    assert not torch.allclose(dec.hypernets[0].layers[0].weight, dec.hypernets[4].layers[0].weight)
