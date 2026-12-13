import inspect

import nibabel as nib
import numpy as np
import pytest
import torch
from einops import rearrange
from nibabel.affines import apply_affine
from scipy import ndimage

from brainmarks_smri.models.big_fomo import (
    IMG_SIZE,
    PATCH_SIZE,
    SIZES,
    BigFomo,
    big_fomo_b,
    sliding_window_steps,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="full size needs a GPU")

EMBED_DIM = 96  # 4 heads of 24: the 3D RoPE splits a head over 3 axes
GRID = (20, 20, 20)


@pytest.fixture(scope="module")
def model() -> BigFomo:
    torch.manual_seed(0)
    # narrow and shallow keeps the CPU forward cheap
    return BigFomo(EMBED_DIM, depth=3, num_heads=4, max_batch_size=2)


@pytest.fixture(scope="module")
def shallow_model() -> BigFomo:
    torch.manual_seed(0)
    # depth 0: no attention blocks, so each token depends only on its own patch and pos_embed
    return BigFomo(EMBED_DIM, depth=0, num_heads=4, max_batch_size=2)


def make_head(
    zooms: tuple[float, float, float] = (1.2, 1.0, 1.5),
    blob_world: tuple[float, float, float] | None = None,
    shape: tuple[int, int, int] = (150, 220, 110),
    radii_mm: tuple[float, float, float] = (65.0, 92.0, 65.0),
) -> nib.Nifti1Image:
    """An ellipsoid 'head' stored LPI, centred on world 0.

    Noisy by default. With `blob_world`, noise-free with a dark 6 mm ball at that point.
    """
    zooms = np.array(zooms, dtype=np.float64)
    affine = np.diag([-zooms[0], -zooms[1], -zooms[2], 1.0])
    affine[:3, 3] = zooms * (np.array(shape) - 1) / 2
    world = apply_affine(affine, np.indices(shape).reshape(3, -1).T).reshape(*shape, 3)
    inside = ((world / list(radii_mm)) ** 2).sum(-1) < 1
    data = np.where(inside, 100.0, 0.0)
    if blob_world is None:
        data += np.random.default_rng(0).normal(0, 5, shape)
    else:
        near_blob = np.linalg.norm(world - np.array(blob_world), axis=-1) < 6
        data[near_blob] = 0.0
    return nib.Nifti1Image(data.astype(np.float32), affine)


@pytest.mark.parametrize(
    ("zooms", "shape", "blob"),
    [
        ((1.0, 1.0, 1.0), (180, 220, 165), (20.0, -30.0, 15.0)),
        ((1.2, 1.0, 1.5), (150, 220, 110), (20.0, -30.0, 15.0)),
        ((0.8, 0.8, 4.0), (200, 200, 35), (15.0, -25.0, 12.0)),
        # near frontal pole (>80 mm from centre): kept in full padded dense volume
        ((1.0, 1.0, 1.0), (180, 220, 165), (0.0, 82.0, 0.0)),
    ],
)
def test_dense_affine_locates_blob_at_native_spacing(model: BigFomo, zooms, shape, blob):
    sample = model.transform({"image": make_head(zooms, blob_world=blob, shape=shape)})
    volume = sample["volume"].float().numpy()
    input_affine = sample["input_affine"]
    assert all(s >= i and s % p == 0 for s, i, p in zip(volume.shape, IMG_SIZE, PATCH_SIZE))

    # Native zooms preserved, axes oriented to RAS
    np.testing.assert_allclose(input_affine[:3, :3], np.diag(zooms), atol=1e-6)
    # the blob is the only dark component that doesn't touch the volume border
    dark, _ = ndimage.label(volume < (volume.max() + volume.min()) / 2)
    edges = [dark[[0, -1]], dark[:, [0, -1]], dark[:, :, [0, -1]]]
    border = set(np.concatenate([edge.ravel() for edge in edges])) | {0}
    interior = [label for label in np.unique(dark) if label not in border]
    assert len(interior) == 1
    found = apply_affine(input_affine, np.argwhere(dark == interior[0]).mean(0))
    assert np.linalg.norm(found - blob) < max(zooms), found


def test_ignores_brain_mask_and_mni_affine(model: BigFomo):
    image = make_head(zooms=(1.0, 1.0, 1.0), shape=(171, 205, 139))
    mask_arr = np.zeros(image.shape, dtype=np.uint8)
    mask_arr[10:40, 10:40, 10:40] = 1
    brain_mask = nib.Nifti1Image(mask_arr, image.affine)
    mni_affine = np.eye(4) * 2.0
    mni_affine[3, 3] = 1.0

    plain = model.transform({"image": image})
    with_extras = model.transform(
        {"image": image, "brain_mask": brain_mask, "mni_affine": mni_affine}
    )
    torch.testing.assert_close(plain["volume"], with_extras["volume"])
    np.testing.assert_array_equal(plain["input_affine"], with_extras["input_affine"])
    assert plain["crop_offset"] == with_extras["crop_offset"]
    assert plain["image_box"] == with_extras["image_box"]


def test_zscore_min_padding_and_center_crop(model: BigFomo):
    # Odd and even shapes, both <160 (padded) and >160 (padded to mult of 8 + center-cropped)
    image = make_head(zooms=(1.0, 1.0, 1.0), shape=(121, 201, 100), radii_mm=(50.0, 70.0, 40.0))
    sample = model.transform({"image": image})
    volume = sample["volume"].float()
    # 121 -> 160 (pad_start=19, end=140); 201 -> 208 (pad_start=3, end=204); 100 -> 160 (30..130)
    assert volume.shape == (160, 208, 160)
    assert sample["image_box"] == ((19, 3, 30), (140, 204, 130))
    # X/Z < 160 -> offset 0; Y=201 >= 160 -> pad_start + (201 - 160) // 2 = 3 + 20 = 23
    assert sample["crop_offset"] == (0, 23, 0)

    data = np.asarray(image.dataobj)
    zscored = (data - data.mean()) / data.std()
    pad_val = float(zscored.min())
    assert pad_val < -0.2  # MRI background is negative after whole-volume z-score

    # padded borders must match volume.min(), not 0.0 (upstream Torch_Pad(pad_value="min"))
    for border in (volume[:19], volume[140:], volume[:, :3], volume[:, 204:], volume[:, :, :30]):
        assert torch.allclose(border, torch.full_like(border, pad_val), atol=1e-5)
    assert not torch.allclose(volume[:19], torch.zeros_like(volume[:19]))

    # stored LPI: voxel (0, 20, 0) is RAS voxel (120, 180, 99), landing at (139, 183, 129)
    assert abs(volume[139, 183, 129] - zscored[0, 20, 0]) < 1e-4

    # _center_crop matches upstream Torch_Pad + Torch_CenterCrop exactly
    crop = model._center_crop(sample)
    assert crop.shape == IMG_SIZE
    ras_z = np.flip(zscored, axis=(0, 1, 2)).copy()
    expected_y = torch.from_numpy(ras_z[:, 20:180, :])
    torch.testing.assert_close(crop[19:140, :, 30:130], expected_y, atol=1e-5, rtol=1e-5)


def test_dense_placement_h_major_order_and_mask(shallow_model: BigFomo):
    # Single-window padded volume (120x120x100 -> 160^3) and multi-window volume (160x200x160)
    small = shallow_model.transform(
        {"image": make_head((1.0, 1.0, 1.0), shape=(120, 120, 100), radii_mm=(45.0, 45.0, 40.0))}
    )
    large = shallow_model.transform(
        {"image": make_head((1.0, 1.0, 1.0), shape=(160, 200, 160), radii_mm=(60.0, 85.0, 60.0))}
    )
    assert small["volume"].shape == IMG_SIZE
    assert large["volume"].shape == (160, 200, 160)

    out_small, out_large = shallow_model.forward_embeddings([small, large], return_dense=True)
    eva = shallow_model.encoder_eva
    gx, gy, gz = GRID

    # Single-window: dense[x, y, z] must equal norm(embed(patch[x, y, z]) + pos_embed[y, x, z])
    dense_small = out_small["dense_embedding"]
    mask_small = out_small["dense_mask"]
    assert dense_small.shape == (*GRID, EMBED_DIM)
    assert mask_small.shape == GRID and mask_small.dtype == torch.bool
    # image_box = ((20, 20, 30), (140, 140, 130)) -> kept patches [2:18, 2:18, 3:17]
    expected_mask = torch.zeros(GRID, dtype=torch.bool)
    expected_mask[2:18, 2:18, 3:17] = True
    assert torch.equal(mask_small, expected_mask)

    vol_s = small["volume"].float()
    for x, y, z in [(0, 0, 0), (3, 14, 7), (17, 2, 19)]:
        patch = vol_s[8 * x : 8 * x + 8, 8 * y : 8 * y + 8, 8 * z : 8 * z + 8]
        token = shallow_model.embed(patch[None, None]).reshape(EMBED_DIM)
        # h-major index: (y * gx + x) * gz + z (swapped x/y vs C-order, matching spatial_to_tokens)
        pos_idx = (y * gx + x) * gz + z
        expected = eva.norm(token + eva.pos_embed[0, pos_idx])
        torch.testing.assert_close(dense_small[x, y, z], expected, atol=1e-4, rtol=1e-4)

    # Multi-window: overlapping patches average across all covering 160^3 windows
    dense_large = out_large["dense_embedding"]
    assert out_large["dense_mask"].all()
    vol_l = large["volume"].float()
    xs_list, ys_list, zs_list = sliding_window_steps(tuple(vol_l.shape))
    assert len(ys_list) == 2
    for x, y, z in [(4, 0, 5), (4, 10, 5), (4, dense_large.shape[1] - 1, 5)]:
        patch = vol_l[8 * x : 8 * x + 8, 8 * y : 8 * y + 8, 8 * z : 8 * z + 8]
        raw = shallow_model.embed(patch[None, None]).reshape(EMBED_DIM)
        preds = []
        for xs in xs_list:
            for ys in ys_list:
                for zs in zs_list:
                    lx, ly, lz = x - xs // 8, y - ys // 8, z - zs // 8
                    if 0 <= lx < gx and 0 <= ly < gy and 0 <= lz < gz:
                        pos_idx = (ly * gx + lx) * gz + lz
                        preds.append(eva.norm(raw + eva.pos_embed[0, pos_idx]))
        expected = torch.stack(preds).mean(0)
        torch.testing.assert_close(dense_large[x, y, z], expected, atol=1e-4, rtol=1e-4)


def test_forward_embeddings(model: BigFomo):
    compact = model.transform({"image": make_head((1.0, 1.0, 1.0), shape=(140, 150, 130))})
    elongated = model.transform({"image": make_head((1.2, 1.0, 1.5), shape=(150, 200, 110))})
    samples = [compact, elongated]
    outputs = model.forward_embeddings(samples, return_dense=True)

    assert model.patch_size == PATCH_SIZE
    assert len(outputs) == 2
    for sample, output in zip(samples, outputs):
        expected_grid = tuple(s // p for s, p in zip(sample["volume"].shape, PATCH_SIZE))
        assert output["global_embedding"].shape == (EMBED_DIM,)
        assert output["dense_embedding"].shape == (*expected_grid, EMBED_DIM)
        assert output["dense_mask"].shape == expected_grid
        assert output["dense_mask"].dtype == torch.bool
        assert output["dense_affine"] is sample["input_affine"]
        torch.testing.assert_close(
            output["global_embedding"], output["dense_embedding"].reshape(-1, EMBED_DIM).mean(0)
        )

    # Single-window sample: return_dense=False matches return_dense=True global_embedding exactly
    alone_compact = model.forward_embeddings([compact])[0]
    assert alone_compact["dense_embedding"] is None
    assert alone_compact["dense_mask"] is None
    torch.testing.assert_close(alone_compact["global_embedding"], outputs[0]["global_embedding"])

    # Batched return_dense=False matches single-sample calls
    batched_global = model.forward_embeddings(samples, return_dense=False)
    for sample, out in zip(samples, batched_global):
        assert out["dense_embedding"] is None
        torch.testing.assert_close(
            out["global_embedding"], model.forward_embeddings([sample])[0]["global_embedding"]
        )
    assert not torch.allclose(
        batched_global[0]["global_embedding"], batched_global[1]["global_embedding"]
    )


def test_last_layer_readout_only(model: BigFomo):
    # Only last-layer readout is exposed (no intermediate readout / layers option)
    for fn in (BigFomo.__init__, BigFomo.encode, big_fomo_b):
        params = inspect.signature(fn).parameters
        assert "readout" not in params
        assert "dense_readout" not in params
        assert "layers" not in params
        assert "dense_layers" not in params

    volumes = torch.randn(1, 1, *IMG_SIZE)
    eva = model.encoder_eva
    tokens = rearrange(model.embed(volumes), "b c x y z -> b (y x z) c")
    tokens, rope, _ = eva._pos_embed(tokens)
    for block in eva.blocks:
        tokens = block(tokens, rope=rope)
    torch.testing.assert_close(model.encode(volumes), eva.norm(tokens))


def test_constant_volume_finite(model: BigFomo):
    zeros = nib.Nifti1Image(np.zeros((64, 64, 64), dtype=np.float32), np.eye(4))
    sample = model.transform({"image": zeros})
    assert sample["volume"].shape == IMG_SIZE
    assert torch.isfinite(sample["volume"]).all()
    assert np.isfinite(sample["input_affine"]).all()


def test_pretrained_keys():
    model = big_fomo_b()  # strict load of embed.* and encoder_eva.*
    _, embed_dim, depth, _ = SIZES["B"]
    assert model.name == "big_fomo_b"
    assert model.embed_dim == embed_dim
    assert len(model.encoder_eva.blocks) == depth


@requires_cuda
def test_pretrained():
    model = big_fomo_b().cuda()
    samples = [
        model.transform({"image": make_head(zooms, shape=shape)})
        for zooms, shape in [((1.0,) * 3, (150, 150, 150)), ((1.2, 1.0, 1.5), (150, 200, 110))]
    ]
    batched = model.forward_embeddings(samples, return_dense=True)
    for sample, output in zip(samples, batched):
        expected_grid = tuple(s // p for s, p in zip(sample["volume"].shape, PATCH_SIZE))
        assert output["dense_embedding"].shape == (*expected_grid, model.embed_dim)
        assert output["dense_mask"].shape == expected_grid
        assert torch.isfinite(output["dense_embedding"]).all()
        alone = model.forward_embeddings([sample], return_dense=True)[0]
        torch.testing.assert_close(
            output["global_embedding"], alone["global_embedding"], atol=0.05, rtol=0.05
        )
