"""Pair features: relative positions, pair masks, outer ops, and distance bins."""

from __future__ import annotations

import torch

from oplm.fold.pair import (
    RelativePositionEncoding,
    distance_bins,
    outer_product_difference,
    outer_sum,
    pair_mask,
    relpos_features,
    token_bond_rows,
)


def _indices(L: int = 12) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    asym = torch.tensor([[0] * 5 + [1] * 4 + [2] * 3])
    residue = torch.tensor([list(range(5)) + list(range(4)) + list(range(3))])
    entity = torch.tensor([[0] * 5 + [1] * 4 + [1] * 3])
    sym = torch.tensor([[0] * 5 + [0] * 4 + [1] * 3])
    token = torch.arange(L)[None]
    mask = torch.ones(1, L, dtype=torch.bool)
    mask[0, 10:] = False
    coords = torch.randn(1, L, 3, generator=g) * 10
    return {
        "asym": asym,
        "residue": residue,
        "entity": entity,
        "sym": sym,
        "token": token,
        "mask": mask,
        "coords": coords,
    }


def test_relpos_feature_semantics() -> None:
    ix = _indices()
    f = relpos_features(
        ix["residue"], ix["asym"], ix["sym"], ix["entity"], ix["token"], r_max=32, s_max=2
    )
    assert f.shape == (1, 12, 12, 139) and f.dtype == torch.float32
    assert f[0, 1, 0, 33] == 1 and f[0, 1, 0, 66 + 65] == 1
    assert f[0, 0, 5, 65] == 1 and f[0, 0, 5, 66 + 65] == 1 and f[0, 0, 5, 133 + 2] == 1
    assert f[0, 0, 9, 133 + 1] == 1
    assert f[0, 0, 1, 133 + 5] == 1 and f[0, 0, 1, 132] == 1 and f[0, 0, 5, 132] == 0
    assert f[0, 9, 10, 132] == 1
    assert torch.equal(f.sum(-1), torch.full((1, 12, 12), 3.0) + f[..., 132])


def test_pair_ops_shapes_and_values() -> None:
    ix = _indices()
    torch.manual_seed(0)
    relpos = RelativePositionEncoding(16, r_max=32, s_max=2)
    z = relpos(ix["residue"], ix["asym"], ix["sym"], ix["entity"], ix["token"])
    assert z.shape == (1, 12, 12, 16)
    pm = pair_mask(ix["mask"])
    assert pm.shape == (1, 12, 12) and pm[0, 0, 9] == 1.0 and pm[0, 0, 10] == 0.0
    a, b = torch.randn(1, 12, 8), torch.randn(1, 12, 8)
    s = outer_sum(a, b)
    torch.testing.assert_close(s[0, 2, 5], a[0, 2] + b[0, 5])
    opd = outer_product_difference(a)
    torch.testing.assert_close(opd[0, 2, 5], torch.cat([a[0, 2] * a[0, 5], a[0, 2] - a[0, 5]]))


def test_distance_bins_are_strict_upper_counts() -> None:
    coords = torch.tensor([[[0.0, 0, 0], [3.25, 0, 0], [4.0, 0, 0], [60.0, 0, 0]]])
    boundaries = torch.linspace(3.25, 50.75, 38)
    bins = distance_bins(coords, boundaries)
    assert bins[0, 0, 0] == 0 and bins[0, 0, 1] == 0  # d <= 3.25 -> bin 0 (strict >)
    assert bins[0, 0, 2] == 1 and bins[0, 0, 3] == 38


def test_relpos_row_slice_matches_full() -> None:
    ix = _indices()
    torch.manual_seed(0)
    full_f = relpos_features(
        ix["residue"], ix["asym"], ix["sym"], ix["entity"], ix["token"], r_max=32, s_max=2
    )
    sl_f = relpos_features(
        ix["residue"],
        ix["asym"],
        ix["sym"],
        ix["entity"],
        ix["token"],
        r_max=32,
        s_max=2,
        row_slice=slice(2, 7),
    )
    assert sl_f.shape == (1, 5, 12, 139)
    assert torch.equal(sl_f, full_f[:, 2:7])

    relpos = RelativePositionEncoding(16, r_max=32, s_max=2)
    full_z = relpos(ix["residue"], ix["asym"], ix["sym"], ix["entity"], ix["token"])
    sl_z = relpos(
        ix["residue"], ix["asym"], ix["sym"], ix["entity"], ix["token"], row_slice=slice(2, 7)
    )
    assert sl_z.shape == (1, 5, 12, 16)
    torch.testing.assert_close(sl_z, full_z[:, 2:7])


def test_token_bond_rows_block_local_matches_full() -> None:
    src = torch.tensor([[0, 2, 1, 0, 99], [1, 3, 3, 5, 0]])
    dst = torch.tensor([[1, 4, 0, 0, -1], [4, 3, 4, 0, 0]])
    mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
    full = token_bond_rows(src, dst, mask, n_tokens=6, row_slice=slice(None))
    assert full.shape == (2, 6, 6, 1) and full.dtype == torch.float32
    # Symmetrized and clamped to 1.0 even with duplicate edge (0, 1) / (1, 0).
    assert full[0, 0, 1, 0] == 1.0 and full[0, 1, 0, 0] == 1.0
    assert full[0, 2, 4, 0] == 1.0 and full[0, 4, 2, 0] == 1.0
    assert full[0, 0, 0, 0] == 0.0  # masked out
    assert full[1, 1, 4, 0] == 1.0 and full[1, 4, 1, 0] == 1.0
    assert full[1, 3, 3, 0] == 1.0  # self-loop
    assert full[1, 3, 4, 0] == 0.0 and full[1, 5, 0, 0] == 0.0

    for sl in (slice(1, 4), slice(4, 6), slice(0, 0), slice(-2, None)):
        chunk = token_bond_rows(src, dst, mask, n_tokens=6, row_slice=sl)
        torch.testing.assert_close(chunk, full[:, sl])

    # Empty edge dimension returns zeros cleanly.
    empty = token_bond_rows(
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.bool),
        n_tokens=6,
        row_slice=slice(1, 4),
    )
    assert empty.shape == (2, 3, 6, 1) and empty.dtype == torch.float32 and empty.sum() == 0
