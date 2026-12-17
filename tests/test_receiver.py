import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from ai_pusch.demapper import data_symbol_dmrs_distance
from ai_pusch.evaluate_all import mcnemar_p, wilson
from ai_pusch.network import ChannelRefiner
from ai_pusch.system import LinkConfig, PUSCHLink


@pytest.fixture(scope="module")
def link():
    torch.manual_seed(0)
    return PUSCHLink(LinkConfig(), device="cpu")


def test_cnn_starts_as_identity(link):
    _, y, _, no, _ = link.sample_batch(2, (4.0, 4.0), (0.0, 5.0))
    h_ls, err = link.ls_estimator(y, no)
    assert torch.equal(ChannelRefiner()(h_ls, err), h_ls)


def test_maxlog_detector_reproduces_sionna_default(link):
    _, y, _, no, _ = link.sample_batch(2, (6.0, 6.0), (8.0, 18.0))
    h, e = link.ls_estimator(y, no)
    ours = link.make_detector("maxlog")(y, h, e, no)
    default = link.baseline_receiver._mimo_detector(y, h, e, no)
    assert torch.equal(ours, default)


def test_dmrs_distance_feature(link):
    d = data_symbol_dmrs_distance(link.transmitter.resource_grid)
    assert d.numel() == 13 * 48 + 24  # 13 data symbols + half of the DMRS symbol
    assert d.min() == 0 and math.isclose(d.max().item(), 11 / 13, rel_tol=1e-6)


def test_lmmse_beats_ls_at_low_snr(link):
    def nmse(a, b):
        return ((a - b).abs().pow(2).sum() / b.abs().pow(2).sum()).item()

    _, y, h, no, _ = link.sample_batch(8, (0.0, 0.0), (0.0, 8.0))
    with torch.no_grad():
        h_ls, _ = link.ls_estimator(y, no)
        h_mm, _ = link.lmmse_estimator()(y, no)
    t = link.align_true_channel(h, h_ls)
    assert nmse(h_mm, t) < nmse(h_ls, t)


def test_second_dmrs_symbol_costs_data_resource_elements(link):
    two = PUSCHLink(replace(LinkConfig(), dmrs_additional_position=1), device="cpu")
    assert two.transmitter.resource_grid.pilot_pattern.mask[0, 0].any(dim=1).sum() == 2
    # 24 fewer data REs; NR's TBS formula caps REs at 156 per PRB, so the
    # transport block keeps its size and the effective code rate rises.
    one_re = link.transmitter.resource_grid.num_data_symbols
    two_re = two.transmitter.resource_grid.num_data_symbols
    assert one_re - two_re == 24
    assert two.pusch_configs[0].tb_size == link.pusch_configs[0].tb_size


def test_statistics_helpers():
    a = np.array([True] * 20 + [False] * 80)
    assert mcnemar_p(a, a) == 1.0
    assert mcnemar_p(a, np.zeros(100, dtype=bool)) < 1e-5
    lo, hi = wilson(0, 960)
    assert lo == 0.0 and hi < 0.005
