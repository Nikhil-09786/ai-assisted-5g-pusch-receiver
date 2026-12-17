"""Sionna setup for a two-user 5G NR PUSCH uplink experiment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sionna.phy.channel import OFDMChannel, gen_single_sector_topology
from sionna.phy.channel.tr38901 import PanelArray, UMi
from sionna.phy.mimo import StreamManagement
from sionna.phy.nr import (
    PUSCHConfig,
    PUSCHLSChannelEstimator,
    PUSCHReceiver,
    PUSCHTransmitter,
)
from sionna.phy.utils import ebnodb2no

from .demapper import EqualizerDemapperDetector, NeuralDemapper
from .network import ChannelRefiner, LearnedPUSCHEstimator


@dataclass(frozen=True)
class LinkConfig:
    """Small, reproducible link settings suitable for a notebook run."""

    num_users: int = 2
    num_rx_rows: int = 2
    num_rx_cols: int = 2
    num_prbs: int = 4
    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_khz: int = 30
    min_training_speed_mps: float = 0.0
    max_training_speed_mps: float = 8.0
    min_test_speed_mps: float = 8.0
    max_test_speed_mps: float = 18.0
    # 0: one front-loaded DMRS symbol (default); 1: a second DMRS symbol later
    # in the slot (better time tracking, fewer data REs).
    dmrs_additional_position: int = 0


class PUSCHLink:
    """Owns transmitter, channel, LS baseline, and receiver variants."""

    def __init__(
        self,
        config: LinkConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or LinkConfig()
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        base = PUSCHConfig()
        base.carrier.n_size_grid = self.config.num_prbs
        base.carrier.subcarrier_spacing = self.config.subcarrier_spacing_khz
        base.num_antenna_ports = 1
        base.num_layers = 1
        base.dmrs.num_cdm_groups_without_data = 1
        base.dmrs.additional_position = self.config.dmrs_additional_position
        base.dmrs.dmrs_port_set = [0]
        self.pusch_configs = [base]
        for user_index in range(1, self.config.num_users):
            user = base.clone()
            user.dmrs.dmrs_port_set = [user_index]
            self.pusch_configs.append(user)

        self.transmitter = PUSCHTransmitter(self.pusch_configs, device=self.device)
        association = np.ones((1, self.config.num_users), dtype=bool)
        self.stream_management = StreamManagement(association, 1)

        base_config = self.pusch_configs[0]
        self.ls_estimator = PUSCHLSChannelEstimator(
            self.transmitter.resource_grid,
            dmrs_length=base_config.dmrs.length,
            dmrs_additional_position=base_config.dmrs.additional_position,
            num_cdm_groups_without_data=(
                base_config.dmrs.num_cdm_groups_without_data
            ),
            interpolation_type="lin",
            device=self.device,
        )

        bs_array = PanelArray(
            num_rows_per_panel=self.config.num_rx_rows,
            num_cols_per_panel=self.config.num_rx_cols,
            polarization="dual",
            polarization_type="cross",
            antenna_pattern="38.901",
            carrier_frequency=self.config.carrier_frequency_hz,
            device=self.device,
        )
        ut_array = PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=self.config.carrier_frequency_hz,
            device=self.device,
        )
        self.channel_model = UMi(
            carrier_frequency=self.config.carrier_frequency_hz,
            o2i_model="low",
            ut_array=ut_array,
            bs_array=bs_array,
            direction="uplink",
            enable_pathloss=False,
            enable_shadow_fading=False,
            device=self.device,
        )
        self._topology_batch_size: int | None = None
        self.channel = OFDMChannel(
            self.channel_model,
            self.transmitter.resource_grid,
            normalize_channel=True,
            return_channel=True,
            device=self.device,
        )

        self.baseline_receiver = PUSCHReceiver(
            self.transmitter,
            stream_management=self.stream_management,
            return_tb_crc_status=True,
            device=self.device,
        )
        self.perfect_csi_receiver = PUSCHReceiver(
            self.transmitter,
            channel_estimator="perfect",
            stream_management=self.stream_management,
            return_tb_crc_status=True,
            device=self.device,
        )

    def set_topology(
        self,
        batch_size: int,
        min_speed_mps: float,
        max_speed_mps: float,
    ) -> None:
        if (
            self._topology_batch_size is not None
            and batch_size != self._topology_batch_size
        ):
            # Sionna freezes topology tensor shapes after the first call.
            # Evaluation latency warm-up uses batch size 1 before the main batch.
            self.channel_model.reset_topology()
        self._topology_batch_size = batch_size
        topology = gen_single_sector_topology(
            batch_size=batch_size,
            num_ut=self.config.num_users,
            scenario="umi",
            min_ut_velocity=min_speed_mps,
            max_ut_velocity=max_speed_mps,
            device=self.device,
        )
        self.channel_model.set_topology(*topology)

    def noise_variance(self, batch_size: int, ebno_db: torch.Tensor) -> torch.Tensor:
        base_config = self.pusch_configs[0]
        return ebnodb2no(
            ebno_db,
            int(base_config.tb.num_bits_per_symbol),
            float(base_config.tb.target_coderate.item()),
            self.transmitter.resource_grid,
        )

    def sample_batch(
        self,
        batch_size: int,
        ebno_range_db: tuple[float, float],
        speed_range_mps: tuple[float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate transmitted bits, received grid, channel, and noise power."""
        self.set_topology(batch_size, *speed_range_mps)
        ebno_db = torch.empty(batch_size, device=self.device).uniform_(
            float(ebno_range_db[0]), float(ebno_range_db[1])
        )
        no = self.noise_variance(batch_size, ebno_db)
        x, bits = self.transmitter(batch_size)
        y, h_true = self.channel(x, no)
        return bits, y, h_true, no, ebno_db

    def align_true_channel(
        self,
        h_true: torch.Tensor,
        h_estimate: torch.Tensor,
    ) -> torch.Tensor:
        """Map the simulator channel to the estimator's effective subcarriers."""
        if h_true.shape[-1] != h_estimate.shape[-1]:
            indices = torch.as_tensor(
                self.transmitter.resource_grid.effective_subcarrier_ind,
                dtype=torch.long,
                device=h_true.device,
            )
            h_true = h_true.index_select(-1, indices)
        if h_true.shape != h_estimate.shape:
            raise ValueError(
                "True and estimated channel shapes differ after subcarrier alignment: "
                f"{tuple(h_true.shape)} vs {tuple(h_estimate.shape)}. "
                "Check the PUSCH layer/antenna configuration."
            )
        return h_true

    def lmmse_estimator(self):
        """Conventional LMMSE estimator with covariances from training speeds."""
        if getattr(self, "_lmmse", None) is None:
            from .lmmse import load_or_estimate_covariances, make_lmmse_estimator

            pos = self.pusch_configs[0].dmrs.additional_position
            r_t, r_f = load_or_estimate_covariances(
                self, f"artifacts/covariances_dmrs{pos}.pt"
            )
            self._lmmse = make_lmmse_estimator(self, r_t, r_f)
        return self._lmmse

    def base_estimator(self, name: str):
        if name == "lmmse":
            return self.lmmse_estimator()
        if name == "ls":
            return self.ls_estimator
        raise ValueError(f"unknown base estimator {name!r}")

    def make_learned_receiver(self, refiner: ChannelRefiner) -> PUSCHReceiver:
        learned_estimator = LearnedPUSCHEstimator(self.ls_estimator, refiner)
        return PUSCHReceiver(
            self.transmitter,
            channel_estimator=learned_estimator,
            stream_management=self.stream_management,
            return_tb_crc_status=True,
            device=self.device,
        )

    @property
    def num_bits_per_symbol(self) -> int:
        return int(self.pusch_configs[0].tb.num_bits_per_symbol)

    def make_detector(
        self, demapper: str | NeuralDemapper = "maxlog"
    ) -> EqualizerDemapperDetector:
        return EqualizerDemapperDetector(
            self.transmitter.resource_grid,
            self.stream_management,
            self.num_bits_per_symbol,
            demapper=demapper,
            device=self.device,
        )

    def make_receiver(
        self,
        refiner: ChannelRefiner | None = None,
        demapper: str | NeuralDemapper = "maxlog",
        perfect_csi: bool = False,
        base: str = "ls",
    ) -> PUSCHReceiver:
        """Build a receiver: base estimator (LS or LMMSE), optional CNN
        refinement on top of it, and a demapper."""
        if perfect_csi:
            estimator = "perfect"
        elif refiner is not None:
            estimator = LearnedPUSCHEstimator(self.base_estimator(base), refiner)
        else:
            estimator = self.base_estimator(base)
        return PUSCHReceiver(
            self.transmitter,
            channel_estimator=estimator,
            mimo_detector=self.make_detector(demapper),
            stream_management=self.stream_management,
            return_tb_crc_status=True,
            device=self.device,
        )

    def coded_bits(self, bits: torch.Tensor) -> torch.Tensor:
        """Scrambled LDPC codeword bits, aligned with layer-demapped LLRs."""
        return self.transmitter._tb_encoder(bits)
