import h5py
import numpy as np
import pytest
from ledger.events import EventSet, RingdownRecoveredInjectionSet
from ledger.injections import (
    RingdownInjectionParameterSet,
    RingdownParameterSet,
)
from plots.cli import main
from plots.ringdown import log_remnant_mass_target
from utils.cosmology import DEFAULT_COSMOLOGY


@pytest.fixture
def campaign(tmp_path):
    """A small, deterministic campaign written under tmp_path.

    Sized so the assertions stay meaningful: enough background ranks for
    a FAR grid.
    """
    rng = np.random.default_rng(17)
    n_fore, n_rej, n_back = 4000, 4000, 5000

    def draw(n):
        return {
            "frequency": np.exp(rng.uniform(np.log(40), np.log(1000), n)),
            "quality": rng.uniform(2, 20, n),
            "epsilon": rng.uniform(0, 0.1, n),
            "phase": rng.uniform(0, 2 * np.pi, n),
            "inclination": np.arccos(rng.uniform(-1, 1, n)),
            "distance": rng.uniform(100, 20000, n),
            "ra": rng.uniform(0, 2 * np.pi, n),
            "dec": np.arcsin(rng.uniform(-1, 1, n)),
            "psi": rng.uniform(0, np.pi, n),
            "snr": rng.uniform(4, 40, n),
            "ifo_snrs": rng.uniform(3, 30, (n, 2)),
            "log_pdf_redshift": np.zeros(n),
            "log_pdf_mass_source": np.zeros(n),
            "log_pdf_spin": np.zeros(n),
        }

    # One year of background livetime, so the FAR grid has ranks to work
    # with at the default max_far.
    tb = 60 * 60 * 24 * 365.25
    background = EventSet(
        detection_statistic=rng.normal(0, 1, n_back),
        detection_time=rng.uniform(0, tb, n_back),
        shift=np.zeros((n_back, 2)),
        Tb=tb,
    )
    back_path = tmp_path / "background.hdf5"
    background.write(back_path)

    fore = draw(n_fore)
    foreground = RingdownRecoveredInjectionSet(
        detection_statistic=rng.normal(2, 1, n_fore),
        detection_time=rng.uniform(0, tb, n_fore),
        injection_time=rng.uniform(0, tb, n_fore),
        shift=np.zeros((n_fore, 2)),
        Tb=tb,
        ifos=["H1", "L1"],
        sample_rate=2048.0,
        duration=4.0,
        right_pad=2.0,
        num_injections=n_fore,
        **fore,
    )
    fore_path = tmp_path / "foreground.hdf5"
    foreground.write(fore_path)

    rej = draw(n_rej)
    rejected = RingdownInjectionParameterSet(ifos=["H1", "L1"], **rej)
    rej_path = tmp_path / "rejected-parameters.hdf5"
    rejected.write(rej_path)

    return back_path, fore_path, rej_path


def test_cli_writes_both_outputs(campaign, tmp_path):
    back, fore, rej = campaign
    out = tmp_path / "cli"
    main(
        [
            "--waveform_type",
            "ringdown",
            "--background",
            str(back),
            "--foreground",
            str(fore),
            "--rejected_params",
            str(rej),
            "--ifos",
            "[H1,L1]",
            "--remnant_mass_combos",
            "[40,80,120,150]",
            "--output_file",
            str(out / "sensitive_volume.hdf5"),
            "--plot_file",
            str(out / "sensitive_volume.html"),
        ]
    )
    with h5py.File(out / "sensitive_volume.hdf5") as f:
        groups = sorted(k for k in f if k not in ("fars", "thresholds"))
    assert groups == ["120.0", "150.0", "40.0", "80.0"]


def test_target_is_log_normal_in_source_frame_mass():
    # One draw at z = 1, where the source-frame mass is half the
    # detector-frame mass
    one = np.ones(1)
    draws = RingdownParameterSet(
        frequency=150 * one,
        quality=10 * one,
        epsilon=0.05 * one,
        phase=one,
        inclination=one,
        distance=DEFAULT_COSMOLOGY.luminosity_distance(one).value,
        ra=one,
        dec=one,
        psi=one,
    )
    median, sigma = draws.remnant_mass[0] / 2, 0.1
    np.testing.assert_allclose(
        log_remnant_mass_target(draws, (median,), sigma),
        -np.log(median * sigma * np.sqrt(2 * np.pi)),
    )
