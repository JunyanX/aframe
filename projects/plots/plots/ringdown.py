"""Ringdown sensitive volume, the counterpart of `plots.main`.

It differs from the CBC path in the target population, and it has no
GWTC-3 comparison.
"""

from pathlib import Path

import numpy as np
from ledger.injections import RingdownInjectionParameterSet
from scipy import stats
from utils.logging import configure_logging

from plots.core.constants import DEFAULT_NUM_FAR_POINTS
from plots.core.data import AnalysisData
from plots.core.sv import SensitiveVolumePlot, compute_sensitive_volume
from plots.main import _apply_vetos, analysis_span
from plots.vetos import VETO_CATEGORIES


def log_remnant_mass_target(
    draws: RingdownInjectionParameterSet, combo: tuple, sigma: float
) -> np.ndarray:
    """Log density of the log-normal remnant mass target at each draw."""
    return stats.lognorm.logpdf(
        draws.remnant_mass_source, sigma, scale=combo[0]
    )


def main(
    background: Path,
    foreground: Path,
    rejected_params: Path,
    ifos: list[str],
    remnant_mass_combos: list[float],
    output_file: Path,
    plot_file: Path,
    log_file: Path | None = None,
    max_far: float = 365,
    num_far_points: int = DEFAULT_NUM_FAR_POINTS,
    sigma: float = 0.1,
    verbose: bool = False,
    vetos: list[VETO_CATEGORIES] | None = None,
    veto_definer_file: Path | None = None,
    veto_segments: Path | None = None,
) -> None:
    """Compute and plot the sensitive volume of a ringdown analysis.

    Only the remnant mass and redshift are reweighted, so the volume is
    for the epsilon and quality distributions the injections were drawn
    from.

    Args:
        remnant_mass_combos:
            Median source-frame remnant masses in solar masses, one per
            panel. Medians, not arithmetic means.
        sigma:
            Standard deviation of log remnant mass. Dimensionless.

    The other arguments work as in `plots.main.sensitive_volume`.
    """
    configure_logging(log_file, verbose)
    data = AnalysisData.load(background, foreground, rejected_params)
    if vetos is not None:
        start, stop = analysis_span(data.background)
        data = _apply_vetos(
            data,
            vetos,
            ifos,
            start,
            stop,
            veto_definer_file=veto_definer_file,
            veto_segments=veto_segments,
        )

    result = compute_sensitive_volume(
        data,
        mass_combos=[(m,) for m in remnant_mass_combos],
        max_far=max_far,
        num_far_points=num_far_points,
        sigma=sigma,
        log_mass_target=log_remnant_mass_target,
    )

    def title(combo):
        return (
            rf"$$M_f={combo[0]:g}\,M_\odot\text{{ (source), }}"
            rf"\sigma_{{\ln M}}={sigma}$$"
        )

    SensitiveVolumePlot(result, title_fn=title).save(output_file, plot_file)
