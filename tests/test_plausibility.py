"""The localisation gate, and the invariants that make it safe to ship.

This gate withholds a lesion call when the classifier is only marginally over its
threshold and the lesion map cannot corroborate it. It runs on every scan and it
changes what a visitor is told about a medical image, so the tests below are less
about the happy path than about the four ways it could do harm:

* firing on a film the classifier never flagged -- inventing a finding
* overriding a confident classifier -- suppressing real disease the decoder missed
* moving the calibrated threshold -- the specificity-for-sensitivity trade this
  project has already refused once
* raising on a degenerate map -- taking down /api/scan for every visitor

Synthetic and torch-free throughout, matching `onnm.plausibility` itself, so this
runs in CI without the GPU stack.
"""

from __future__ import annotations

import numpy as np
import pytest

from onnm.plausibility import (
    DEFAULT_CONFIDENCE_CEILING,
    DEFAULT_MAP_CUT,
    REASON_CODE,
    assess,
)

#: The serving threshold of v2.0.0. Used as a realistic value rather than a round
#: one, so the tests exercise the arithmetic the site actually performs.
THRESHOLD = 0.3614


def _quiet(value: float = 0.02, size: int = 64) -> np.ndarray:
    """A map that finds nothing: confidently empty everywhere."""
    return np.full((size, size), value)


def _with_lesion(peak: float = 0.9, size: int = 64) -> np.ndarray:
    """A map with one compact confident region, as a trained head emits."""
    heat = np.full((size, size), 0.02)
    heat[20:32, 20:32] = peak
    return heat


# ---------------------------------------------------------------------------
# What it is for
# ---------------------------------------------------------------------------
def test_a_marginal_call_with_no_localisation_is_withheld():
    """The case this exists for.

    Just over the threshold, and the locator finds nothing anywhere. That is the
    signature of a texture response on complex bone -- the normal ankle and the
    femoral head that started this work.
    """
    verdict = assess(_quiet(), lesion_probability=0.45, threshold=THRESHOLD)

    assert verdict.withheld is True
    assert verdict.reason == REASON_CODE
    assert verdict.message  # a visitor is told why, not just that
    assert verdict.signals["map_peak"] == pytest.approx(0.02)


def test_a_marginal_call_the_locator_corroborates_is_kept():
    """Two weak-ish signals that agree are not weak. Nothing is withheld."""
    verdict = assess(_with_lesion(), lesion_probability=0.45, threshold=THRESHOLD)

    assert verdict.withheld is False
    assert verdict.reason is None


# ---------------------------------------------------------------------------
# The four ways it could do harm
# ---------------------------------------------------------------------------
def test_it_cannot_create_a_finding_on_a_film_called_normal():
    """The invariant shared with onnm.ood.should_defer: withdraw only.

    A film below the threshold has no positive finding to withdraw. If this ever
    returned withheld here it would be manufacturing doubt about a normal result,
    which is a different product than the one described to users.
    """
    for probability in (0.0, 0.10, 0.30, THRESHOLD - 1e-9):
        verdict = assess(_quiet(), lesion_probability=probability, threshold=THRESHOLD)
        assert verdict.withheld is False, f"fired at p={probability}"


def test_a_confident_classifier_is_never_overridden_by_a_quiet_map():
    """The ceiling, and why the cost of this gate is one malignant film and not four.

    A spatial decoder can miss disease a global classifier catches -- diffuse
    marrow change, a permeative pattern with no compact margin. Letting a quiet
    map veto a confident call suppresses exactly that. Measured: gating on the
    map alone takes four malignant films instead of one.
    """
    verdict = assess(_quiet(), lesion_probability=0.95, threshold=THRESHOLD)
    assert verdict.withheld is False

    # And the boundary is where the constant says it is, not near it.
    just_under = assess(
        _quiet(), lesion_probability=DEFAULT_CONFIDENCE_CEILING - 1e-6, threshold=THRESHOLD
    )
    just_over = assess(
        _quiet(), lesion_probability=DEFAULT_CONFIDENCE_CEILING, threshold=THRESHOLD
    )
    assert just_under.withheld is True
    assert just_over.withheld is False


def test_the_map_cut_is_a_peak_test_not_an_area_test():
    """One confident cell is corroboration; a whole frame of lukewarm is not.

    A gate reading mean activation would withhold a film whose single true lesion
    is small, which is most of them -- the measured lesion occupies about 2.8% of
    the frame.
    """
    tiny = np.full((64, 64), 0.02)
    tiny[30:32, 30:32] = DEFAULT_MAP_CUT + 0.01
    assert assess(tiny, lesion_probability=0.45, threshold=THRESHOLD).withheld is False

    lukewarm = np.full((64, 64), DEFAULT_MAP_CUT - 0.01)
    assert assess(lukewarm, lesion_probability=0.45, threshold=THRESHOLD).withheld is True


def test_the_calibrated_threshold_is_read_and_never_moved():
    """The gate consumes the threshold; it must not become a second one.

    Whether a film is flagged is decided before this runs, by the calibrated
    threshold fitted on validation. Passing a different threshold must change
    only which films are *eligible*, never the rule applied to them.
    """
    quiet = _quiet()
    # At a high threshold this film is not flagged at all, so nothing is withheld.
    assert assess(quiet, lesion_probability=0.45, threshold=0.90).withheld is False
    # At the real threshold it is flagged, marginal, and unlocalised.
    assert assess(quiet, lesion_probability=0.45, threshold=THRESHOLD).withheld is True


@pytest.mark.parametrize(
    "heat",
    [
        None,
        np.zeros((0, 0)),
        np.full((8, 8), np.nan),
        np.zeros((8, 8)),
        np.ones((8, 8)),
    ],
    ids=["absent", "empty", "all-nan", "all-zero", "all-one"],
)
def test_a_degenerate_map_is_answered_not_raised(heat):
    """This runs on every upload; it must never be the thing that throws.

    `None` in particular is the normal state for a Grad-CAM checkpoint, which
    must keep behaving exactly as it does today. An absent second opinion is not
    a dissenting one.
    """
    verdict = assess(heat, lesion_probability=0.45, threshold=THRESHOLD)
    assert isinstance(verdict.withheld, bool)


def test_an_absent_map_withholds_nothing():
    """Stated separately from the degenerate sweep because it is a contract.

    A checkpoint with no lesion head produces no map. Withholding on that basis
    would make every scan from a Grad-CAM model inconclusive.
    """
    assert assess(None, lesion_probability=0.45, threshold=THRESHOLD).withheld is False


# ---------------------------------------------------------------------------
# Diagnostics that are measured but do not gate
# ---------------------------------------------------------------------------
def test_signals_are_reported_even_when_nothing_is_withheld():
    """The admin console needs to show why a film was NOT affected, too."""
    verdict = assess(_with_lesion(), lesion_probability=0.95, threshold=THRESHOLD)

    assert verdict.withheld is False
    for key in ("map_peak", "map_area", "map_compactness", "lesion_probability"):
        assert key in verdict.signals


def test_compactness_separates_one_blob_from_scattered_speckle():
    """Reported, deliberately not gating yet.

    Compactness is the obvious second gate and it has not been validated on the
    test split, so it accumulates evidence first. A gate nobody has measured is
    worse than a diagnostic.
    """
    one_blob = _with_lesion()
    speckle = np.full((64, 64), 0.02)
    speckle[::8, ::8] = 0.9  # 64 isolated hot pixels, same total area order

    assert assess(one_blob, 0.95, THRESHOLD).signals["map_compactness"] == 1.0
    assert assess(speckle, 0.95, THRESHOLD).signals["map_compactness"] < 0.1


def test_compactness_is_nan_when_there_is_no_evidence_to_concentrate():
    """Not 1.0. An empty map is not perfectly concentrated, it is empty."""
    share = assess(_quiet(), 0.45, THRESHOLD).signals["map_compactness"]
    assert np.isnan(share)


# ---------------------------------------------------------------------------
# The two flags, and the browser bug they exist to prevent
# ---------------------------------------------------------------------------
def test_unsupported_is_invariant_under_the_decision_threshold():
    """The property `web/src/api.js` depends on.

    `withThreshold` recomputes the verdict in the browser when the threshold
    slider moves, so that moving it costs no container wake. It can recompute
    "is this flagged"; it can recompute nothing about the lesion map, which it
    never receives.

    So the server ships `unsupported`, which does not move with the threshold,
    and the browser ANDs it with its own flag test. Shipping `withheld` instead
    would go stale the instant the slider moved and a withheld finding would
    reappear -- silently, and looking exactly like a normal result.
    """
    quiet = _quiet()
    verdicts = [
        assess(quiet, lesion_probability=0.45, threshold=t)
        for t in (0.05, 0.20, THRESHOLD, 0.50, 0.90)
    ]

    assert {v.unsupported for v in verdicts} == {True}, "unsupported moved with the threshold"
    # withheld, by contrast, is allowed to move -- and does.
    assert {v.withheld for v in verdicts} == {True, False}


def test_withheld_is_unsupported_and_flagged_together():
    """The relationship the browser reimplements, pinned on the server side."""
    quiet = _quiet()

    below = assess(quiet, lesion_probability=0.20, threshold=THRESHOLD)
    assert below.unsupported is True and below.withheld is False

    above = assess(quiet, lesion_probability=0.45, threshold=THRESHOLD)
    assert above.unsupported is True and above.withheld is True


def test_a_corroborated_film_is_never_unsupported():
    """Nothing to OR in, at any threshold, once the locator agrees."""
    verdict = assess(_with_lesion(), lesion_probability=0.45, threshold=THRESHOLD)
    assert verdict.unsupported is False
    assert verdict.withheld is False


def test_an_absent_map_is_not_unsupported_either():
    """A Grad-CAM checkpoint must contribute nothing for the browser to OR in.

    Defaulting `unsupported` to True on a missing map would make every scan from
    a headless checkpoint inconclusive at every threshold.
    """
    verdict = assess(None, lesion_probability=0.45, threshold=THRESHOLD)
    assert verdict.unsupported is False
    assert verdict.to_dict()["unsupported"] is False


def test_the_gate_reports_but_does_not_decide():
    """GATE_DECIDES is False, and that is a deliberate serving decision.

    `assess` still computes `withheld`, because the signals are the only record
    of how often the two heads disagree and that evidence is what any future
    decision to enable this would rest on. What must not happen is that a
    verdict changes.

    The reason is measured, not cautious: the softmax uncertainty gate already
    withholds every film in this gate window, because lesion_probability =
    1 - P(normal) caps the maximum softmax probability below the 0.65 confidence
    floor across roughly p in (0.35, 0.65). On the held-out test split the number
    of films this could act on in production is zero.

    Flipping this to True is a real option -- it belongs with a decision to
    LOOSEN the uncertainty gate rather than add to it -- but it changes what
    visitors are told about medical images, so it should fail a test rather than
    happen quietly.
    """
    from onnm.plausibility import GATE_DECIDES

    assert GATE_DECIDES is False, (
        "Enabling the localisation gate changes served verdicts. That is a "
        "decision to take deliberately, with the owner, and to record -- not a "
        "constant to flip."
    )


def test_the_switch_travels_to_the_browser():
    """`web/src/api.js` reads this rather than keeping its own copy.

    Two hand-maintained copies of a safety switch eventually has one stale copy,
    and the stale one would be the browser, which is where the threshold slider
    recomputes verdicts.
    """
    payload = assess(_quiet(), lesion_probability=0.45, threshold=THRESHOLD).to_dict()

    assert payload["decides"] is False
    # The measurement still travels, so the admin console and any later analysis
    # can see what the gate would have done.
    assert payload["withheld"] is True
    assert payload["unsupported"] is True
