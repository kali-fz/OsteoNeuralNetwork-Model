"""The control ingester's anatomy vocabulary.

External normal radiographs are the only route to the project's false-positive
target, because BTXRD's anatomy label is confounded with its class and contains
no normal film labelled with a named joint. The whole value of importing them is
being able to ask afterwards "did ankle false positives fall" -- so the anatomy a
row declares has to survive ingestion.

Until 2026-09-05 it did not. `ankle`, `foot` and `tibia` were absent from
`ANATOMIES`, and their absence failed quietly in the worst direction: an ankle
film was not rejected, it was accepted and filed as `other`. That is the same
unanswerable state BTXRD is already in, reached by a different route, and it
would only have been noticed after a training run that could not explain itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fetch_controls import ANATOMIES, _normalise_anatomy  # noqa: E402


@pytest.mark.parametrize(
    "anatomy",
    ["ankle", "foot", "tibia", "knee", "hip", "femur", "pelvis"],
    ids=lambda a: a,
)
def test_the_failing_lower_limb_anatomies_are_accepted(anatomy):
    """LERA covers foot, ankle, knee and hip, and the reported failure is an ankle.

    An anatomy this project cannot name is an anatomy it cannot later report on.
    """
    assert _normalise_anatomy(anatomy) == anatomy
    assert anatomy in ANATOMIES


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("Ankle", "ankle"),
        ("ankles", "ankle"),
        ("feet", "foot"),
        ("lower leg", "tibia"),
        ("tibia-fibula", "tibia"),
        ("shin", "tibia"),
        ("Knees", "knee"),
        ("pelvic", "pelvis"),
    ],
)
def test_the_spellings_a_person_actually_types_are_normalised(written, expected):
    """Case, plurals, spaces and hyphens all resolve to one canonical value.

    A manifest is written by hand or by a per-dataset script, so `Ankle`,
    `ankles` and `ankle` will all appear. Three spellings of one anatomy would
    split its rows across three buckets and make the per-anatomy report read as
    three sparse groups instead of one usable one.
    """
    assert _normalise_anatomy(written) == expected


def test_an_unknown_anatomy_is_refused_rather_than_bucketed():
    """The failure mode this file exists for, in the opposite direction.

    Silently mapping an unrecognised value to `other` is what made the missing
    ankle invisible. Raising means a new anatomy is a decision someone makes
    deliberately, by adding it here, rather than a fact that quietly disappears.
    """
    with pytest.raises(ValueError, match="anatomy must be one of"):
        _normalise_anatomy("skull")


def test_other_stays_available_for_genuinely_mixed_sources():
    """Refusing the unknown must not mean there is nowhere to put the unclear.

    A dataset that does not record anatomy per image is a real thing; `other` is
    the honest label for it, and is different from an anatomy that was known and
    then lost.
    """
    assert _normalise_anatomy("other") == "other"
