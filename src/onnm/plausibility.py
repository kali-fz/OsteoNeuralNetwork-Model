"""Withhold a lesion call when the classifier and the locator do not agree.

Why this module exists
----------------------
The network produces two independent statements about every film. The classifier
pools a global embedding and says how likely a lesion is; the decoder trained on
BTXRD's lesion polygons says *where* one is. Only the first has ever decided the
verdict, and the second has been shown to the visitor as a picture.

The idea was that requiring both to agree would remove false positives on
healthy films. **It does not, and the reason is worth reading before enabling
it** -- see GATE_DECIDES below. In short: the measurement that motivated this
omitted the softmax uncertainty gate the site already applies, and once that is
included the served false-positive rate is 3.0% rather than 16.4%, with no film
left inside this gate's window. It is computed and reported; it does not decide.

**This is not a threshold move, and the distinction is the whole justification.**
Sliding the decision threshold buys specificity by giving up sensitivity
one-for-one along a fixed ROC curve, which is a trade this project has explicitly
refused. This uses a second, independent view of the image, so it can remove
false alarms that a threshold move would not.

What it may and may not do
--------------------------
It may only ever *withdraw* a positive finding. It cannot create one, it cannot
turn a negative into a positive, and it never touches the calibrated threshold --
the same invariant :func:`onnm.ood.should_defer` holds, and for the same reason.
A withheld film reads "Non-Diagnostic / Inconclusive": a healthy person is not
told they have a lesion, and a person who does have one is not told they are
fine.

Both conditions must hold, and requiring both is what keeps the cost low:

1. the classifier is only *marginally* over its threshold
   (``lesion_probability < DEFAULT_CONFIDENCE_CEILING``), and
2. the lesion map never reaches ``DEFAULT_MAP_CUT`` anywhere on the film.

A confident classifier is never overridden. It sees things a spatial decoder can
miss -- diffuse marrow change, a permeative pattern with no compact margin -- so
letting a quiet map veto a confident call would suppress real disease. Dropping
the ceiling and gating on the map alone was measured: it takes the false-claim
rate slightly lower, and costs four malignant films instead of one.

Chosen on validation, reported on test
--------------------------------------
The constants were selected on the **validation** split and applied unchanged to
test, because choosing them on test and reporting the same numbers is the
standard way an honest-looking pipeline produces an inflated result --
``onnm.metrics.threshold_for_sensitivity`` carries the same warning.

Those figures (val 19.8% -> 8.6%, test 16.4% -> 9.7%) are **against a baseline
that omits the uncertainty gate**, and so describe a decision the site does not
make. Kept only because they are what the constants were tuned against; they are
not a claim about serving.

Deliberately torch-free, like :mod:`onnm.ood`, so it unit-tests without the GPU
stack. It takes a numpy array and returns a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: A film is only a candidate for withholding while the classifier is this
#: unsure. Above it the classifier is trusted outright and the locator is not
#: allowed to veto -- see the module docstring for what that protects.
DEFAULT_CONFIDENCE_CEILING = 0.60

#: The lesion map must fail to reach this anywhere on the film. Read against the
#: measured distribution rather than picked round: a lesion film peaks at 0.830
#: on average, while the median healthy film peaks at 0.136.
DEFAULT_MAP_CUT = 0.50

#: Whether this gate is allowed to change a verdict. **False, deliberately.**
#:
#: The gate was built to cut false positives on healthy films, and the
#: measurement that justified it was wrong: it computed its baseline as
#: "classifier probability over threshold" and omitted the softmax uncertainty
#: gate that onnm.inference.predict has applied on every scan for far longer.
#:
#: With that gate included the picture inverts. The served false-positive rate
#: is 3.0% (8 of 269 normal test films), not the 16.4% every report in this
#: repository quotes, so there is almost nothing left to cut. And the window
#: this gate occupies is already covered: lesion_probability = 1 - P(normal), so
#: a film at p = 0.45 has a maximum softmax probability of 0.55, below the 0.65
#: confidence floor, and is already withheld. That holds across roughly
#: p in (0.35, 0.65). Measured on the held-out test split, the number of films
#: this gate can act on in production is **zero**.
#:
#: So it reports and does not decide. Leaving it enabled-but-inert would be a
#: behaviour change waiting to happen on the first checkpoint whose
#: probabilities fall differently, and the owner chose explicitly to leave
#: serving behaviour alone.
#:
#: Enabling it is a real option, not a dead end, but it belongs with a decision
#: to LOOSEN the uncertainty gate rather than to add to it -- that gate buys its
#: 3% by withholding 13 of 49 malignant films. Substituting this one for it
#: scores 9.7% false positives with 45 of 49 malignant films shown, which is a
#: trade worth taking deliberately and not by default.
GATE_DECIDES = False

#: Machine-readable reason, so the browser and the admin console can branch on
#: something stable while the wording changes freely.
REASON_CODE = "weak_localisation"

#: Shown to the visitor. Says what happened and what it means, without implying
#: either a finding or a clean result.
REASON_MESSAGE = (
    "The scan was flagged only weakly, and the model could not locate a definite "
    "lesion to support it. The result is being withheld rather than shown as a "
    "finding. This is not a normal result -- have the image reviewed."
)


@dataclass
class LocalisationVerdict:
    """Whether a lesion call is corroborated by the locator.

    TWO FLAGS, AND THE DIFFERENCE MATTERS TO THE BROWSER
    ----------------------------------------------------
    ``unsupported`` is the part of the rule that does not depend on the decision
    threshold: the classifier is only marginally confident AND the map found
    nothing. ``withheld`` adds the part that does -- whether the film was flagged
    at all.

    They are separated because ``web/src/api.js`` recomputes the verdict in the
    browser when the threshold slider moves, so that moving it costs no container
    wake. It can recompute "is this flagged"; it cannot recompute anything about
    the lesion map, which it never receives. Shipping only ``withheld`` would
    therefore go stale the moment the slider moved, and a finding the server had
    withheld would reappear. Shipping ``unsupported`` -- which is invariant under
    the slider -- lets the browser AND it with its own threshold test and stay
    exactly right at every position.

    ``signals`` carries the measurements even when nothing is withheld, so the
    admin console can show why a film was or was not affected, and so the
    compactness and area diagnostics accumulate evidence for a possible second
    gate without yet being allowed to act.
    """

    withheld: bool = False
    unsupported: bool = False
    reason: str | None = None
    message: str | None = None
    signals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            # Whether this gate is allowed to change a verdict at all. Shipped so
            # the browser does not need its own copy of the flag: `web/src/api.js`
            # already takes `confidence_floor` from the server for the same
            # reason, and two hand-maintained copies of a safety switch is one
            # too many.
            "decides": GATE_DECIDES,
            "withheld": self.withheld,
            "unsupported": self.unsupported,
            "reason": self.reason,
            "message": self.message,
            "signals": dict(self.signals),
        }


def _largest_component_share(mask: np.ndarray) -> float:
    """Share of above-cut pixels sitting in the single biggest blob.

    Compactness, as a diagnostic only. A real lesion is one region; a texture
    response on trabecular bone is scattered speckle. Implemented as a small
    iterative flood fill rather than via scipy.ndimage, to keep this module's
    dependency surface the same as :mod:`onnm.ood` -- numpy and nothing else.

    Returns NaN for an empty mask: "how concentrated is the evidence" has no
    answer when there is none, and 1.0 would read as perfectly concentrated.
    """
    total = int(mask.sum())
    if total == 0:
        return float("nan")

    seen = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    best = 0
    for y0 in range(height):
        for x0 in range(width):
            if not mask[y0, x0] or seen[y0, x0]:
                continue
            size = 0
            stack = [(y0, x0)]
            seen[y0, x0] = True
            while stack:
                y, x = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    inside = 0 <= ny < height and 0 <= nx < width
                    if inside and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            best = max(best, size)
    return best / total


def assess(
    lesion_map: np.ndarray | None,
    lesion_probability: float,
    threshold: float,
    *,
    map_cut: float = DEFAULT_MAP_CUT,
    confidence_ceiling: float = DEFAULT_CONFIDENCE_CEILING,
) -> LocalisationVerdict:
    """Decide whether a lesion call is corroborated by the lesion map.

    ``lesion_map`` is the head's sigmoid output, **not** rescaled -- absolute
    probabilities per pixel are what make a cut meaningful, and a min-max
    normalised map would put some pixel at 1.0 on every film ever scanned,
    including a clean one, so nothing would ever be withheld.

    ``None`` means the checkpoint has no lesion head, or the map was not
    requested. Nothing is withheld in that case: an absent second opinion is not
    a dissenting one, and a Grad-CAM checkpoint must keep behaving exactly as it
    does today.
    """
    verdict = LocalisationVerdict()

    if lesion_map is None:
        return verdict

    heat = np.asarray(lesion_map, dtype=np.float64)
    if heat.size == 0 or not np.isfinite(heat).any():
        # Runs on every upload, so it must never be the thing that throws. A map
        # that cannot be read is not evidence against a finding.
        return verdict

    peak = float(np.nanmax(heat))
    above = heat >= map_cut
    verdict.signals = {
        "map_peak": peak,
        "map_area": float(above.mean()),
        "map_compactness": _largest_component_share(above),
        "lesion_probability": float(lesion_probability),
        "map_cut": float(map_cut),
        "confidence_ceiling": float(confidence_ceiling),
    }

    # Expressed as one conjunction rather than as early returns, so the rule can
    # be read in one line and cannot acquire a branch that fires on a film the
    # classifier never flagged.
    flagged = lesion_probability >= threshold
    marginal = lesion_probability < confidence_ceiling
    unlocalised = peak < map_cut

    verdict.unsupported = bool(marginal and unlocalised)
    if flagged and verdict.unsupported:
        verdict.withheld = True
        verdict.reason = REASON_CODE
        verdict.message = REASON_MESSAGE
    return verdict


__all__ = [
    "DEFAULT_CONFIDENCE_CEILING",
    "GATE_DECIDES",
    "DEFAULT_MAP_CUT",
    "REASON_CODE",
    "REASON_MESSAGE",
    "LocalisationVerdict",
    "assess",
]
