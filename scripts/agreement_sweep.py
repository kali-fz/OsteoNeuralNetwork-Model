"""Does requiring the classifier and the locator to AGREE remove false positives?

    .venv\\Scripts\\python.exe scripts\\agreement_sweep.py
    .venv\\Scripts\\python.exe scripts\\agreement_sweep.py --checkpoint reports/<run>/best.pt

WHY THIS EXISTS
---------------
Two independent signals are computed on every scan and only one decides the
verdict. On the held-out test split the classifier calls 16.4% of the 269 normal
films a lesion; the lesion map exceeds 0.5 somewhere on 19.7% of them. Those come
from different parts of the network -- a pooled global embedding, and a spatial
decoder trained on lesion polygons -- so a healthy film that fools one need not
fool the other.

If the overlap is poor, requiring both to agree removes false positives using
information the classifier does not have. That is an ensemble of two views, NOT a
re-tuned operating point, and the distinction is the whole point: sliding the
decision threshold buys specificity by giving up sensitivity one-for-one along a
fixed ROC curve, which the owner has explicitly ruled out. This need not.

Whether the overlap is actually favourable is unknown, which is why this script
measures it before anything is built. It changes no serving code and promotes
nothing.

THE TWO ACTIONS, AND WHY BOTH ARE REPORTED
------------------------------------------
A flagged film whose map is quiet can be treated two ways, and they differ in
kind rather than in degree:

  withhold   -- it becomes "Non-Diagnostic / Inconclusive". This preserves the
                standing invariant (onnm.ood, overview.md invariant 10) that a
                gate may only ever WITHDRAW a positive finding, never create one.
                It stops the false cancer claim, which is the complaint that
                started this work. It does NOT improve specificity, because
                inconclusive is not normal.

  downgrade  -- it becomes "Normal". This does improve specificity, and it is the
                dangerous direction: the same rule that clears a healthy joint
                can clear a real lesion, and a missed cancer is the error this
                project exists to prevent.

Reporting only one would be choosing for the reader. Both curves are printed so
the trade is visible, and the decision stays a human one.

WHAT IS DELIBERATELY NOT VARIED
-------------------------------
The calibrated lesion threshold. It is read from the checkpoint's own
calibration.json and held fixed at every row, so every number here is attributable
to the agreement rule alone. A row that moved both would be uninterpretable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401  -- puts src/ on sys.path
from onnm.calibrate import Calibration  # noqa: E402
from onnm.config import Config, load_config  # noqa: E402
from onnm.dataset import build_records, build_transforms  # noqa: E402
from onnm.explainability import compute_lesion_map, has_lesion_head  # noqa: E402
from onnm.model import build_model_for_checkpoint  # noqa: E402
from onnm.utils import get_device, get_logger  # noqa: E402

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Map cuts to try. Spans the useful range: below 0.10 essentially every film has
#: some pixel above the cut and the rule never fires, above 0.90 almost none do
#: and it fires on everything the classifier flags.
CUTS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)

#: Where the area and compactness diagnostics are measured. Fixed, and separate
#: from CUTS, because they describe the shape of the map rather than the rule
#: being scored -- 0.5 is the same cut evaluate_normal_activation reports at, so
#: the two reports describe the same object.
REFERENCE_CUT = 0.5

NORMAL_INDEX = 0
MALIGNANT_INDEX = 2


def _largest_component_share(mask: np.ndarray) -> float:
    """Share of the above-cut pixels that sit in the single biggest blob.

    Compactness, cheaply. A genuine lesion is one region; a texture response on
    trabecular bone is scattered speckle. Computed with a small flood fill rather
    than scipy.ndimage, because adding a dependency for one diagnostic that may
    not survive the measurement is not worth it.

    Returns 1.0 for an empty mask -- vacuously compact, and never used, since the
    caller only reads this when something is above the cut.
    """
    total = int(mask.sum())
    if total == 0:
        return 1.0

    seen = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    best = 0
    for start_y in range(height):
        for start_x in range(width):
            if not mask[start_y, start_x] or seen[start_y, start_x]:
                continue
            size = 0
            stack = [(start_y, start_x)]
            seen[start_y, start_x] = True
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


def collect(checkpoint: Path, split: str, max_samples: int | None = None) -> dict:
    """Per-film classifier score and lesion-map statistics, on one split."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    embedded = state.get("config") or {}
    size = int((embedded.get("data") or {}).get("image_size", 256))

    cfg = load_config(
        str(REPO_ROOT / "configs" / "base.yaml"),
        overrides=[str(REPO_ROOT / "configs" / "densenet121_3class.yaml")],
    )
    data = cfg.to_dict()
    # The checkpoint's own input size, not the YAML's. A 384px model scored
    # through 256px transforms is measuring a different model than the one that
    # will serve.
    data["data"]["image_size"] = size
    data["data"]["crop_foreground"] = False
    cfg = Config(data)

    device = get_device()
    model = build_model_for_checkpoint(state, cfg).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    if not has_lesion_head(model):
        raise SystemExit(
            f"{checkpoint} carries no lesion head, so there is no locator to agree "
            "with. This measurement only means anything for a lesion-head model."
        )

    calibration = Calibration.for_checkpoint(checkpoint)
    if calibration is None:
        raise SystemExit(
            f"no calibration.json beside {checkpoint}. The classifier's decision "
            "would fall back to a naive 0.50 cut, which is not what the site does.\n"
            f"  python scripts/calibrate.py --checkpoint {checkpoint}"
        )

    records = build_records(cfg, split=split)
    if max_samples:
        records = records[:max_samples]
    transform = build_transforms(cfg, "test", keep_meta=True)

    rows: list[dict] = []
    with torch.no_grad():
        for record in records:
            image = transform(record)["image"].unsqueeze(0).to(device)
            logits = model(image)
            if isinstance(logits, tuple):  # return_mask left set by something else
                logits = logits[0]
            probabilities = torch.softmax(
                logits.float() / calibration.temperature, dim=1
            )[0].cpu().numpy()

            heatmap = compute_lesion_map(model, image, size=size)
            # Compactness is measured at a single reference cut rather than at
            # every cut in CUTS: it is a diagnostic for a possible SECOND gate,
            # not part of the rule being scored here, and computing it nine times
            # per film would dominate the runtime for a number nothing reads yet.
            above = heatmap >= REFERENCE_CUT
            rows.append(
                {
                    "image_id": record.get("image_id"),
                    "label": int(record["label"]),
                    # The full softmax, not just P(lesion). The uncertainty gate
                    # reads max(P) and the entropy, and a baseline that omits it
                    # is not the baseline the site serves.
                    "class_probabilities": [float(v) for v in probabilities],
                    "lesion_probability": float(1.0 - probabilities[NORMAL_INDEX]),
                    "map_max": float(heatmap.max()),
                    "map_mean": float(heatmap.mean()),
                    "map_area": float(above.mean()),
                    "map_compactness": _largest_component_share(above),
                }
            )

    return {
        "rows": rows,
        "threshold": float(calibration.lesion_threshold),
        "temperature": float(calibration.temperature),
        "image_size": size,
    }


def _rate(mask: np.ndarray, among: np.ndarray) -> float:
    """Share of ``among`` that is True in ``mask``, or NaN when nothing qualifies.

    numpy returns NaN with a RuntimeWarning for an empty mean, which is the right
    value and the wrong amount of noise. More to the point, --max-samples takes
    the first N records and the test split is not shuffled, so a small sample can
    legitimately contain no normal films at all -- and a crash there would be a
    defect in a flag that exists for quick checks.
    """
    return float(mask[among].mean()) if among.any() else float("nan")


def evaluate_rule(rows: list[dict], threshold: float, cut: float) -> dict:
    """Score both actions at one map cut. The classifier threshold never moves."""
    labels = np.array([r["label"] for r in rows])
    flagged = np.array([r["lesion_probability"] >= threshold for r in rows])
    quiet = np.array([r["map_max"] < cut for r in rows])

    # The rule fires only where the classifier already said lesion. It can never
    # turn a negative into a positive -- that invariant is the reason this is
    # safe to consider at all, so it is expressed structurally rather than
    # checked afterwards.
    caught = flagged & quiet

    normals = labels == NORMAL_INDEX
    lesions = labels != NORMAL_INDEX
    malignant = labels == MALIGNANT_INDEX

    baseline_fp = int((flagged & normals).sum())
    baseline_sens = _rate(flagged, lesions)
    baseline_msens = _rate(flagged, malignant)

    # withhold: the film stops claiming a lesion but is not called normal, so the
    # false positive is neutralised for the reader without becoming a true
    # negative. downgrade: it is called normal, and specificity moves.
    survives = flagged & ~caught
    return {
        "cut": cut,
        "fp_before": baseline_fp,
        "n_normal": int(normals.sum()),
        "fp_after": int(survives[normals].sum()),
        "fp_rate_after": _rate(survives, normals),
        "normals_caught": int(caught[normals].sum()),
        "lesions_caught": int(caught[lesions].sum()),
        "malignant_caught": int(caught[malignant].sum()),
        "sensitivity_before": baseline_sens,
        "sensitivity_after": _rate(survives, lesions),
        "malignant_sensitivity_before": baseline_msens,
        "malignant_sensitivity_after": _rate(survives, malignant),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Defaults to the checkpoint reports/PRODUCTION pins, i.e. what the site serves.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out", default=None, help="JSON path; defaults beside the checkpoint")
    args = parser.parse_args()

    from onnm.inference import default_checkpoint, production_checkpoint

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
    else:
        try:
            checkpoint = Path(production_checkpoint())
        except Exception:  # noqa: BLE001 - a stale pin is not worth a traceback
            checkpoint = Path(default_checkpoint())

    logger.info("checkpoint: %s", checkpoint)
    collected = collect(checkpoint, args.split, args.max_samples)
    rows, threshold = collected["rows"], collected["threshold"]
    logger.info(
        "%d films, classifier threshold %.4f held fixed at every row",
        len(rows), threshold,
    )

    results = [evaluate_rule(rows, threshold, cut) for cut in CUTS]

    print()
    print(f"Agreement rule on the {args.split} split, {len(rows)} films.")
    print(f"Classifier threshold {threshold:.4f}, NEVER varied. Only the map cut moves.")
    print()
    print("A film the classifier flags whose lesion map never reaches the cut is")
    print("'caught' by the rule. Withhold makes it Inconclusive; downgrade makes it Normal.")
    print()
    header = (
        f"{'cut':>5}{'FP':>6}{'FP%':>8}{'norm':>7}{'les':>6}{'mal':>5}"
        f"{'sens':>9}{'mal-sens':>10}"
    )
    print(header)
    print("-" * len(header))
    base = results[0]
    base_rate = (
        100 * base["fp_before"] / base["n_normal"] if base["n_normal"] else float("nan")
    )
    print(
        f"{'none':>5}{base['fp_before']:>6}{base_rate:>7.1f}%"
        f"{'-':>7}{'-':>6}{'-':>5}"
        f"{base['sensitivity_before']:>9.4f}{base['malignant_sensitivity_before']:>10.4f}"
    )
    for row in results:
        print(
            f"{row['cut']:>5.2f}{row['fp_after']:>6}{100 * row['fp_rate_after']:>7.1f}%"
            f"{row['normals_caught']:>7}{row['lesions_caught']:>6}{row['malignant_caught']:>5}"
            f"{row['sensitivity_after']:>9.4f}{row['malignant_sensitivity_after']:>10.4f}"
        )

    print()
    print("  norm/les/mal = how many normal / lesion / malignant films the rule caught.")
    print("  A rule that catches normals and no malignants is free specificity.")
    print("  One that catches malignants is buying it with missed cancers, which is")
    print("  the trade this project has already refused once.")
    print()
    print("  FP and FP% apply to BOTH actions: a caught healthy film stops being")
    print("  called a lesion either way, so the rate of false LESION CLAIMS is the")
    print("  same number under withhold and downgrade. What differs is what the")
    print("  caught films are called, and it differs where it matters:")
    print()
    print("    withhold   a caught film reads Inconclusive. A healthy person is not")
    print("               told they have a lesion; a person who does have one is not")
    print("               told they are fine. Films correctly called Normal are")
    print("               untouched, so strict specificity does NOT rise -- the")
    print("               caught films left the positive class without joining the")
    print("               negative one.")
    print("    downgrade  a caught film reads Normal. Strict specificity rises,")
    print("               and every film in the 'mal' column above is a person with")
    print("               cancer being given a clean result.")
    print()
    print("  Those are different claims and only one of them is 'specificity improved'.")
    print("  Quote the right one; three neighbouring numbers in this repository have")
    print("  already been confused for each other once.")

    out = Path(args.out) if args.out else checkpoint.parent / f"agreement_{args.split}.json"
    payload = {
        "split": args.split,
        "checkpoint": str(checkpoint),
        "classifier_threshold": threshold,
        "temperature": collected["temperature"],
        "image_size": collected["image_size"],
        "n_films": len(rows),
        "cuts": results,
        "per_film": [{k: v for k, v in r.items() if k != "_map"} for r in rows],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
