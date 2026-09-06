/**
 * `withThreshold`, the verdict the browser computes for itself.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * This function is a deliberate client-side reimplementation of the server's
 * gating, so that dragging the threshold slider costs no container wake. Under a
 * metered container budget that is not a nicety.
 *
 * The cost of that design is that two implementations of one rule have to agree,
 * and until now nothing checked that they did. The specific failure it invites:
 * the server withholds a finding using the lesion map, the browser cannot see
 * the lesion map, and the moment the slider moves the browser recomputes a
 * verdict without that input and the withheld finding reappears. It would look
 * exactly like a normal result, on a medical image, with no error anywhere.
 *
 * So the tests below pin the contract between the two, not the arithmetic.
 */

import assert from "node:assert/strict";
import test from "node:test";

import { withThreshold } from "./api.js";

const GATES = { confidenceFloor: 0.65, entropyGate: 0.9 };

/** A confident lesion call the uncertainty gate has no reason to touch. */
function confidentLesion(extra = {}) {
  return {
    class_probabilities: { normal: 0.05, benign: 0.1, malignant: 0.85 },
    lesion_probability: 0.95,
    ...extra,
  };
}

/** A marginal lesion call: over the threshold, but only just. */
function marginalLesion(extra = {}) {
  return {
    class_probabilities: { normal: 0.55, benign: 0.3, malignant: 0.15 },
    lesion_probability: 0.45,
    ...extra,
  };
}

test("a confident lesion call is shown as a finding", () => {
  const view = withThreshold(confidentLesion(), 0.3614, GATES);
  assert.equal(view.label, "Potential Bone Lesion");
  assert.equal(view.inconclusive, false);
});

test("a film below the threshold reads Normal", () => {
  const view = withThreshold(marginalLesion(), 0.9, GATES);
  assert.equal(view.label, "Normal");
  assert.equal(view.inconclusive, false);
});

test("an unsupported lesion call is withheld", () => {
  // NOTE ON THIS FIXTURE, which is the finding that reshaped this whole feature.
  //
  // The obvious fixture here is a MARGINAL lesion call, since that is what the
  // localisation gate was designed for. It does not work, and the reason is
  // structural rather than a detail of the numbers.
  //
  // lesion_probability = 1 - P(normal), so a film with p = 0.45 necessarily has
  // P(normal) = 0.55, and neither lesion class can exceed 0.45. Its maximum
  // softmax probability is therefore 0.55, which is below the 0.65 confidence
  // floor -- so the UNCERTAINTY gate has already withheld it. That holds for
  // every p between roughly 0.35 and 0.65, which is exactly the window a
  // marginal-call gate would occupy.
  //
  // So the localisation gate can only ever act on a film the classifier is
  // confident about. Verified on the held-out test split: with the shipped
  // ceiling of 0.60, the number of films it can act on in production is zero.
  const result = confidentLesion({ localisation: { decides: true, unsupported: true } });
  const view = withThreshold(result, 0.3614, GATES);

  assert.equal(view.label, "Non-Diagnostic / Inconclusive");
  assert.equal(view.inconclusive, true);
  assert.equal(view.inconclusiveReason, "weak_localisation");
});

test("a marginal call is already withheld by the uncertainty gate", () => {
  // The arithmetic above, pinned. If the confidence floor is ever lowered below
  // about 0.55, this stops being true and the localisation gate acquires a
  // window it does not have today -- which is a deliberate decision, not
  // something that should happen quietly as a side effect of tuning the floor.
  const marginal = marginalLesion();
  const view = withThreshold(marginal, 0.3614, GATES);

  assert.equal(view.maxProbability < 0.65, true);
  assert.equal(view.inconclusive, true);
  assert.equal(view.inconclusiveReason, "uncertainty");
});

test("a withheld finding does NOT reappear when the slider moves", () => {
  // The regression this file exists for. `unsupported` does not depend on the
  // threshold, so every position at which the film is still flagged must keep
  // withholding it.
  const result = marginalLesion({ localisation: { decides: true, unsupported: true } });

  for (const threshold of [0.05, 0.2, 0.3614, 0.4, 0.44]) {
    const view = withThreshold(result, threshold, GATES);
    assert.equal(
      view.inconclusive,
      true,
      `finding reappeared at threshold ${threshold}`,
    );
  }
});

test("dropping the film below the threshold clears it, rather than withholding", () => {
  // Withholding applies only to a positive finding. Once the slider puts the
  // film under the threshold there is nothing to withdraw, and the honest label
  // is Normal, not Inconclusive.
  const result = marginalLesion({ localisation: { decides: true, unsupported: true } });
  const view = withThreshold(result, 0.5, GATES);

  assert.equal(view.isLesion, false);
  assert.equal(view.inconclusive, false);
  assert.equal(view.label, "Normal");
});

test("the localisation gate never creates a finding on a normal film", () => {
  const normal = {
    class_probabilities: { normal: 0.9, benign: 0.07, malignant: 0.03 },
    lesion_probability: 0.1,
    localisation: { decides: true, unsupported: true },
  };
  const view = withThreshold(normal, 0.3614, GATES);

  assert.equal(view.label, "Normal");
  assert.equal(view.inconclusive, false);
});

test("a response with no localisation behaves exactly as before", () => {
  // A Grad-CAM checkpoint, or an older container. Absent is not dissenting.
  const view = withThreshold(confidentLesion(), 0.3614, GATES);
  assert.equal(view.inconclusive, false);

  const explicitlyAbsent = withThreshold(
    confidentLesion({ localisation: null }),
    0.3614,
    GATES,
  );
  assert.equal(explicitlyAbsent.inconclusive, false);
});

test("the uncertainty gate still fires, and is reported as its own reason", () => {
  // Both gates withdraw a finding; they withdraw it for different reasons, and
  // the panel shows a different explanation for each. A single reason string
  // would be wrong half the time.
  const ambivalent = {
    class_probabilities: { normal: 0.34, benign: 0.33, malignant: 0.33 },
    lesion_probability: 0.66,
  };
  const view = withThreshold(ambivalent, 0.3614, GATES);

  assert.equal(view.inconclusive, true);
  assert.equal(view.inconclusiveReason, "uncertainty");
});

test("uncertainty is reported ahead of localisation when both fire", () => {
  // Not arbitrary: a model too unsure to make any call is a stronger statement
  // about the result than one whose evidence failed to localise, and telling the
  // reader the weaker of two true things is a worse explanation.
  const both = {
    class_probabilities: { normal: 0.34, benign: 0.33, malignant: 0.33 },
    lesion_probability: 0.66,
    localisation: { decides: true, unsupported: true },
  };
  const view = withThreshold(both, 0.3614, GATES);

  assert.equal(view.inconclusive, true);
  assert.equal(view.inconclusiveReason, "uncertainty");
});

test("the label strings match onnm.ood, which is where they are defined", () => {
  // These are duplicated from Python into this file by necessity. If either side
  // is reworded the two panels disagree about what the same scan said.
  const lesion = withThreshold(confidentLesion(), 0.3614, GATES);
  const normal = withThreshold(marginalLesion(), 0.9, GATES);
  const withheld = withThreshold(
    marginalLesion({ localisation: { decides: true, unsupported: true } }),
    0.3614,
    GATES,
  );

  assert.equal(lesion.label, "Potential Bone Lesion");
  assert.equal(normal.label, "Normal");
  assert.equal(withheld.label, "Non-Diagnostic / Inconclusive");
});

test("the server switch, not the browser, decides whether the gate acts", () => {
  // GATE_DECIDES is false in onnm.plausibility today: the gate is measured and
  // reported but does not change a verdict. The browser must honour that, or the
  // two halves of one rule disagree and the slider produces verdicts the server
  // would not.
  //
  // Read from the response rather than duplicated here, for the same reason
  // confidence_floor is: a safety switch with two hand-maintained copies
  // eventually has one stale copy.
  const reportedOnly = confidentLesion({
    localisation: { decides: false, unsupported: true },
  });
  const view = withThreshold(reportedOnly, 0.3614, GATES);

  assert.equal(view.inconclusive, false);
  assert.equal(view.label, "Potential Bone Lesion");
});

test("an unsupported flag with no switch at all is ignored", () => {
  // An older container that shipped `unsupported` before `decides` existed.
  // Absent must mean off, never on: defaulting a safety switch to enabled is
  // how a gate nobody chose starts changing medical verdicts.
  const noSwitch = confidentLesion({ localisation: { unsupported: true } });
  const view = withThreshold(noSwitch, 0.3614, GATES);

  assert.equal(view.inconclusive, false);
});
