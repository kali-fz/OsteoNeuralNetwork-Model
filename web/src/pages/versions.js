/**
 * Model versions: the public face of `model_versions.json`.
 *
 * WHY THIS PAGE EXISTS
 * --------------------
 * The community loop promises contributors that an approved scan reaches a new
 * model. Until now the only record of that was a JSON ledger in the repository,
 * which no contributor reads. This page is that ledger, rendered: every version,
 * what it was trained on, how it scored against its parent, and -- for a version
 * the guard refused to promote -- why it was held.
 *
 * WHY THE LEDGER IS IMPORTED RATHER THAN FETCHED
 * ----------------------------------------------
 * `model_versions.json` only changes when a version is registered, and a version
 * only reaches the site through `npm run deploy`, which rebuilds this bundle. So
 * importing it at build time can never show a version the site is not running,
 * and it costs no API call, no D1 query and no failure mode.
 */

import ledger from "../../../model_versions.json";

/**
 * The metrics shown, in order. Each entry is `[key, label, kind]`; `kind` says
 * how to print the number. Only metrics that move with a retrain are here: a
 * table of twelve numbers hides the three that matter.
 */
const METRICS = [
  ["macro_roc_auc", "Macro ROC-AUC", "ratio"],
  ["malignant_recall", "Malignant recall", "percent"],
  ["malignant_ppv", "Malignant precision", "percent"],
  ["balanced_accuracy", "Balanced accuracy", "percent"],
  ["normal_specificity_at_threshold", "Normal specificity", "percent"],
  ["lesion_pointing_game", "Lesion map pointing game", "percent"],
];

const STATUS_TEXT = {
  serving: "Serving",
  superseded: "Superseded",
  held: "Held",
  candidate: "Candidate",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatValue(value, kind) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return kind === "percent" ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
}

function formatDelta(value, parentValue, kind) {
  if (typeof value !== "number" || typeof parentValue !== "number") return "";
  const delta = value - parentValue;
  const scaled = kind === "percent" ? delta * 100 : delta;
  const digits = kind === "percent" ? 1 : 3;
  if (Math.abs(scaled) < 0.5 * 10 ** -digits) return `<span class="onnm-muted">no change</span>`;
  const sign = scaled > 0 ? "+" : "−";
  const unit = kind === "percent" ? " pts" : "";
  return `<span class="onnm-version-delta ${scaled > 0 ? "is-up" : "is-down"}">${sign}${Math.abs(scaled).toFixed(digits)}${unit}</span>`;
}

function metricRows(version, parent) {
  const metrics = version.metrics || {};
  const parentMetrics = parent?.metrics || {};
  return METRICS.filter(([key]) => typeof metrics[key] === "number")
    .map(([key, label, kind]) => {
      let shown = formatValue(metrics[key], kind);
      if (key === "malignant_recall"
          && typeof metrics.malignant_recall_lo === "number"
          && typeof metrics.malignant_recall_hi === "number") {
        shown += ` <span class="onnm-muted">(${formatValue(metrics.malignant_recall_lo, kind)}–${formatValue(metrics.malignant_recall_hi, kind)})</span>`;
      }
      return `<tr><th scope="row">${label}</th><td>${shown}</td><td>${parent ? formatDelta(metrics[key], parentMetrics[key], kind) : ""}</td></tr>`;
    })
    .join("");
}

function communityLine(community) {
  const total = community?.lesion_rows_total;
  if (!total) return "Trained on the public BTXRD dataset alone, with no community scans.";
  const balance = Object.entries(community.class_balance || {})
    .map(([label, count]) => `${count} ${escapeHtml(label)}`)
    .join(", ");
  const batches = community.batches === 1 ? "1 batch" : `${community.batches} batches`;
  return `Includes ${total} reviewed community scan${total === 1 ? "" : "s"} (${balance}) from ${batches}.`;
}

function versionCard(version, byName) {
  const parent = version.parent ? byName.get(version.parent) : null;
  const status = version.status || "candidate";
  const held = status === "held" && version.held_because
    ? `<p class="onnm-version-held"><strong>Not promoted:</strong> ${escapeHtml(version.held_because)}</p>`
    : "";
  return `
    <article class="onnm-panel onnm-version" id="${escapeHtml(version.version)}">
      <header class="onnm-version-head">
        <h2>${escapeHtml(version.version)}</h2>
        <span class="onnm-version-status is-${escapeHtml(status)}">${STATUS_TEXT[status] || escapeHtml(status)}</span>
      </header>
      <p class="onnm-caption">
        Registered ${escapeHtml(version.created_at)}${parent ? ` · compared with <a href="#${escapeHtml(parent.version)}">${escapeHtml(parent.version)}</a>` : " · first version"}
      </p>
      ${held}
      <div class="onnm-table-wrap">
        <table class="onnm-table onnm-version-metrics">
          <thead><tr><th scope="col">Held-out test set</th><th scope="col">Score</th><th scope="col">${parent ? `Change from ${escapeHtml(parent.version)}` : ""}</th></tr></thead>
          <tbody>${metricRows(version, parent)}</tbody>
        </table>
      </div>
      <p>${communityLine(version.community)}</p>
      ${version.note ? `<p class="onnm-muted">${escapeHtml(version.note)}</p>` : ""}
    </article>`;
}

export async function renderVersions(main) {
  const versions = [...(ledger.versions || [])];
  const byName = new Map(versions.map((v) => [v.version, v]));
  const serving = versions.find((v) => v.status === "serving");
  versions.reverse(); // newest first

  main.insertAdjacentHTML(
    "beforeend",
    `
    <section class="onnm-panel">
      <h1>Model versions</h1>
      <p class="onnm-hero-lede">
        Every version of the model, what it learned from and how it scored. A new
        version only replaces the old one if none of its guarded scores fell by more
        than a point. One that did is listed here as held, with the reason.
      </p>
      <p class="onnm-caption">
        ${serving ? `Now serving <a href="#${escapeHtml(serving.version)}">${escapeHtml(serving.version)}</a>. ` : ""}Ledger updated ${escapeHtml(ledger.updated_at)}.
        Scores are on the same held-out BTXRD test split for every version, so they
        can be compared directly. The interval after malignant recall is its 95%
        bootstrap range: with 49 malignant test films, small moves are within noise.
      </p>
    </section>
    ${versions.map((v) => versionCard(v, byName)).join("")}
    `,
  );
}
