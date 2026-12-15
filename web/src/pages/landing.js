/**
 * Public landing page.
 *
 * Every number, contributor and country marker comes from a same-origin Worker
 * API, and the globe keeps its canvas implementation rather than re-drawing in
 * the DOM, because it animates.
 */

import globeMarkup from "../globe/markup.html?raw";
import world from "../globe/countries-110m.json";
import { mountGlobe } from "../globe/globe.js";
import { getContributors, getGlobe, getStats } from "../api.js";

/**
 * The public release version, shown in the eyebrow, the lede and the call to action.
 *
 * This is the *release* line, not the model ledger. The two are deliberately
 * separate: `model_versions.json` tracks trained checkpoints and currently serves
 * `v1.0.0`, promoted only by `scripts/version_model.py` when no guarded metric has
 * regressed. This number moves when what a visitor gets changes, which includes
 * changes that touch no weights at all.
 *
 * 0.1.1 was the first such move: the model was unchanged, and the release was
 * the Terms gate, the Privacy notice and the governance work behind them.
 *
 * 0.2.0 changes what the visitor is shown about the model's reasoning. The heat
 * map is no longer Grad-CAM -- an attribution computed after the answer, which
 * scored 0.0936 on the pointing game against a chance level of 0.0314 -- but a
 * lesion map the network is trained to produce, scoring 0.72 on the same test.
 * Uploads combining two views in one image are also now detected and flagged.
 */
const MODEL_VERSION = "0.2.0";

function escapeHtml(value) {
  return String(value ?? "").replace(
    /[&<>"']/g,
    (character) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        character
      ],
  );
}

function safeImageUrl(value) {
  try {
    const url = new URL(String(value || ""));
    return url.protocol === "https:" ? escapeHtml(url.href) : "";
  } catch {
    return "";
  }
}

function formatCount(value) {
  if (value === null || value === undefined || value === "") return "-";
  return Number.isFinite(Number(value)) ? Number(value).toLocaleString() : "-";
}

function statTile(value, label) {
  return `
    <div class="onnm-globe-stat">
      <span class="onnm-globe-stat-value">${formatCount(value)}</span>
      <span class="onnm-globe-stat-label">${label}</span>
    </div>`;
}

function contributorCard(contributor) {
  const name = String(contributor?.name || "Contributor");
  const safeName = escapeHtml(name);
  const count = Math.max(0, Number(contributor?.approved_contributions) || 0);
  const picture = safeImageUrl(contributor?.picture);
  const initials = escapeHtml(
    name
      .split(/\s+/)
      .slice(0, 2)
      .map((part) => part[0] || "")
      .join("")
      .toUpperCase() || "C",
  );
  const avatar = picture
    ? `<img class="onnm-contributor-avatar" src="${picture}" alt="" referrerpolicy="no-referrer" />`
    : `<span class="onnm-contributor-avatar onnm-account-initials" aria-hidden="true">${initials}</span>`;
  const noun = count === 1 ? "contribution" : "contributions";

  return `
    <article class="onnm-contributor-card">
      ${avatar}
      <span><strong>${safeName}</strong><small>${formatCount(count)} approved ${noun}</small></span>
    </article>`;
}

export async function renderLanding(main, state) {
  const signedIn = Boolean(state.session?.signed_in);
  const cta = signedIn
    ? `<a class="onnm-home-cta onnm-btn onnm-btn-primary" href="/scanner" data-link>Test ONNM v${MODEL_VERSION}</a>`
    : `<a class="onnm-home-cta onnm-btn onnm-btn-primary" href="/terms" data-link>Create a free account with Google</a>`;

  main.insertAdjacentHTML(
    "beforeend",
    `
    <div class="onnm-home-grid">
      <div class="onnm-home-mission">
        <section class="onnm-home-hero">
          <p class="onnm-hero-eyebrow">Open bone X-ray research · ONNM v${MODEL_VERSION}</p>
          <h1 class="onnm-hero-title">Test the current model and help us train the next one.</h1>
          <p class="onnm-hero-subtitle">
            ONNM v${MODEL_VERSION} screens bone X-rays for possible lesions, and creating an
            account to use it costs nothing. The project is in early development and it
            changes often, so what comes back is a research result rather than an answer.
          </p>
          <p class="onnm-hero-subtitle">
            It runs on images people choose to share, which is what makes a next version
            possible at all. Where we would like to take it is recognising individual
            types of bone cancer rather than treating them as one category, and adding a
            second model that explains in words why the scanner reached its answer, though
            both are hard problems and neither is close yet.
          </p>
        </section>
        ${cta}
        <p class="onnm-home-tool-note">This is a research tool only, not a medical device, and its output is not medical advice.</p>
      </div>

      <section class="onnm-home-community" aria-labelledby="community-heading">
        <div class="onnm-globe-heading">
          <span>Community reach</span>
          <h2 id="community-heading">Country-level activity</h2>
        </div>
        <div class="onnm-globe-host" id="globe-host">${globeMarkup}</div>
        <p class="onnm-globe-note" id="globe-note" aria-live="polite">Loading community activity…</p>
        <div class="onnm-globe-stats" id="stats" aria-label="Project totals">
          ${statTile(null, "Registered users")}
          ${statTile(null, "Reviewed shared scans")}
          ${statTile(null, "Countries represented")}
        </div>
      </section>
    </div>

    <section class="onnm-scan-output" aria-labelledby="scan-output-heading">
      <div class="onnm-section-heading">
        <span>After a scan</span>
        <h2 id="scan-output-heading">What the scanner gives you back</h2>
      </div>
      <div class="onnm-scan-output-copy">
        <p>
          An upload comes back with a calibrated probability for each of the three
          classes the model knows, which are normal, benign and malignant, and with a
          map drawn over the radiograph marking where it thinks a lesion is. That map
          is produced by a part of the network trained specifically to locate lesions,
          so it is the model answering where, rather than a picture of which pixels
          moved the score.
        </p>
        <p>
          Sometimes you get none of that, because when the model is not confident
          enough the finding is held back and the result reads as inconclusive, and this
          happens
          on films that do contain a lesion as well as on healthy ones, so an
          inconclusive result is not a quiet all-clear. Nothing you upload is stored
          or shared unless you tick the box for that particular image.
        </p>
        <p>
          <strong>Lesion map.</strong> As well as scoring an X-ray, the scanner draws
          where it thinks the lesion is, using a part of the network that was trained
          on lesion outlines a person drew by hand.
        </p>
      </div>
      <p class="onnm-metric-warning">
        Every result needs a qualified clinician to read it, because this prototype has
        no FDA, CE or MHRA clearance and must never direct patient care.
      </p>
    </section>

    <section class="onnm-terms" id="terms" aria-labelledby="terms-heading">
      <div class="onnm-section-heading">
        <span>Terms of use</span>
        <h2 id="terms-heading">What happens to an image you upload</h2>
      </div>

      <div class="onnm-terms-notice">
        <h3>You can withdraw a shared image until it is approved</h3>
        <p>
          Sharing is optional and is asked separately for every image. While a
          shared image is still waiting to be reviewed, you can delete it at any
          time from <a href="/profile" data-link>your account page</a>, and it
          leaves the review queue immediately.
        </p>
        <p>
          <strong>That self-service window closes when a reviewer approves the
          image</strong>, but your rights do not. After approval you can still ask
          us and we will delete the stored copy. What cannot be undone is the
          training itself: once a model has learned from an image, no technique
          removes that image's contribution from the weights, and we will not
          claim otherwise. Approval is the last point at which the decision is
          entirely yours, so if you are unsure, delete it before then.
        </p>
      </div>

      <ol class="onnm-terms-list">
        <li>
          <strong>This is for research and education only.</strong> ONNM is not a
          medical device, it has no FDA, CE or MHRA clearance and it has not been
          clinically validated, so its output must never be used to make, confirm or
          delay a clinical decision.
        </li>
        <li>
          <strong>Only upload images you are entitled to use.</strong> An identifiable
          patient radiograph does not belong here, and if an image carries a name, a
          hospital number or any other burned-in identifier then it should not be
          uploaded at all.
        </li>
        <li>
          <strong>Nothing is shared unless you tick the box.</strong> Sharing is off by
          default and you are asked again for every image, because agreeing once says
          nothing about the next file you open, and a scan you keep to yourself is
          analysed and then the image is discarded.
        </li>
        <li>
          <strong>We keep a small processed copy rather than your original file.</strong>
          A shared image is shrunk down before it is stored, so what we hold is coarse
          enough that nobody could be identified from it, and any DICOM tags the file
          arrived with are stripped out first.
        </li>
        <li>
          <strong>Only three parties ever meet a shared image</strong>, which are you, the
          single reviewer account that assigns its label, and the model it goes on to
          train. It is not published, sold or passed to anyone else.
        </li>
        <li>
          <strong>Refused images are deleted automatically.</strong> If a reviewer rejects
          an upload then its stored copy is erased within seven days.
        </li>
        <li>
          <strong>Location is recorded at country level and nothing finer.</strong> No IP
          address is stored, and the globe shows counts gathered up by country rather
          than anywhere a person has been.
        </li>
      </ol>
    </section>

    <section class="onnm-home-contributors" aria-labelledby="contributors-heading">
      <div class="onnm-section-heading">
        <span>Contributors</span>
        <h2 id="contributors-heading">People who shared approved research images</h2>
      </div>
      <div id="contributors" aria-live="polite">
        <p class="onnm-muted">Loading approved contributors…</p>
      </div>
    </section>`,
  );

  // Each public data surface fails independently. A problem with contributor
  // cards must never remove the globe, and a map outage must not hide totals.
  const [stats, globe, contributors] = await Promise.allSettled([
    getStats(),
    getGlobe(),
    getContributors(),
  ]);

  const statsHost = main.querySelector("#stats");
  const globeTotals = globe.status === "fulfilled" ? globe.value?.totals || {} : {};
  if (stats.status === "fulfilled") {
    statsHost.innerHTML = [
      statTile(stats.value?.users, "Registered users"),
      statTile(stats.value?.approved, "Reviewed shared scans"),
      statTile(globeTotals.countries_represented, "Countries represented"),
    ].join("");
  } else {
    statsHost.innerHTML = `<p class="onnm-muted">Project totals are temporarily unavailable.</p>`;
  }

  const contributorsHost = main.querySelector("#contributors");
  if (contributors.status === "fulfilled") {
    const people = contributors.value?.contributors || [];
    contributorsHost.innerHTML = people.length
      ? `<div class="onnm-contributor-grid">${people.map(contributorCard).join("")}</div>`
      : `<p class="onnm-muted">Approved contributors can choose to show their Google name and photo here from My Profile, and no account appears here on its own.</p>`;
  } else {
    contributorsHost.innerHTML = `<p class="onnm-muted">Contributor profiles are temporarily unavailable, but Google profiles stay private by default either way.</p>`;
  }

  const note = main.querySelector("#globe-note");
  const payload = globe.status === "fulfilled"
    ? globe.value
    : { markers: [], unplaced: { signups: 0, contributors: 0 } };
  const unplaced =
    (payload.unplaced?.signups || 0) + (payload.unplaced?.contributors || 0);
  if (globe.status !== "fulfilled") {
    note.textContent =
      "Community activity could not be loaded, though the globe is still here for orientation and currently shows no live markers.";
  } else if (!payload.markers?.length) {
    note.textContent =
      "No displayable country has been recorded yet, since signed-in activity is only ever recorded at country level rather than as a precise location.";
  } else if (unplaced) {
    note.textContent = `${formatCount(unplaced)} ${unplaced === 1 ? "account is" : "accounts are"} included in the totals but cannot be drawn, since markers only ever show aggregated countries, never precise locations.`;
  } else {
    note.textContent = "Drag to rotate, and note the markers show aggregated countries, never precise locations.";
  }

  return mountGlobe(main.querySelector("#globe-host"), {
    markers: payload.markers || [],
    world,
    autoRotate: true,
    height: 410,
  });
}
