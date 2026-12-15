"""The generated globe files must be exactly what the generator writes.

``web/src/globe/globe.js``, ``globe.css`` and ``markup.html`` are generated from
``src/components/globe.py`` by ``scripts/extract_globe_module.py``. Commit
``d0e1078`` fixed the country fill (select a shape by ISO code, never by which
polygon a marker's coordinate falls in) directly in the generated ``globe.js``
and not in ``globe.py``. The generator still ran, so anyone regenerating would
have silently put the Belgium-fills-France bug back on the live site.

The fix now lives in ``globe.py``. These tests stop the two drifting apart again:
an edit made only to a generated file, or only to ``globe.py`` without
regenerating, fails here.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "extract_globe_module.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("extract_globe_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = _load_generator()
OUTPUTS = GENERATOR.render()


@pytest.mark.parametrize(
    "path", sorted(OUTPUTS), ids=lambda p: str(p.relative_to(ROOT))
)
def test_committed_file_matches_generator_output(path: pathlib.Path) -> None:
    committed = path.read_bytes().decode("utf-8")
    assert committed == OUTPUTS[path], (
        f"{path.relative_to(ROOT)} differs from what scripts/extract_globe_module.py "
        "writes. Make the change in src/components/globe.py, then run the script "
        "and commit both."
    )


def test_check_mode_reports_no_drift() -> None:
    assert GENERATOR.main(["--check"]) == 0


def test_generated_globe_selects_shapes_by_country_code() -> None:
    js = OUTPUTS[GENERATOR.OUT]
    assert 'import { COUNTRY_MAP_IDS } from "./country-ids.js";' in js
    assert "COUNTRY_MAP_IDS[marker.country] === String(feature.id)" in js
    assert "geoContains" not in js


def test_python_page_selects_shapes_by_country_code() -> None:
    globe = GENERATOR.load_globe_module()
    html = globe._build_html(
        d3_script="",
        topojson_script="",
        world_json="null",
        markers_json='[{"lat": 50.5, "lng": 4.5, "label": "Belgium", '
        '"country": "BE", "count": 1, "layer": "signup"}]',
        auto_rotate=False,
        height=460,
    )
    assert "COUNTRY_MAP_IDS[marker.country] === String(feature.id)" in html
    assert "geoContains" not in html
    assert '"BE":"056"' in html
    assert '"country":"BE"' in html
