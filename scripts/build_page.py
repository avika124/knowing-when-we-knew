"""Put the exported cases into the web page.

    python scripts/build_page.py

Reads web/template.html and results/page_cases.json, and writes docs/index.html,
one file with no outside dependencies.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "/*DATA*/"


def build():
    page = (ROOT / "web" / "template.html").read_text()
    cases = json.loads((ROOT / "results" / "page_cases.json").read_text())
    assert page.count(MARK) == 1
    return page.replace(MARK, json.dumps(cases, separators=(",", ":")).replace("<", "\\u003c"))


if __name__ == "__main__":
    target = ROOT / "docs" / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(build())
    print(f"{target.relative_to(ROOT)}, {target.stat().st_size / 1024:.0f} KB")
