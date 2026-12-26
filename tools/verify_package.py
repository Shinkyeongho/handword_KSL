"""Check packaged source provenance, Python syntax, JSON and local Markdown links."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit.package.files import check_json, check_python
from toolkit.package.links import check_markdown
from toolkit.package.provenance import check_sources

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (check_python, check_json, check_markdown, check_sources)


def verify(root=ROOT):
    counts = {}
    for check in CHECKS:
        counts.update(check(root))
    return counts


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
