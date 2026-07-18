"""Write crew results to timestamped markdown files under output/."""

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"


def save_report(name: str, content: str) -> Path:
    """Save a crew's final output and return the file path.

    Files are named <crew>-<YYYYMMDD-HHMMSS>.md so repeated runs never
    overwrite each other. The output/ directory is gitignored.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = OUTPUT_DIR / f"{name}-{stamp}.md"
    path.write_text(content, encoding="utf-8")
    return path
