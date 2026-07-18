"""Run the market research crew.

Usage:
    python main.py market --niche "AI meeting notetakers"
    python -m crews.market_research.run --niche "..."
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from shared.llm import require_api_key  # noqa: E402
from shared.output import save_report  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="main.py market",
        description="Produce a competitive landscape report for a product niche.",
    )
    parser.add_argument(
        "--niche",
        required=True,
        help='Product niche to analyze, e.g. "AI meeting notetakers".',
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-agent progress output.",
    )
    args = parser.parse_args(argv)

    require_api_key()

    from crews.market_research.crew import build_crew

    crew = build_crew(verbose=not args.quiet)
    result = crew.kickoff(inputs={"niche": args.niche})
    path = save_report("market-research", str(result))
    print(f"\nDone. Landscape report saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
