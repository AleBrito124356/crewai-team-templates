"""Run the product launch crew.

Usage:
    python main.py launch --brief "Norden is an AI property manager for ..."
    python main.py launch --brief-file brief.txt
    python -m crews.product_launch.run --brief "..."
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
        prog="main.py launch",
        description=(
            "Produce positioning, landing copy, a 3-email sequence and "
            "social posts from one product brief."
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--brief",
        help="Product brief as an inline string: what it is, for whom, key features.",
    )
    group.add_argument(
        "--brief-file",
        help="Path to a UTF-8 text file containing the product brief.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-agent progress output.",
    )
    args = parser.parse_args(argv)

    if args.brief_file:
        brief_path = Path(args.brief_file)
        if not brief_path.is_file():
            print(f"Brief file not found: {brief_path}", file=sys.stderr)
            return 2
        brief = brief_path.read_text(encoding="utf-8").strip()
    else:
        brief = args.brief.strip()

    if not brief:
        print("The product brief is empty.", file=sys.stderr)
        return 2

    require_api_key()

    from crews.product_launch.crew import build_crew

    crew = build_crew(verbose=not args.quiet)
    result = crew.kickoff(inputs={"product_brief": brief})
    path = save_report("product-launch", str(result))
    print(f"\nDone. Launch kit saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
