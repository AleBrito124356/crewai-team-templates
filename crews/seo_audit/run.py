"""Run the SEO audit crew.

Usage:
    python main.py seo --url https://example.com
    python -m crews.seo_audit.run --url https://example.com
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
        prog="main.py seo",
        description="Audit one page and produce a prioritized SEO fix list.",
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Page URL to audit, e.g. https://example.com/pricing",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-agent progress output.",
    )
    args = parser.parse_args(argv)

    require_api_key()

    from crews.seo_audit.crew import build_crew

    crew = build_crew(verbose=not args.quiet)
    result = crew.kickoff(inputs={"url": args.url})
    path = save_report("seo-audit", str(result))
    print(f"\nDone. Audit saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
