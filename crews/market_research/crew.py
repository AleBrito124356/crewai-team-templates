"""Market research: competitor finder -> feature comparator -> pricing analyst -> report writer.

Give it a product niche, get a competitive landscape report with a feature
matrix and a pricing table. Three of the four agents can search the web, so
this is the most call-hungry crew in the repo - see the cost table in the
README before running it in a loop.

Process.sequential works because each analysis builds on the competitor
list. Process.hierarchical would help if you wanted a research-lead agent
to keep sending the scout back out until category coverage looks complete;
budget roughly 2x the calls if you switch.
"""

from crewai import Agent, Crew, Process, Task

from shared.llm import get_llm
from shared.tools import DuckDuckGoSearchTool


def build_crew(verbose: bool = True) -> Crew:
    """Assemble the market research crew. Kick off with inputs={"niche": "..."}."""
    analytical_llm = get_llm(temperature=0.3)
    writing_llm = get_llm(temperature=0.5)

    search_tool = DuckDuckGoSearchTool()

    competitor_finder = Agent(
        role="Competitor Scout",
        goal=(
            "Find every product that actually competes in the given niche, "
            "not just the famous ones"
        ),
        backstory=(
            "You did competitive intelligence at a B2B SaaS company where "
            "missing one emerging competitor cost the sales team a quarter of "
            "deals. You search category terms, alternative-to queries and "
            "comparison posts, and you are strict about separating direct "
            "competitors from adjacent tools."
        ),
        tools=[search_tool],
        llm=analytical_llm,
        max_iter=6,
        allow_delegation=False,
        verbose=verbose,
    )

    feature_comparator = Agent(
        role="Feature Analyst",
        goal=(
            "Build an honest capability comparison, marking gaps as unknown "
            "instead of guessing"
        ),
        backstory=(
            "You evaluate software for procurement decisions. Vendors "
            "oversell, so you compare along concrete capabilities a buyer can "
            "verify, and you would rather write unknown in a cell than repeat "
            "a marketing claim as fact."
        ),
        tools=[search_tool],
        llm=analytical_llm,
        max_iter=6,
        allow_delegation=False,
        verbose=verbose,
    )

    pricing_analyst = Agent(
        role="Pricing Analyst",
        goal=(
            "Map each competitor's pricing model and spot the pattern in how "
            "the market charges"
        ),
        backstory=(
            "You have built pricing pages and torn apart hundreds more. You "
            "care about the model - per seat, per usage, flat - more than the "
            "sticker price, and you know published prices go stale, so you "
            "flag uncertainty instead of hiding it."
        ),
        tools=[search_tool],
        llm=analytical_llm,
        max_iter=6,
        allow_delegation=False,
        verbose=verbose,
    )

    report_writer = Agent(
        role="Market Report Writer",
        goal=(
            "Compress the team's findings into a landscape report an "
            "executive can act on in ten minutes"
        ),
        backstory=(
            "You wrote analyst notes for an industry research firm: verdict "
            "first, evidence after, tables over prose. A report that does not "
            "change a decision is a report that should not exist."
        ),
        llm=writing_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    find_task = Task(
        description=(
            "Map the competitive landscape for this product niche: {niche}\n\n"
            "Search category keywords, alternative-to queries and comparison "
            "articles. Identify 5 to 8 direct competitors. For each record "
            "the product name, website URL, one-line positioning, and primary "
            "target customer. Exclude tools that do not directly compete; "
            "list up to 3 of those separately as adjacent."
        ),
        expected_output=(
            "A markdown list of 5 to 8 direct competitors with name, URL, "
            "positioning and target customer, plus a short adjacent-tools "
            "list if relevant."
        ),
        agent=competitor_finder,
    )

    features_task = Task(
        description=(
            "For the competitors identified, compare capabilities across 6 to "
            "10 dimensions that matter to buyers in {niche}. Search to verify "
            "specific claims where the scout's notes are thin. Build a "
            "markdown table with competitors as rows and dimensions as "
            "columns; cell values are yes, no, partial or unknown. Footnote "
            "anything surprising."
        ),
        expected_output=(
            "A markdown comparison table of competitors by 6 to 10 capability "
            "dimensions using yes, no, partial or unknown cells, with "
            "footnotes for notable findings."
        ),
        agent=feature_comparator,
        context=[find_task],
    )

    pricing_task = Task(
        description=(
            "For each competitor found, determine the pricing approach: "
            "pricing model, whether a free tier exists, entry paid price and "
            "its unit, and how enterprise pricing is handled. Where a price "
            "cannot be confirmed, say so. End with one paragraph on the "
            "dominant pricing pattern in {niche}."
        ),
        expected_output=(
            "A markdown table - competitor, model, free tier, entry price, "
            "unit, notes - followed by a pricing-pattern paragraph and a "
            "caveat that published prices change frequently."
        ),
        agent=pricing_analyst,
        context=[find_task],
    )

    report_task = Task(
        description=(
            "Assemble the full competitive landscape report for {niche}. "
            "Structure: a market overview paragraph; the feature comparison "
            "table; the pricing table; a positioning map in words - who owns "
            "which segment; gaps and opportunities - underserved segments or "
            "missing capabilities the tables reveal; and exactly three "
            "actionable takeaways for a team entering this niche."
        ),
        expected_output=(
            "A complete markdown competitive landscape report with both "
            "tables embedded, a gaps-and-opportunities section, and exactly "
            "three takeaways. This is the crew's deliverable."
        ),
        agent=report_writer,
        context=[find_task, features_task, pricing_task],
    )

    return Crew(
        agents=[competitor_finder, feature_comparator, pricing_analyst, report_writer],
        tasks=[find_task, features_task, pricing_task, report_task],
        process=Process.sequential,
        verbose=verbose,
    )
