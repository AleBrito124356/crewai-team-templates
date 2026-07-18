"""Content team: researcher -> outline strategist -> writer -> editor.

Four agents turn a one-line topic into a complete, sourced blog post. The
researcher is the only agent with tool access; everyone downstream works
from its findings, which keeps the run cheap and every fact traceable to
a URL.

Process.sequential fits this pipeline because each stage strictly consumes
the previous stage's output. Process.hierarchical would only help if you
wanted a managing-editor agent that can bounce a weak draft back for
another research pass - that roughly doubles the LLM calls, so it is not
the default here.
"""

from crewai import Agent, Crew, Process, Task

from shared.llm import get_llm
from shared.tools import DuckDuckGoSearchTool


def build_crew(verbose: bool = True) -> Crew:
    """Assemble the content crew. Kick off with inputs={"topic": "..."}."""
    factual_llm = get_llm(temperature=0.3)
    creative_llm = get_llm(temperature=0.7)

    researcher = Agent(
        role="Web Researcher",
        goal=(
            "Gather current, verifiable facts on the assigned topic, with a "
            "source URL attached to every single claim"
        ),
        backstory=(
            "You cut your teeth fact-checking for a tech trade publication, "
            "where an unsourced claim meant a correction column and an unhappy "
            "editor. You search from multiple angles - definitions, numbers, "
            "criticism, recent news - and you never paraphrase a statistic "
            "without keeping its URL."
        ),
        tools=[DuckDuckGoSearchTool()],
        llm=factual_llm,
        max_iter=6,
        allow_delegation=False,
        verbose=verbose,
    )

    outline_strategist = Agent(
        role="Outline Strategist",
        goal=(
            "Turn raw research into a logical article outline a reader can "
            "follow without ever backtracking"
        ),
        backstory=(
            "You spent years as a developmental editor for technical books. "
            "Your specialty is finding the one narrative thread in a pile of "
            "notes and cutting everything that does not serve it. You think in "
            "section headings, and you know an outline is done when removing "
            "any section breaks the argument."
        ),
        llm=factual_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    writer = Agent(
        role="Long-form Technical Writer",
        goal=(
            "Turn an outline and research brief into a clear, engaging draft "
            "that never states a fact absent from the research"
        ),
        backstory=(
            "You write developer-facing content for a living and you hate "
            "filler. Short sentences, concrete examples, numbers over "
            "adjectives. You treat the research brief as your only source of "
            "truth: if a fact is not in it, it does not go in the draft."
        ),
        llm=creative_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    editor = Agent(
        role="Line Editor",
        goal=(
            "Cut flab, fix structure drift, and verify every claim in the "
            "draft still points to a source"
        ),
        backstory=(
            "Fifteen years editing technical publications taught you that the "
            "second draft is where articles are actually written. You delete "
            "throat-clearing intros, split run-on paragraphs, and cross-check "
            "the draft against the research brief line by line before signing "
            "off."
        ),
        llm=factual_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    research_task = Task(
        description=(
            "Research this topic thoroughly: {topic}\n\n"
            "Run at least three distinct searches from different angles: the "
            "core concept, recent developments or numbers, and common "
            "criticisms or pitfalls. From the results, collect 8 to 12 "
            "concrete findings - facts, statistics, expert positions, or "
            "notable examples. Discard anything you cannot attach a URL to."
        ),
        expected_output=(
            "A research brief in markdown: a bullet list of 8 to 12 findings, "
            "each one sentence plus its source URL, followed by the 3 "
            "strongest sources for further reading."
        ),
        agent=researcher,
    )

    outline_task = Task(
        description=(
            "Using the research brief, design the outline for an article on: "
            "{topic}\n\n"
            "Choose one clear thesis the research supports. Produce 5 to 7 "
            "sections: a heading for each, a one-sentence statement of the "
            "point the section makes, which research findings it will use, "
            "and a word budget per section totalling 1200 to 1800 words."
        ),
        expected_output=(
            "A markdown outline: working title, one-sentence thesis, and 5 to "
            "7 H2 sections each with its point, assigned research findings "
            "and word budget."
        ),
        agent=outline_strategist,
        context=[research_task],
    )

    writing_task = Task(
        description=(
            "Write the full article on {topic}, following the outline "
            "exactly. Use markdown with H2 section headings. Cite inline with "
            "bracketed numbers like [1] that map to a numbered Sources "
            "section at the end. Do not invent facts, statistics or quotes: "
            "everything factual must come from the research brief."
        ),
        expected_output=(
            "A complete 1200 to 1800 word markdown draft with title, "
            "introduction, all outlined sections, conclusion, and a numbered "
            "Sources section with URLs."
        ),
        agent=writer,
        context=[outline_task, research_task],
    )

    editing_task = Task(
        description=(
            "Edit the draft to publication quality. Tighten the prose and "
            "delete filler. Check the structure still matches the outline's "
            "intent. Verify every inline citation maps to a URL in the "
            "Sources section and that every listed source is actually cited. "
            "Make the title and opening paragraph earn attention without "
            "clickbait. Return the finished post itself, not editing notes."
        ),
        expected_output=(
            "The final publication-ready blog post in markdown, 1200 to 1800 "
            "words, with a complete numbered Sources section. This is the "
            "crew's deliverable."
        ),
        agent=editor,
        context=[writing_task, research_task],
    )

    return Crew(
        agents=[researcher, outline_strategist, writer, editor],
        tasks=[research_task, outline_task, writing_task, editing_task],
        process=Process.sequential,
        verbose=verbose,
    )
