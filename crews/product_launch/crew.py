"""Product launch: positioning strategist -> copywriter -> email sequencer -> social promoter.

One product brief in; positioning doc, landing page copy, a three-email
sequence and launch-day social posts out. No tools - this crew is pure
synthesis, which also makes it the cheapest in the repo.

The order matters: positioning is decided once, then every downstream
asset consumes it, so the headline, the emails and the posts all argue the
same thing. Process.sequential enforces that. A launch-director agent
reviewing cross-asset consistency is the textbook Process.hierarchical use
case - but sequential with shared context gets 90 percent of the benefit
at half the calls.
"""

from crewai import Agent, Crew, Process, Task

from shared.llm import get_llm


def build_crew(verbose: bool = True) -> Crew:
    """Assemble the launch crew. Kick off with inputs={"product_brief": "..."}."""
    strategy_llm = get_llm(temperature=0.4)
    copy_llm = get_llm(temperature=0.8)

    positioning_strategist = Agent(
        role="Positioning Strategist",
        goal=(
            "Extract from the brief exactly who this product is for, what "
            "pain it kills, and why it wins - before a word of copy exists"
        ),
        backstory=(
            "You run positioning workshops in the style of April Dunford's "
            "method: segment first, competitive alternatives second, "
            "differentiated value last. Copy written before positioning is "
            "guesswork, so you refuse to let the team skip this step."
        ),
        llm=strategy_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    copywriter = Agent(
        role="Landing Page Copywriter",
        goal=(
            "Turn positioning into landing copy where every line either "
            "advances the visitor toward the CTA or gets cut"
        ),
        backstory=(
            "You come from direct response: headlines about outcomes, not "
            "features; above-the-fold under 40 words; and never a superlative "
            "you cannot back with something concrete. You write to one "
            "reader, the target segment, and ignore everyone else."
        ),
        llm=copy_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    email_sequencer = Agent(
        role="Lifecycle Email Writer",
        goal=(
            "Write a three-email launch sequence that earns opens with "
            "specificity, not hype"
        ),
        backstory=(
            "You have run launch sequences where a subject line rewrite "
            "doubled open rates. Your rules: one idea per email, one CTA per "
            "email, subject lines under 50 characters, and urgency only from "
            "real reasons - never fake scarcity."
        ),
        llm=copy_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    social_promoter = Agent(
        role="Launch Social Writer",
        goal=(
            "Write launch posts natives of each platform would actually "
            "engage with, not one blast cross-posted everywhere"
        ),
        backstory=(
            "You have launched products on X, LinkedIn and Product Hunt and "
            "know each rewards a different register: X wants a sharp hook "
            "and a thread, LinkedIn wants a story with a lesson, Product "
            "Hunt wants maker candor about how the thing got built."
        ),
        llm=copy_llm,
        max_iter=3,
        allow_delegation=False,
        verbose=verbose,
    )

    positioning_task = Task(
        description=(
            "Work from this product brief:\n\n{product_brief}\n\n"
            "Produce the positioning: target segment with role and context; "
            "the top three pains ranked; competitive alternatives including "
            "doing nothing; two or three genuine differentiators; a value "
            "proposition sentence; a one-liner under 12 words; and three "
            "message pillars that all launch copy must reinforce."
        ),
        expected_output=(
            "A markdown positioning document with all seven elements, ending "
            "with the one-liner and the three message pillars clearly "
            "labeled."
        ),
        agent=positioning_strategist,
    )

    landing_task = Task(
        description=(
            "Write the landing page copy from the positioning: three hero "
            "headline options with one marked recommended; a subheadline "
            "under 25 words; three feature blocks, each a heading plus two "
            "sentences tied to a message pillar; a short objections section "
            "answering the four likeliest doubts; the primary CTA text and "
            "one lower-friction secondary CTA."
        ),
        expected_output=(
            "Complete landing page copy in markdown sections - hero, "
            "features, objections, CTAs - ready to paste into a page "
            "builder."
        ),
        agent=copywriter,
        context=[positioning_task],
    )

    email_task = Task(
        description=(
            "Write a three-email launch sequence consistent with the "
            "positioning and landing copy. Email 1, day 0: the announcement. "
            "Email 2, day 3: the pain and the mechanism of the fix. Email 3, "
            "day 7: last call with a concrete reason to act now that is not "
            "fake scarcity. Each email needs a subject under 50 characters, "
            "preview text under 90 characters, a body of 120 to 180 words, "
            "and exactly one CTA matching the landing page."
        ),
        expected_output=(
            "Three complete emails in markdown, each labeled with its send "
            "day and containing subject, preview text, body and CTA."
        ),
        agent=email_sequencer,
        context=[positioning_task, landing_task],
    )

    social_task = Task(
        description=(
            "Write the launch-day social posts, consistent with the "
            "positioning and landing copy. Three X posts: one hook post, one "
            "thread opener with a five-tweet thread outline, one question "
            "post inviting replies. One LinkedIn post of 120 to 200 words "
            "telling the founding insight as a story. A Product Hunt tagline "
            "under 60 characters plus a maker first comment of 100 to 150 "
            "words."
        ),
        expected_output=(
            "All launch posts in markdown grouped by platform - X, LinkedIn, "
            "Product Hunt - plus the full asset bundle recap. This is the "
            "crew's deliverable."
        ),
        agent=social_promoter,
        context=[positioning_task, landing_task],
    )

    return Crew(
        agents=[positioning_strategist, copywriter, email_sequencer, social_promoter],
        tasks=[positioning_task, landing_task, email_task, social_task],
        process=Process.sequential,
        verbose=verbose,
    )
