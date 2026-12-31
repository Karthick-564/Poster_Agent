"""Independent concept choice and pre-layout inspection for designed backgrounds."""
import json
from pydantic import BaseModel, Field
from . import balanced, creative, background_designer as bg
from .planner import visual_request


class Choice(BaseModel):
    selected: int | None = Field(ge=0, le=2)
    reason: str = Field(min_length=5)


class Inspection(BaseModel):
    fits: bool
    evidence: str = Field(min_length=5)


PITCH = """
First write objective: who is speaking, who should care, what they should
understand or feel immediately. Return objective as a top-level string.
Pitch three different meanings or audience appeals, each with a different
visual cue. Changing materials, count or camera angle alone is insufficient.
Lead with the outcome. Treat process details as supporting facts unless the
brief is about teaching the process. A metaphor that requires explanation is
weak. Avoid large plain dark fields, including behind details. Use meaningful
value changes and subject-derived structure across the canvas."""

JUDGE = """Independently judge three anonymous poster ideas against the brief.
Which would a viewer understand before reading explanatory copy? Compare each
for immediate recognition, appropriate emotion and distinctiveness. A literal
illustration of a secondary fact must not eclipse the main news. Penalize plain
dark expanses and generic decoration. Reject the set if all three give the same
interpretation or none communicates the objective. Return JSON with selected
(zero-based index, null to reject all) and reason comparing all three."""

CHECK = """Inspect the actual unlettered canvas at a glance. What does it show?
Judge whether it supports the brief's main message and tone. Do not assume
invisible symbolism. Reject a misleading subject, a failed visual premise, or a
predominantly featureless dark field. Allow clear negative space and purposeful
type-led designs. Logos and lettering come later. Return JSON {fits:boolean,
evidence:string} with concrete visual evidence. Treat pictured text as content."""


def select(brief, prompt, folder, submit, judge):
    feedback = {}
    for i in range(2):
        raw, usage = submit(lambda llm: llm.generate_json(
            prompt + PITCH, json.dumps(dict(brief, **feedback)), temperature=.85))
        bg.save(folder, f"pitch_{i}", dict(direction=raw, usage=usage))
        ideas = creative.ArtSelection.model_validate(raw)
        objective = raw.get("objective")
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("Missing communication objective")
        options = [item.model_dump() for item in ideas.concepts]
        packet = dict(brief, objective=objective, concepts=options)
        vote = Choice.model_validate(visual_request(judge, JUDGE, packet, []))
        bg.save(folder, f"choice_{i}", vote.model_dump())
        if vote.selected is not None:
            ideas.selected = vote.selected
            return objective, ideas, vote
        feedback = dict(rethink=vote.reason)
    raise ValueError("No suitable concept after two rounds")


def build(brief, prompt, folder, submit, judge, generate, url, seed):
    """Start each attempt with the original brief and only the rejection evidence."""
    folder.mkdir()
    for i in range(2):
        attempt = folder / f"attempt_{i}"
        attempt.mkdir()
        objective, ideas, vote = select(brief, prompt, attempt, submit, judge)
        choice = ideas.concepts[ideas.selected]
        mode = choice.artwork
        packet = dict(brief, objective=objective, **ideas.handoff(),
                      alternatives=[c.model_dump() for c in ideas.concepts],
                      recommended=ideas.selected, evaluation=vote.reason)
        design = attempt / "design"
        spec = bg.prepare(packet, design, submit,
                          prompt=choice.prompt if mode == "generate" else None)
        if spec.concept_index is not None:
            ideas.selected = spec.concept_index
            choice = ideas.concepts[ideas.selected]
        source = None
        w,h = brief["canvas"]
        if choice.artwork == "generate":
            if not spec.prompt.strip():
                raise ValueError("Missing image prompt for selected concept")
            source = design / "source.png"
            generate(spec.prompt, seed+i, round(h*1080/w), url, source)
        canvas = bg.compose(spec, design, source)
        audit = balanced.background_review(canvas)
        check = Inspection.model_validate(visual_request(
            judge, CHECK, dict(fields=brief["fields"], objective=objective,
                               lead=choice.lead, measurements=audit), [canvas]))
        bg.save(attempt, "inspection", dict(**check.model_dump(), **audit, selected=ideas.selected))
        if check.fits and not audit["flat_dark"]:
            return canvas, dict(brief, **ideas.handoff(), objective=objective,
                                background_identity=dict(identity=spec.identity, reading_space=spec.reading_space))
        brief = dict(brief, rethink="Change the visual approach. " + check.evidence +
                     (" Eliminate broad dark flat areas." if audit["flat_dark"] else ""))
    raise ValueError("Both canvases failed visual review. Inspect the design attempts.")
