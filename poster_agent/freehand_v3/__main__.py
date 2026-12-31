"""Opt-in CLI for local replay and explicit free planner requests."""
import argparse
import asyncio
import json
from pathlib import Path

from poster_agent.ingest import load_brief
from .design import Design, layout
from .planner import PROMPT, deepseek, request
from .render import render, steps_for
from .art import generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from .critic import MODELS, GEMMA
    parser.add_argument("--critic", nargs="?", const=GEMMA, choices=MODELS,
                        help="Send printable fields and poster previews to OpenRouter for independent review")
    parser.add_argument("--start-plan", type=Path, help="Start critic review from a saved composition on supplied art")
    parser.add_argument("brief", type=Path)
    parser.add_argument("out", type=Path, help="Fresh directory for this draft")
    parser.add_argument("--logo", type=Path, required=True)
    art = parser.add_mutually_exclusive_group()
    art.add_argument("--art", type=Path)
    art.add_argument("--no-art", action="store_true",
                     help="Compose with type, vector graphics and supplied assets without image generation")
    art.add_argument("--generate-at", metavar="COMFY_URL",
                     help="DeepSeek directs FLUX, then sees the generated art at TokenHarbor")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subject", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path, help="Render a local JSON plan")
    mode.add_argument("--contract", action="store_true", help="Print local planner inputs")
    mode.add_argument("--deepseek", action="store_true",
                      help="Send printable fields, style, art and any review inputs to TokenHarbor")
    parser.add_argument("--previous", type=Path, help="Previous plan JSON for revision")
    parser.add_argument("--feedback", help="Feedback to include with previous plan")
    parser.add_argument("--preview", type=Path, help="Previous preview for visual revision")
    parser.add_argument("--repairs", type=int, choices=range(4), default=0)
    parser.add_argument("--readable", action="store_true", help="Exit with an error if the direct draft fails the 360px readability audit")
    parser.add_argument("--keep-logo", action="store_true", help="Keep supplied KCT artwork unchanged")
    parser.add_argument("--background-design", action="store_true",
                        help="Design artwork before composition and refine on reviewer request")
    parser.add_argument("--balanced", action="store_true", help="Compose freely with readability and asset checks")
    parser.add_argument("--visual-review", action="store_true",
                        help="Send the rendered draft including logos, photos and copy to the Balanced revision model")
    parser.add_argument("--creative-first", action="store_true", help="Compose freely before reviewing measurements")
    parser.add_argument("--creative", action="store_true", help="Explore art directions, enable layered typography and compare spatial drafts")
    parser.add_argument("--logo-variant", nargs=2, action="append", default=[], metavar=("NAME", "FILE"))
    parser.add_argument("--compare-plan", type=Path, help="Compare a second local plan against --plan")
    parser.add_argument("--spatial", action="store_true", help="Review measured placement in a second direct planning call")
    parser.add_argument("--knowledge", action="store_true", help="Add local design observations to direct planner prompts")
    parser.add_argument("--direct", action="store_true", help="Place individual lines from YAML or canvas and fields JSON")
    parser.add_argument("--copy", type=Path, help="Local printable field values for direct mode")
    parser.add_argument("--photo", action="append", type=Path, default=[], help="Local photo for direct mode, repeatable")
    parser.add_argument("--qr", type=Path)
    parser.add_argument("--portrait-crop", nargs=3, type=int, metavar=("CX", "CY", "DIAMETER"))
    parser.add_argument("--logo-aspect", type=float)
    args = parser.parse_args(argv)
    if args.background_design and (not args.critic or args.start_plan):
        parser.error("--background-design requires --critic and fresh composition")
    if args.no_art and not (args.direct and args.balanced):
        parser.error("--no-art requires --direct --balanced")
    if args.critic and not args.visual_review:
        parser.error("--critic requires --visual-review")
    if args.start_plan and not (args.critic and args.art):
        parser.error("--start-plan requires --critic and --art")
    if args.visual_review and not (args.direct and args.balanced and args.deepseek):
        parser.error("--visual-review requires --direct --balanced --deepseek")
    if args.visual_review and args.copy:
        parser.error("--copy stays local and cannot be sent in a rendered draft")
    if args.compare_plan and not args.plan:
        parser.error("--compare-plan requires --plan")
    if args.balanced and (args.creative_first or args.creative):
        parser.error("Choose --balanced alone as the creative mode")
    if args.creative_first or args.balanced:
        args.creative = True
    if args.creative or args.compare_plan:
        args.spatial = True
    if args.direct:
        from .direct import run
        return asyncio.run(run(args, parser))
    if args.keep_logo or args.logo_variant or args.spatial or args.knowledge or args.readable or args.photo or args.copy or args.qr or args.portrait_crop or args.logo_aspect is not None:
        parser.error("Direct asset options require --direct")
    if args.brief.is_dir():
        args.brief = args.brief / "brief.yaml"
    brief = load_brief(args.brief)
    data = request(brief)
    if args.contract:
        print(PROMPT, json.dumps(data, indent=2))
        return
    if args.generate_at and not args.deepseek:
        parser.error("--generate-at requires --deepseek")
    if brief.partner_assets or len(brief.speakers) + bool(brief.chief_guest) > 1:
        parser.error("Use the existing pipeline for partner marks or multiple speakers")
    if any(person and person.asset for person in [brief.chief_guest, *brief.speakers]) and not args.subject:
        parser.error("This brief calls for a speaker image. Supply --subject with a local cutout")
    if brief.photo_assets and not args.art:
        parser.error("This brief has supplied photos. Select a background with --art")
    for path in (args.logo, args.art, args.subject, args.previous, args.preview):
        if path and not path.is_file():
            parser.error(f"Missing input {path}")
    if args.out.exists():
        parser.error("Choose a new draft directory")
    if args.deepseek:
        if args.subject:
            parser.error("Use local plans for supplied subjects")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.with_name(args.out.name+".attempt-0.json").exists():
            parser.error("An attempt already exists. Choose another output name")
        if args.generate_at:
            prefix = args.out.name
            direction = args.out.with_name(prefix+".direction.json")
            if direction.exists():
                parser.error("Reuse the generated image with --art or choose another output name")
            result, usage = deepseek(brief, [], director=True)
            prompt = result.get("prompt")
            if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 2000:
                raise ValueError("Invalid art prompt")
            direction.write_text(json.dumps(dict(prompt=prompt, usage=usage), indent=2))
            args.art = args.out.with_name(prefix+".art.png")
            generate(prompt, args.seed, data["height"], args.generate_at, args.art)
        images = [p for p in (args.art, args.preview) if p]
        review = {}
        if args.previous:
            review["previous"] = json.loads(args.previous.read_bytes())
        if args.feedback:
            review["feedback"] = args.feedback
        for i in range(args.repairs+1):
            raw, usage = deepseek(brief, images, review)
            record = args.out.with_name(f"{args.out.name}.attempt-{i}.json")
            record.parent.mkdir(parents=True, exist_ok=True)
            with record.open("x", encoding="utf8") as f:
                json.dump({"usage": usage, "plan": raw}, f, indent=2)
            try:
                design = Design.model_validate(raw)
                if design.subject:
                    raise ValueError("Remove subject. No cutout is available")
                lines = layout(brief, design)
                steps_for(design, data["height"], lines, args.logo, args.art)
                break
            except ValueError as exc:
                if i == args.repairs:
                    raise
                review = {"previous": raw, "feedback": str(exc)}
    else:
        design = Design.model_validate_json(args.plan.read_text(encoding="utf-8-sig"))
    print(asyncio.run(render(brief, design, args.out, args.logo, args.art, args.subject)))


if __name__ == "__main__":
    main()
