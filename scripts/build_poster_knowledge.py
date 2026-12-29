"""Build the local v3 design library from catalog annotations and cached measurements."""
import csv
import json
from collections import Counter
from pathlib import Path, PureWindowsPath
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = {"Accelerating Edge AI From Concept to Deployment with Jetson Nano.jpg",
           "KI_Onam Event.jpg", "KI_Onam Event2.jpg", "Quorum_Invite_Guest.jpg"}

# Editorial summaries of recurring motifs in the catalog. Never forward raw OCR or filenames.
PROFILES = {
    "workshop/talk": ("workshop|training|edge ai|seminar|faculty development|masterclass|lecture|expert talk",
        "A recognizable working component or instrument carries the topic in a single glance.",
        "The technical subject gets the strongest weight. Outcomes read as parallel short phrases."),
    "festival/wishes": ("festival|onam|pongal|diwali|ugadi|wishes|christmas|holi",
        "One cultural object or campus silhouette establishes place. Its material supplies the palette.",
        "A bold festival name pairs with a quieter expressive greeting. Event details share a clear axis."),
    "launch/inauguration": ("inauguration|launch|chief guest|keynote|guest lecture|guest speaker",
        "A restrained detail from the venue or discipline leaves breathing room for the guest.",
        "A small spaced role label links the guest name to the portrait. The session title has its own rhythm."),
    "hiring": ("recruitment|hiring|vacancies|applications|join the team|audition",
        "Team activity or equipment anchors the photograph at an edge.",
        "A compact qualifier distinguishes the role within a bold campaign headline."),
    "conference/summit": ("conference|summit|conclave|symposium",
        "A discipline-specific motif frames a single focal image.",
        "Repeated speaker names share a baseline rhythm and equal visual weight."),
    "admission/programme": ("admission|admissions|programme|courses|study abroad|enrolment",
        "A real activity gives the program a recognizable visual identity.",
        "Program names and their durations share an accent, with quieter descriptions."),
    "cultural": ("theatre|drama|dance|book fest|concert|music|cultural",
        "A stage prop or material texture sets the mood with a natural accent color.",
        "Expressive title lettering leaves a clear pause before the practical details."),
    "sports": ("sports|marathon|race|tournament|athletics",
        "The direction of movement creates a natural reading path.",
        "A strong action word carries the title while the date reads at a glance."),
    "alumni": ("alumni|reunion|batch",
        "A familiar campus landmark grounds the memory of a particular year.",
        "The year or anniversary number acts as part of the headline."),
    "achievement/congratulations": ("congratulations|achievement|award|accreditation",
        "An authentic award or achievement image provides the focal point.",
        "A single achievement or result carries greater emphasis than the supporting context."),
    "commemoration": ("foundation day|technology day|anniversary|independence day|commemoration",
        "A campus landmark or student project connects the occasion to the institution.",
        "The occasion and its theme form a compact title with contrasting weights."),
    "campaign/awareness": ("awareness|mental health|campaign|soil day",
        "A recognizable object supplies both the palette and a recurring visual motif.",
        "One call to action stands apart from supporting facts."),
    "invitation": ("invite|invitation|cordially",
        "Architectural details and understated color frame a formal invitation.",
        "A restrained title and small separators distinguish hosts from the schedule."),
    "notice": ("notice|registration|deadline",
        "A quiet background keeps administrative details easy to scan.",
        "The deadline and action are paired with clear visual priority."),
    "event": ("event|celebration",
        "A candid moment or familiar campus setting gives the event a local identity.",
        "A distinctive title anchors the event information to a shared alignment."),
}


def build():
    records = json.loads((ROOT / "data/design_priors_cache/corpus_features.json").read_bytes())
    by_name = {PureWindowsPath(row["path"]).name.casefold(): row for row in records}
    with (ROOT / "data/samples/catalog_posters/poster_catalog.csv").open(encoding="utf-8-sig") as f:
        catalog = list(csv.DictReader(f))
    library = {}
    for category, (terms, art, layout) in PROFILES.items():
        samples = [by_name[r["file"].casefold()] for r in catalog
                   if r["type"].split(" (")[0] == category and r["file"] not in HOLDOUT
                   and r["file"].casefold() in by_name]
        if not samples:
            raise ValueError(f"Missing measurements for {category}")
        ratios = [r["type"]["title_to_body_ratio"] for r in samples if r["type"]["title_to_body_ratio"]]
        library[category] = dict(
            keywords=terms.split("|"), art=art, layout=layout, count=len(samples),
            title_ratio=round(median(ratios), 1) if len(ratios) >= 3 else None,
            tones=dict(Counter(r["background"]["tone"] for r in samples)),
            logo_alignment=dict(Counter(r["logo"]["alignment"] for r in samples if r["logo"]["detected"])),
            composition=dict(Counter(r["composition"]["composition_class"] for r in samples)),
        )
    return library


if __name__ == "__main__":
    library = build()
    path = ROOT / "poster_agent/freehand_v3/knowledge.json"
    path.write_text(json.dumps(library, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(len(library), sum(r["count"] for r in library.values()))
