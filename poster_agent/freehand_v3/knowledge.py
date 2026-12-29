"""Optional local design observations. No source files needed at runtime."""
import json
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def library():
    return json.loads(Path(__file__).with_suffix(".json").read_bytes())


def category(data):
    best, score = "event", (0, 0, 0)
    for key, value in data["fields"].items():
        words = " " + re.sub(r"[\W_]+", " ", str(value).casefold()) + " "
        for name, profile in library().items():
            for term in profile["keywords"]:
                if f" {term} " in words:
                    rank = (key in {"title", "event", "event_title"},
                            name not in {"event", "notice", "invitation"}, len(term))
                    if rank > score:
                        best, score = name, rank
    return best


def guide(data, art, layout):
    name = category(data)
    profile = library()[name]
    intro = f"\nOptional ideas from {profile['count']} local {name} designs. Adapt to the brief.\n"
    notes = [profile["layout"]]
    if profile["title_ratio"]:
        notes.append(f"Typical title lettering was about {profile['title_ratio']} times body height.")
    tone = max(profile["tones"], key=profile["tones"].get)
    palette = f"{profile['tones'][tone]} of {profile['count']} backgrounds were {tone}."
    notes.extend([palette, "Give the top logo clear space against a quiet part of the image."])
    return art + intro + profile["art"] + " " + palette, layout + intro + " ".join(notes)
