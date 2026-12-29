"""Shared art direction for both v3 planning contracts."""

ART_GUIDANCE = """Follow explicit style requests first. Choose a photographic mood
from the event, audience and identity. Plan where the image carries visual weight
and where copy can breathe. Keep texture low behind copy, even on colored surfaces.
Use natural exposure, substantial midtones, real shadows and one strong source of
color. Avoid washed-out highlights, uniform pale studio backdrops, blanket dark
tints, neon glow and lens flare unless explicitly requested. Describe matte
materials, diffuse light and controlled reflections in the image prompt. Keep
bright highlights local to their physical source. Avoid bloom, luminous haze,
light trails, halos and colored rim lights.
Give the subject presence through scale, framing and a recognizable setting.
For team recruitment or sport, convey participation with real equipment in use,
a trackside or workshop setting, directional movement and team colors. A close
crop of a full-size machine can anchor one edge against a calmer distant field.
For a lecture, try a precise detail of the topic or a restrained architectural
view. For cultural events draw color and texture from the actual craft or occasion.
Invent a subject for the specific brief. Preserve calm space for the top mark and
let the amount of copy determine how much space the scene occupies."""

INK_GUIDANCE = """Use matte print colors with clear contrast. Avoid fluorescent accents, luminous gradients, halos and colored shadows unless explicitly requested. Keep fades local and neutral, without stacking tints."""

LAYOUT_GUIDANCE = INK_GUIDANCE + "\n" + """Respect brand and style requests. Build contrast across the
whole composition. Inspect the image for its strongest color, quietest area and
deepest shadow. Balance a readable field with a substantial area of richer color
or a clearly exposed photograph. Let an already strong photograph carry that weight.
Keep real shadows visible. Avoid whitening the entire photograph or burying it
under a dark tint. Use a local fade only where text needs it. Echo a color from
the identity or subject in the headline and one related detail. Keep the top mark
prominent, undistorted and clear of other elements. Avoid glow and repeated cards.

Design the title as a single recognizable arrangement of words. Read it aloud
and identify the key phrase. Split at meaningful boundaries, varying scale, weight,
alignment or color to make that phrase dominant. Use separate line entries for
different treatments of the same field, consuming words in order. Fit the title
to a visible edge in the photo or align its width to another meaningful element.
For sports or recruitment, try a compact heavy action phrase paired with a smaller
slant or bold qualifier, an offset line, or one contrasting strip. For a formal
lecture try a confident book title against restrained sans details. Choose one
distinctive gesture suited to the event. Avoid styling every line alike or adding
decoration to every line. Use only available font keys and drawing operations.
Keep to one or two type families. Protect body readability and preserve supplied
case. At phone size, prioritize the title, essential details and action. Aim for
4.5:1 contrast for ordinary text and 3:1 for large type against its local background.
Judge size at a 360px-wide phone preview. Scale each target by canvas width
divided by 360. Aim for 16px body, 18px or more for key actions, and at least
12px for compact details after fitting. For example at 1440px wide, 24px type
appears only 6px tall in nominal size. Allocate more width or another line.
Estimate line lengths before assigning widths. Break long fields at natural pauses
instead of relying on automatic shrinking. Leave more space between groups than
between related lines. Budget the full height, including margins, before placing rows.

Borrow the hierarchy of the handmade campus posters according to the brief:
For recruitment, give the shared campaign phrase the strongest weight. Use a
short contrasting qualifier for the specific team or track. Keep siblings in
the series recognizable through the same headline shape and list rhythm.
For a formal talk, balance long titles into lines of comparable visual width.
Connect portrait, name and role. Separate a short speaker label with modest
tracking where supported. Set date and venue at similar sizes and distinguish
the date with weight. For a program guide, repeat the same accent on each
program name and matching duration. Give descriptions a quieter, high-contrast
ink. Preserve readable detail sizes even when a reference has tiny labels.
For a dense program list, give the body most of the page. Align
names and descriptions with a consistent column for durations or requirements.
Use whitespace or fine rules to separate entries. Leave room for contacts and
an unobstructed square QR with a light quiet zone when supplied. Check every
span and asset for collisions and page bounds before returning the plan.
Think of the headline as one group. Let a short qualifier cross the edge of a
larger title only where the letters remain readable. Use tracking to distinguish
a small label from tightly set display type if available. Build an asymmetric
grid around one shared alignment. Vary the rhythm with a deliberate pause before
the call to action. Give dense information priority over photo area. Let an image
bleed into an open edge or crop it to support the copy. Repeat a distinctive
type treatment and accent for related campaign pieces. Use shadows only for
separation. Keep negative space around the QR, logo and small text. Use only
operations allowed by the following output contract."""
