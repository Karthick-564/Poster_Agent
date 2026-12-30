# Planner regression trial

Baseline 895dc28. Call select(arm, stage, production) at art direction (0),
composition (1) and revision (2). A passes through the current balanced prompt,
B loads the archived Sun Prints system instructions, C uses short prompts.
B uses the current user payloads, renderer and technical checks. This reproduces
the instructions only.

Use independent fresh planner calls with the same content, horizontal logo,
ComfyUI seed and generation settings. Use the production visual review and
compare first versus revised in both orders within each arm. Keep private
inputs, generated artwork and responses local.

One trial yielded a bridge model in both A and B. C required a retry because
styled word counts did not cover the line. Keep the schema explicit in future
tests. The shared horizontal asset controls for logo shape and cannot test
automatic choice between square and horizontal logos.
