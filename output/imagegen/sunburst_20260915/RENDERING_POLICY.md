# Figure rendering policy for this revision

The user explicitly selected `gpt-image-2.5-sunburst` through the already-configured OpenLux provider and requested that artwork not be drawn by scripts.

- All new figure pixels are produced by the requested image model using image-edit requests through the bundled imagegen CLI.
- The `paper-illustration` planning, layout, style and strict visual-review workflow is used, with the user's model choice overriding the skill's Gemini defaults.
- The `paper-figure` defaults for Matplotlib rendering are not used in this revision.
- Local code is limited to API transport, copying/decoding image responses, reading data, checking images, converting existing PDFs to input references, and compiling/rendering the manuscript.
- Statistical redraws must preserve source observations, axes, error bars, labels, and run-set scope. If a candidate changes measured content, it is rejected and corrected through the same image model.
- Conceptual illustrations explicitly separate frozen planning from learning and do not introduce empirical values.
- Original figures and prompts remain available alongside generated candidates. Only accepted outputs are connected to the manuscript.
