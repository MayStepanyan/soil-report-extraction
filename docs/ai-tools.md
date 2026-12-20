# AI tools and workflow

| Tool | Used for |
|---|---|
| Claude Code (CLI) | Most of the implementation: pipeline, tests, debugging, running and reading evals, annotation pre-fill, the design doc drafts and its figures. |
| Claude.ai | Research: finding public sample lab reports, helping formalize the design I chose. |
| Claude.ai, ChatGPT, the Gemini app | Second opinions on design choices. |

## Examples of usage

- **I decide the design, the agent implements.** I designed each component: ingestion, the classifier and the extraction flow (read, then locate and re-read). The agent helped with low-level details and the code.
- **Annotation of the public reports.** I ran them through Claude Code in a multi-agent setup (extractors and a reviewer) to get pseudo-labels. The annotator is a different model (Opus 5.5) from the one under evaluation (Haiku 5.5), so the two don't share the same blind spots. The labels were not reviewed by hand, so scores on these 5 reports are approximate.
- **Synthetic data.** I have a private package that generates synthetic reports from a layout, value locations and value types. The AI tools helped me write those layouts in XML/HTML.
