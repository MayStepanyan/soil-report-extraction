# AI tools and workflow

| Tool | Used for |
|---|---|
| Claude Code (CLI) | Most of the implementation: pipeline, tests, debugging, running and reading evals, annotation pre-fill, the design doc drafts and its figures. |
| Claude.ai | Research: finding public sample lab reports, helping formalize the design I chose. |
| Claude.ai, ChatGPT, the Gemini app | Second opinions on design choices. |

## Examples of usage

- **I decide the design, the agent implements** I did the high level design with each component - e.g. ingestion, classifier, the flow of extraction (extraction, then localization and reread). The agent helped with low-level implementation details and the code
- **Annotation of downloaded examples** - Since the core of the extraction service are LLM's, I've run the sample set through Claude CLI in a multi-agent setup (extractors + reviewer) to get pseudoannotations of the downloaded examples. I used another model (Opus 5.5) so the annotator and the LLM under the service don't match and the eval results are more trustworthy.
- **Synthetic data generation** - I have a private package to generate synthetic examples based on layout, locations and fillable value types, and the AI tools helped me with create said layouts via xml/html to fill.
