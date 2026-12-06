# LessIsWise Passages request flow

```mermaid
flowchart TD
    UI["Web demo"] -->|"POST /api/clean"| API["FastAPI"]
    EXT["External pipeline"] -->|"POST /v1/prune"| API
    API --> PLAN
    PY["Python caller"] --> PLAN

    PLAN["Shared pruner<br/>Segment sentences or paragraphs + atomic fenced blocks<br/>Apply protected ranges &amp; two-stage / auto windowing"]

    PLAN -->|Perplexity Cloud| PPLX["Perplexity Decisions<br/>Inline-marked &lt;sN&gt; windows (concurrent async)"]
    PLAN -->|OpenAI| CLOUD["OpenAI<br/>Input sent to the API"]
    PLAN -->|Flash| FLASH["Local Flash GPU worker<br/>Sequential inline-marked &lt;sN&gt; windows"]

    CLOUD -->|"No goal/budget/granularity/thorough"| RESP["Luna Responses<br/>One request with numbered spans"]
    CLOUD -->|"Goal, budget, granularity, threshold, or thorough"| DEC["Luna Decisions<br/>Inline-marked &lt;sN&gt; windows (concurrent async)"]

    RESP -->|"Passage IDs &amp; review flag"| CUTS["Apply keep/drop decisions"]
    PPLX -->|"Continuous keep/drop probabilities"| BUDGET["Optional budget ranking<br/>max_output_tokens + safety floor"]
    DEC -->|"Continuous keep/drop probabilities"| BUDGET
    FLASH -->|"Continuous keep/drop probabilities"| BUDGET
    BUDGET --> CUTS

    CUTS --> RENDER["Shared renderer<br/>Honor protections &amp; review guard<br/>Assemble verbatim source slices"]
    RENDER --> OUT["Cleaned text · Unicode source map<br/>Usage · coverage · budget audit"]
```

Each FastAPI service chooses its backend at startup (`flash`, `perplexity`, or `openai`). The Web demo offers all three in its model picker.
