# LessIsWise Passages request flow

```mermaid
flowchart TD
    UI["Web demo"] -->|"POST /api/clean"| API["FastAPI"]
    EXT["External pipeline"] -->|"POST /v1/prune"| API
    API --> PLAN
    PY["Python caller"] --> PLAN

    PLAN["Shared pruner<br/>Split text into sentences and clauses<br/>Apply protected ranges and request limits"]

    PLAN -->|OpenAI| CLOUD["OpenAI<br/>Full input sent to the API"]
    PLAN -->|Flash| FLASH["Local Flash GPU worker<br/>One scoring round with shared document state"]

    CLOUD -->|Regular| RESP["Luna Responses<br/>One request with numbered spans"]
    CLOUD -->|Thorough| DEC["Luna Decisions<br/>Score each span"]

    RESP -->|Passage IDs and review flag| REG["Regular cuts<br/>Keep mixed sentences whole"]
    FLASH -->|Regular| REG
    DEC --> GUARD["Thorough cuts<br/>Check proposed removals for useful information and requests"]
    FLASH -->|Thorough| GUARD

    REG --> RENDER["Shared renderer<br/>Honor review protection and copy retained text from the source"]
    GUARD --> RENDER

    RENDER -->|Thorough with changed, nonempty output| REVIEW["Check wording submitted for review<br/>Restore original if the check fails"]
    RENDER -->|Otherwise| OUT["Cleaned text · source map · usage<br/>Optional decision audit"]
    REVIEW --> OUT
```

Each FastAPI service chooses its backend at startup. The Web demo can offer both in its model picker.
