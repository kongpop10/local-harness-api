---
name: local-verified-solver
description: Delegate high-stakes math/physics derivations, strict multi-constraint formatting/JSON outputs, or citation-grounded research questions to local-harness-api via the verify_solve MCP tool.
---

# When to Call `verify_solve`

Keep your normal coding/file-editing loop fast using your primary tools (`read_file`, `edit_file`, `bash`, etc.). Call the `verify_solve` MCP tool whenever a sub-task is prone to silent mental errors or hallucination:

1. **Multi-step math, ODEs, linear algebra, unit conversions, or numerical checks** — `verify_solve` runs SymPy/NumPy/SciPy/Pint inside an isolated `bwrap` sandbox and verifies outputs deterministically.
2. **Strict formatting or schema constraints** — exact word/line/paragraph limits, forbidden words, strict JSON schemas, or dense multi-rule templates.
3. **Literature or paper citations** — verifies real DOIs / arXiv / Semantic Scholar / Crossref records and abstains instead of fabricating papers.

## MCP Server Config (Claude Code / OpenCode / Cline / Codex / Cursor)

```json
{
  "mcpServers": {
    "local-harness": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/local-harness-api", "python", "-m", "harness.mcp_bridge"],
      "env": {
        "HARNESS_BASE_URL": "http://127.0.0.1:8092/v1"
      }
    }
  }
}
```
