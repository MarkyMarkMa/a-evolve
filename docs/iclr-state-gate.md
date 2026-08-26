# ICLR-20/21 State Gate

`iclr-state-gate` is a fail-closed, read-only preflight for the ICLR-20 smoke and
ICLR-21 formal experiment state machine. It reads both issues, their comment
threads, metadata, attachment inventory, and JSON evidence attachments through
the `multica` CLI.

```bash
python -m agent_evolve.tools.iclr_state_gate --help
python -m agent_evolve.tools.iclr_state_gate
python -m agent_evolve.tools.iclr_state_gate --json
```

The default mode never changes issue state. `--enforce` has one narrowly scoped
action: if ICLR-21 is `todo` or `in_progress` while launch is not allowed, it
runs `multica issue status ICLR-21 backlog --no-start`. It never marks ICLR-20
passed and never starts ICLR-21.

Exit codes:

- `0`: all evidence gates pass, the frozen formal budget is complete, and
  ICLR-21 may start.
- `1`: a gate fails, evidence is missing, or ICLR-21 may not start.
- `2`: Multica CLI, permission, network, attachment, JSON, or internal read
  failure prevented a reliable decision.

JSON output includes `overall`, `allow_iclr21_start`, `failure_reasons`, stable
per-check records, `read_at`, and any `enforced_actions`. Missing budget or
evidence fields never receive permissive defaults.

For offline incident reproduction, `--fixture path.json` accepts an object with
`iclr20` and `iclr21` sections, each containing `issue`, `comments`, and an
`attachments` mapping from filename to parsed JSON content.
