# Experiment Reliability

`agent_evolve.experiment.reliability` provides the controls needed by formal
benchmark runners without changing benchmark repositories.

## Retry boundary

Wrap the provider call once with `ReliableCallExecutor`. It retries only HTTP
`429`, `500`, `502`, `503`, `504`, and `520`, plus connection and read timeout
exceptions. Authentication, invalid-parameter, permission, not-found, and
other permanent errors fail immediately. Retries use bounded exponential
backoff with jitter; provider SDK retries should remain disabled.

Each attempt records a request hash, unique attempt ID, sample ID, error class,
status code, truncated request ID or Cloudflare Ray ID, response summary, and
usage. Failed attempts never become formal results.

## Resuming a run

Use `CheckpointStore` and `ExperimentRunner` with a checkpoint outside any
benchmark checkout:

```python
runner = ExperimentRunner(
    CheckpointStore("results/iclr21/checkpoint.json"),
    ReliableCallExecutor(RetryPolicy(max_retries=3)),
    BudgetPolicy(successful_calls=139),
    "results/iclr21/results.jsonl",
)
```

Completed sample IDs are skipped on restart and result JSONL appends are
idempotent. The default attempt ceiling is `ceil(139 * 1.2) = 167`; it does
not increase the successful-call ceiling. A baseline or prompt-only sample
that is already completed therefore cannot be rerun or overwritten.

## Canary

Run `run_canary` before formal execution with the target model and exact target
prompt. It enforces `max_tokens=640` and performs consecutive requests. The
returned record includes prompt size and per-response usage for the run log.
