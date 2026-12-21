# forkserve

An LLM inference server for agents. A session keeps its KV cache between turns, and a session can
**fork**: its children share all the memory up to the fork point, so trying several next actions
does not mean re-reading the prompt for each one.

- [specs/spec.md](specs/spec.md): the original specification
- [docs/design-review.md](docs/design-review.md): corrections made to it before building

Status: under construction.
