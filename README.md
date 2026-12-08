# VAI — Vietnamese AI Research Simulator v0.1.0

Independent educational reconstruction of Viettel AI & NVIDIA (2026), [VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training](https://arxiv.org/abs/2612.05507v1). Not affiliated with the authors. No official weights or datasets.

## Quick start (Node.js 20+, Windows/Linux/macOS)

```sh
npm test
npm run simulate -- 27
npm run studio
```

Open http://127.0.0.1:8080. No npm dependencies, no GPU, no external API. Simulation outputs eight JSON checkpoints and SHA-256 manifest in runs/seed-27/. The browser uses the same core and exports JSON. GitHub Pages can be enabled manually from main/root; local server is sufficient.

## Scope
A bigram CPT experiment and a separate categorical policy for SFT/RLVR/OPD. Actual probability updates and deterministic verifiers on six toy fixtures. MTP uses independent future-offset counts; quantization is simulated int4 rounding. No 120B transformer, real 128K context, teacher API, production inference, speculative decoding or official benchmark replication.

- [Architecture and equations](docs/architecture.md)
- [Paper configuration](configs/paper.json) (reference, not runnable GPU config)
- [Paper-reported results](docs/reference-results.md)
- [Core](src/core.mjs), [CLI](src/cli.mjs), [Studio](index.html), [Tests](test/core.test.mjs)

License: MIT for newly authored simulator code only.
