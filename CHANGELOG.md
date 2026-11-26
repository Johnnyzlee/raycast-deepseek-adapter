# Changelog

## Unreleased — 2026-11-26

- Preserve native tool, file and web context when Raycast reformats Markdown links, tool introductions or empty function arguments.
- Keep existing history checkpoints readable and scope pending-call recovery to the account, transcript and exact calls.
- Return complete SSE error envelopes and a terminal `[DONE]` marker so clients can display the actual failure.
- Clarify that a completed OCR response does not guarantee complete text recognition; PDF OCR omissions remain an upstream limitation.
- Add nine offline regression checks and a manual live suite with synthetic fixtures; document 17 successful scenarios and one PDF OCR accuracy failure.

## 0.1.0 — 2026-11-19

- Merge Raycast client functions with DeepSeek native web tools.
- Add official document upload, local-image Vision, standalone OCR, and native context restoration.
- Keep native search in the main conversation; remove experimental web-wrapper conversations after live validation.
- Add Chinese and English documentation, a public provider example, private local settings, and an MIT license.
- Add installation dry runs, managed restarts, configuration-preservation tests, and offline CI tests.
