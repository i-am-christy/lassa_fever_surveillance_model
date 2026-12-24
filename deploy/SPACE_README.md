---
title: Lassa Fever Tweet Surveillance API
emoji: 🦠
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Lassa Fever Tweet Surveillance API

Is a tweet about actual Lassa fever activity (cases, deaths, outbreaks, response), and
which places, organisations and health facilities does it name? A fine-tuned
AfroXLMR-base model, trained on 19,565 labeled tweets (2018–2026).

| Endpoint | Body |
|---|---|
| `GET /health` | |
| `POST /predict` | `{"tweet": "NCDC confirms 12 Lassa fever deaths in Bauchi"}` |
| `POST /predict/batch` | `{"tweets": ["...", "..."]}` (up to 64) |

Interactive docs at `/docs`. Source: the `deploy/` folder of the project repository.
