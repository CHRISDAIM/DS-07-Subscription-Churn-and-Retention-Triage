# Subscription Churn & Retention Triage

Prioritize a small retention outreach queue using a risk estimate available on the scoring day.

**Status:** Reproducible portfolio demonstration with measured benchmark results; not a production system.

## What the evaluation showed

The selected score reached **0.762 average precision** vs **0.721** for recency and **0.642** for historical prevalence. At 20% capacity, it flagged 365 inactive customers versus 338 for recency (both queues have 459 slots); at 5% capacity, recency did better (92 vs 88). Use the actual contact cap rather than the headline metric.


[Verified evaluation output](outputs/report.json) · [Interactive decision dashboard](site/index.html)

Compare capture of potentially inactive customers at the same outreach capacity. The queue does not estimate who will respond; randomized messaging, marginal costs and opt-out rules are needed before acting.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python churn.py
python -m pytest -q
python refresh_dashboard.py
python -m http.server 8000 --directory site
```

Open http://localhost:8000. The first pipeline run downloads original data to an ignored local cache. Set `PORTFOLIO_DATA_DIR` to reuse a local source cache. The output records the archive hash and ingestion URL; data files and customer identifiers are not published. To deploy the report container, run `docker build -t ds-07 .` and `docker run --rm -p 127.0.0.1:8000:8000 ds-07`.

## Source and benchmark

- [Original data publisher and terms](https://archive.ics.uci.edu/dataset/352/online+retail). Data are independently governed by the publisher's terms; no raw source data are redistributed here.
- Train on four monthly snapshots, select logistic versus histogram boosting on August 2011 average precision, and lock September 2011 for testing. Ongoing customers can recur across snapshots: this is a known-base forecast, not a new-customer holdout. Compare with recency and historical prevalence; examine probability calibration and precision/recall as outreach capacity changes.

## Limits and monitoring

Retail transaction logs have no subscription or cancellation state. The outcome is 30-day inactivity among customers seen in the prior 120 days. This must not be presented as measured subscription churn.

- past-window missingness and new-country rate
- weekly cohort inactivity recalibration once labels mature
- lagged top-decile precision; hold campaign rollout until independent randomized lift test
