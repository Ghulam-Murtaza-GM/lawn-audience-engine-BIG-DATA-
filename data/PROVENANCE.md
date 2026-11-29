# Data provenance

| Item | Value |
|---|---|
| Files | `data/synthetic/posts.csv` (Table A, 3,000 posts), `data/synthetic/comments_raw.csv` (Table B, ~60,000 comments) |
| Origin | **Simulated.** Created by `src/lawnlab/generate_data.py` (seed 42). No real brand, customer or account is involved. |
| Real vs simulated | Every post row carries `is_synthetic=True`, `data_provenance`, `source_url` (`synthetic://…`), `collection_date` and `reuse_permission`. Real data would go in `data/real/` and be marked `is_synthetic=False`. |
| Ground-truth columns | `gen_anomaly` (posts) and `gen_topic / gen_sentiment / gen_intent / gen_language` (comments) record what the simulator planted. The analysis never reads them; only the accuracy check does. |
| Planted effects | Influencer posts and Eid content get a lift, plain product photos a penalty; delivery complaints are raised in the Eid Collection and 11.11 campaigns; 90 anomalous posts (18 each of viral, comment spike, delivery spike, price spike, stock-out spike). |
| Missing values | Shares are blank for ~90% of Instagram posts and views are blank for non-video posts, as on the real platforms. |
| Comment language mix | English 40%, Roman Urdu 45%, Urdu script 15% (simulator setting, not a measurement of Pakistani audiences). |
| Limits | Findings on this data show the pipeline works; they say nothing about any real audience. Accuracy figures are optimistic because the classifier rules were written while looking at the simulator's phrasing. |
