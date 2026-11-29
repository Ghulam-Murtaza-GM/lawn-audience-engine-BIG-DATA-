# Plugging in real data

Put two files here (they are git-ignored so no personal data is committed):

* `posts.csv` – required columns: `post_id, brand, platform, campaign, content_type, likes, comments_count, days_since_post`. Optional: `followers, shares, views, product_category, product_price_pkr, post_date, source_url, collection_date, data_provenance, is_synthetic, reuse_permission`.
* `comments_raw.csv` – required columns: `post_id, comment_text`. Optional: `comment_id, language_type`.

Then run `LAWN_DATA_DIR=data/real python run_app.py` (or `LAWN_DATA_DIR=data/real python run_all.py`).
Only collect public data you have permission to use, record the `source_url`, `collection_date` and `reuse_permission` for every row, and keep anything simulated marked `is_synthetic=True`.
If `followers` is missing, a rough estimate is derived from median likes, which weakens the engagement index; supply real follower counts when you can.
