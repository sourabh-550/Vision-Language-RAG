# ViDoRe V3, English questions

Model `jinaai/jina-embeddings-v4`; lowest cosine to our API vectors 0.9996.

## computer_science: 215 questions, 1360 pages

| method | ndcg@10 | ndcg@5 | recall@5 | hit@3 |
|---|---|---|---|---|
| bm25 | 0.634 | 0.612 | 0.540 | 0.893 |
| v4 single | 0.692 | 0.660 | 0.572 | 0.902 |
| v4 + maxsim | 0.750 | 0.729 | 0.644 | 0.963 |

nDCG@10 by what the answer is in (a question can count in more than one row):

| content | n | bm25 | v4 single | v4 + maxsim |
|---|---|---|---|---|
| Chart | 10 | 0.531 | 0.520 | 0.638 |
| Infographic | 47 | 0.593 | 0.663 | 0.736 |
| Other | 12 | 0.636 | 0.740 | 0.751 |
| Table | 77 | 0.596 | 0.697 | 0.726 |
| Text | 209 | 0.628 | 0.694 | 0.752 |

- v4 + maxsim minus bm25: +0.081 to +0.151
- v4 + maxsim minus v4 single: +0.036 to +0.081
