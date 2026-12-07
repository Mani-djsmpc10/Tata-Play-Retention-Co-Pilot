# Tata Play Subscriber Retention & Support Copilot

## Overview
This repository implements the four-part Tata Play Subscriber Retention & Support Copilot capstone using the assignment-provided deterministic synthetic data generator and offline mock LLM. All records, policies, tickets and prices are fictional; this is not real Tata Play data or an official Tata Play service. The workflow audits and cleans source exports, stores them in SQLite, predicts April 2026 churn, segments subscribers, estimates next-cycle spend, classifies and extracts support tickets, retrieves policy text, and creates validated retention briefs.

**Supplied source files:** `generate_data.py` and `mock_llm.py` are copied verbatim from the assignment brief. The project uses the offline mock; no API key or paid service is needed. The optional live endpoint switch is documented in Part D.

## Reproduce
Use Python 3.11 or 3.12 and a working internet connection for package installation and (when Chroma is installed) its first ONNX model download. From the repository root run these commands in order:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python run_all.py
```

`generate_data.py` must print exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5` as its final line. `run_all.py` executes Parts A–D in order and regenerates the committed CSV, JSON, JSONL, SQLite and model outputs. The checked-in environment used pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0 and Pydantic 2.13.5. Python/OS/library differences can affect estimator results slightly.

## Part A
### Raw audit
- Subscribers raw shape: **2,415 × 17**; recharges raw shape: **13,055 × 6**.
- Subscribers: 15 exact duplicate rows; 2,400 distinct IDs; 99 blank ages; 6 ages outside 10–100; 116 blank payment modes; 22 raw city spellings; 6 raw auto-renew spellings; 516 blank next-cycle recharge values.
- Recharges: 60 exact duplicate rows; 12,995 distinct recharge IDs; 366 non-numeric amount values; 6 raw status spellings; 10 rows for unknown subscriber IDs.

**Subscribers column audit (dtype; missing count; missing %):**
| Column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| `subscriber_id` | object | 0 | 0.000% |
| `city` | object | 0 | 0.000% |
| `plan_id` | object | 0 | 0.000% |
| `tenure_months` | int64 | 0 | 0.000% |
| `age` | float64 | 99 | 4.099% |
| `payment_mode` | object | 116 | 4.803% |
| `auto_renew` | object | 0 | 0.000% |
| `add_on_count` | int64 | 0 | 0.000% |
| `monthly_recharge_inr` | int64 | 0 | 0.000% |
| `hours_watched_per_week` | float64 | 0 | 0.000% |
| `hd_hours_per_week` | float64 | 0 | 0.000% |
| `sports_hours_per_week` | float64 | 0 | 0.000% |
| `channels_watched` | int64 | 0 | 0.000% |
| `support_calls_90d` | int64 | 0 | 0.000% |
| `closure_request_logged` | object | 0 | 0.000% |
| `next_cycle_recharge_inr` | float64 | 516 | 21.366% |
| `churned` | int64 | 0 | 0.000% |

**Recharges column audit (dtype; missing count; missing %):**
| Column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| `recharge_id` | object | 0 | 0.000% |
| `subscriber_id` | object | 0 | 0.000% |
| `recharge_date` | object | 0 | 0.000% |
| `amount_inr` | object | 0 | 0.000% |
| `status` | object | 0 | 0.000% |
| `channel` | object | 0 | 0.000% |

### Cleaning and database
- Exact subscriber duplicates removed: 15; cleaned subscriber rows: **2,400**. City names trimmed, lower-cased and mapped to the seven canonical values. Auto-renew variants mapped to Yes/No. Ages outside 10–100 converted to missing. No missing values were imputed in Part A; imputation is fitted only inside the Part B training pipeline.
- Clean city counts: Mumbai 524; Delhi 436; Chennai 391; Bengaluru 386; Hyderabad 262; Pune 245; Kolkata 156.
- Auto-renew counts: No 1355; Yes 1045. Clean missing age: 104; clean missing payment mode: 114.
- Churn labels: 514 / 2,400 (**21.42%**).
- Recharge duplicates removed: 60; orphan recharge rows removed: 10; clean recharge rows: **12,985**. 364 non-numeric amounts were rebuilt from that subscriber's monthly recharge amount. Status values lower-cased; recharge dates parsed as ISO dates.
- Clean status counts: success 11,442; failed 1,422; pending 121. Successful recharge amount total: **INR 6,457,573**.
- Outputs: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db` with `subscribers`, `recharges`, `plans` tables.

### SQL query results
**Q1 — successful revenue by plan:**
| Plan | Revenue (INR) | Average recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |
The Premium row was independently confirmed using a pandas groupby over successful recharges.

**Q2 — never successfully recharged:** 76 subscribers; 68 have tenure 0. An INNER JOIN would remove subscribers with no successful-recharge row before the filter is applied. The LEFT JOIN retains those subscriber rows and `IS NULL` identifies them.

**Q3 — city ranking:** RANK() = 1 counts: Bengaluru 10; Chennai 10; Delhi 5; Hyderabad 5; Kolkata 2; Mumbai 6; Pune 4. `ROW_NUMBER() = 1` returns exactly one row per city.
| Kolkata subscriber | Successful total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |
Use ROW_NUMBER() for one top spender per city because it breaks ties into one unique first row; RANK() and DENSE_RANK() can return multiple first-place rows when totals tie.

**Q4 — TP00010 running total:**
| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

## Part B
### Problem framing
| Question | Answer |
|---|---|
| Decision | Which subscribers should receive a proactive retention offer before the April 2026 churn window? |
| Actor/action | Retention desk reviews risk-ranked accounts and contacts high-risk subscribers with policy-approved offers. |
| Target | `churned` |
| Target type | Binary category (0 = stays, 1 = churns). |
| Cost of errors | False negative: INR 1,200 lost revenue; false positive: INR 300 needless offer. |
Class balance: 514 / 2400 churners (21.42%).

### Feature construction, split and leakage
The model table adds `n_success_6m`, `n_failed_6m` and `recency_days` from recharge rows through 2026-03-31. There are 76 missing recency values; subscribers with no recharge rows receive zero for both count features.
| Set | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1440 | 308 | Fit preprocessing and model parameters |
| Validation | 480 | 103 | Compare models and choose the cost threshold |
| Test | 480 | 103 | One final evaluation after all choices are frozen |
The 20% test split was held out first (`random_state=42`); the remaining 80% was split 75/25 into train/validation with stratification and `random_state=42`. The test set was not used for imputation, scaling, encoding, grid search, model choice or threshold tuning.

The leakage columns are `closure_request_logged` and `next_cycle_recharge_inr`: both are known only during/after the label window, not at prediction time.
| Experiment | Validation accuracy | Churn F1 |
|---|---:|---:|
| With Leakage | 0.983 | 0.961 |
| Without Leakage | 0.823 | 0.514 |
The leaky model sees information recorded while or after the customer leaves, so its score is not achievable when a retention decision is made. It would fail on future customers because those columns do not yet exist at prediction time.

### Preprocessing, baseline and model comparison
The fitted training-only `ColumnTransformer` creates 31 columns. Median age learned: 38.0; scaler training mean for tenure: 22.65 months; full-data mean: 22.46. They differ because the scaler is fitted only on the training split. Numeric features use median imputation and standardisation; categorical features use most-frequent imputation and one-hot encoding. A transformed-matrix assertion confirms no missing values remain.
Majority baseline: accuracy 0.785, churn F1 0.000. Logistic regression validation: accuracy 0.833, precision 0.646, recall 0.495, F1 0.560. Decision tree train accuracy 1.000, validation F1 0.459; random forest train accuracy 1.000, validation F1 0.514.
| Tree max_depth | Train accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |
The widening training/validation gap indicates overfitting: a deep greedy tree learns sample-specific patterns that do not generalise.

### Cross-validation and cost threshold
Both GridSearchCV runs used StratifiedKFold(5, shuffle=True, random_state=42). The random-forest search has 45 parameter combinations and 225 fits (45 × 5).
| Model | Best parameters | Mean CV F1 | CV std |
|---|---|---:|---:|
| Logistic | `{'model__C': 100}` | 0.507 | 0.035 |
| Random Forest | `{'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}` | 0.439 | 0.061 |
Logistic regression is more consistent across folds because its CV F1 standard deviation is lower; fold stability matters because a retention workflow should not depend heavily on which training subset happened to be sampled.

| Model | Cheapest validation threshold | Validation cost (INR) |
|---|---:|---:|
| Logistic | 0.20 | 56,400 |
| Random Forest | 0.30 | 53,100 |
Selected model: **random_forest**, chosen using validation cost (not test performance). Test confusion counts: TN 310, FP 67, FN 29, TP 74; precision 0.525, recall 0.718, F1 0.607, cost INR 54,900. No-action cost: INR 123,600; offer-everyone cost: INR 113,100. Selected test cost is 44.4% of no-action cost and passes the assignment bars (cost ≤ INR 74,160, recall ≥ 0.55, F1 ≥ 0.50).
The random forest was selected because its validation cost (INR 53,100) is lower than logistic regression (INR 56,400), and the cost threshold was chosen on validation only. Logistic regression is easier to explain with signed coefficients, while the forest captures non-linear interactions and provides stronger validation cost here. The selected model meets the test recall and F1 bars while reducing the estimated error cost substantially versus no action.

### Explainability and persisted model
| Random-forest feature | Importance |
|---|---:|
| `num__support_calls_90d` | 0.196 |
| `num__recency_days` | 0.091 |
| `num__tenure_months` | 0.082 |
| `num__n_success_6m` | 0.079 |
| `num__hd_hours_per_week` | 0.067 |
Logistic-regression coefficient signs: `support_calls_90d` positive (+1.075; more calls increase estimated risk), `tenure_months` negative (−0.511; longer tenure lowers estimated risk), and `n_failed_6m` positive (+0.211; failed recharges increase risk). The selected pipeline is saved to `outputs/churn_model.joblib`, reloaded, and its test predictions are asserted identical. `outputs/test_scores.csv` contains 480 rows with `subscriber_id`, `churn_probability`, `churned`.

## Part C
### K-means selection and profiles
| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |
K=4 was selected from the allowed K values: it provides interpretable low-engagement, family, premium and at-risk groups while following the elbow. K=8 has lower inertia because more centroids always reduce within-cluster squared distance; K=2 has the highest silhouette here because two broad groups are relatively well separated. Neither metric alone chooses a useful business segmentation: the final choice balances the elbow, separation and actionability.
| Segment ID | Business name | Size | Mean tenure | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Value Viewers | 593 | 23.6 | 7.1 | 301.33 | 22.4% | Value-plan education and affordable packs |
| 1 | Engaged Families | 543 | 34.2 | 22.2 | 559.73 | 13.4% | Family/HD pack recommendations |
| 2 | Premium Loyalists | 480 | 34.2 | 33.6 | 942.32 | 10.6% | Protect loyalty; offer relevant add-ons |
| 3 | At-Risk Subscribers | 784 | 6.3 | 14.9 | 513.51 | 32.8% | Proactive service check and retention contact |
Cluster numbers are arbitrary labels, not an ordinal ranking. Premium is the segment with the highest mean recharge; At-Risk is the segment with the highest churn rate.
New subscriber example (tenure 4 months, 15 hours/week, INR 520 monthly recharge): standardised feature vector was compared by Euclidean distance with each centroid. Distances by cluster ID 0–3: 1.708, 2.094, 3.117, 0.153; nearest is segment 3 (At-Risk Subscribers) and `kmeans.predict` agrees with the hand calculation.

### Collinearity and spend model
| Feature pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

Correlation matrix:

| | Hours | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Hours | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |
Spend-model split: 1508 train and 378 test rows (non-churners only). Target: `next_cycle_recharge_inr`; features: monthly recharge, tenure, viewing hours, HD hours, sports hours, channels and support calls.
| Model | Best alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear | — | 0.994 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941145214761355 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941211630059918 | 0.993 | 20.11 | 24.65 |
Lasso coefficients exactly zero: tenure_months, hours_watched_per_week, channels_watched. With correlated inputs, Lasso may keep one representative and shrink another redundant predictor to zero; this is a selection effect, not proof the removed feature has no business relationship.
Stability experiment (five 80% subsamples; population standard deviation, ddof=0) for standardised `hours_watched_per_week` coefficient: LinearRegression 1.945; Ridge(alpha=30) 0.896. Ridge's smaller spread shows regularisation stabilises coefficients when predictors are correlated.

### Revenue at risk
For the 480 Part B test subscribers, the best Ridge spend model predicts next-cycle recharge and revenue at risk is churn probability × predicted next recharge. The top-15 list sums to **INR 8,716.53**; **12 of 15** actually churned. This list uses test subscribers whose outcomes are already known, so it illustrates the calculation and is not a forward-looking evaluation. Outputs: `outputs/segments.csv` (2,400 rows) and `outputs/retention_priority.csv` (15 rows).

## Part D
### LLM client
`llm_client.py` sends model `openai/gpt-4o-mini`, messages, temperature and max_tokens, adds Authorization and Content-Type headers, returns content on HTTP 200, raises on 400/401/404, retries 429 at most three times with 0.05 × 2ⁿ seconds, and surfaces the returned content when finish_reason is `length`. Default is `mock_llm.post`; setting `LLM_MODE=live`, `LLM_URL` and `LLM_API_KEY` selects the optional `requests.post` path. No key is stored in this repository.
Demonstrations: missing Authorization → HTTP 401; wrong URL → HTTP 404; max_tokens=3 → finish_reason `length`. The model is stateless: asking alone returns “I do not know your name.”; including the earlier “My name is Asha.” turn returns “Your name is Asha.”. After reset, 30 calls caused 3 recoverable 429 responses and 33 total POST calls.

### Prompt design and ticket classification
| Prompt | Valid labels | Correct | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|
| Weak | 0 / 146 | 0 | 0.00% | 18 |
| Zero Shot | 146 / 146 | 123 | 84.25% | 18 |
| Few Shot | 146 / 146 | 142 | 97.26% | 18 |
The four remaining few-shot errors all contain two competing intents. A production classifier should support multi-intent labels or an explicit primary-intent/secondary-intent schema, and ambiguous cases should be routed for human review. Chain-of-thought is useful when a task requires multi-step evidence synthesis and the extra tokens improve correctness; it is unnecessary for this small fixed-label classification task where concise examples and label constraints work well.

| Ticket | Ticket text | True label | Few-shot output |
|---|---|---|---|
| T0041 | Last recharge succeeded; wants Premium plan | plan_change | billing |
| T0094 | Wants cancellation because picture freezes | cancellation | signal |
| T0110 | Does not want cancellation; no signal | signal | cancellation |
| T0136 | Does not want cancellation; no signal; asks for help | signal | cancellation |

Prompt formats used: weak = `TICKET CLASSIFIER. Classify the ticket.`; strong zero-shot adds the classifier role, four allowed labels, “respond with only the label” and “do not create new labels”; few-shot adds the 13 labelled `Ticket: ...` / `Label: ...` examples from `few_shot_examples.csv`.

### Validated ticket extraction
Pydantic `TicketRecord` fields: optional subscriber ID, category Literal(billing, signal, plan_change, cancellation, other), urgency integer 1–5 and boolean wants_refund. Pydantic converts string urgency `"3"` to integer 3; urgency 9 raises `less_than_equal` on field `urgency`; category `refund` raises `literal_error` on field `category`. Extraction outcomes: 118 valid first attempt, 28 valid after one retry, 4 manual_review. First-attempt failures: 32 total — 16 invalid JSON (12 chatty wrapper responses and 4 unreadable `...` tickets) and 16 schema failures (6 urgency=7, 10 invalid category). Rate-limited responses recovered: 23; among valid records, 31 have wants_refund=true and 75 have null subscriber_id.
A production workflow should queue `manual_review` tickets for a trained support agent, preserve the raw ticket and failed response for audit, and never invent missing structured values.

### Retrieval-augmented policy assistant
Character chunking uses size 400, overlap 60 and stride 340, producing 13 chunks: cancellation 2, plan_change 3, recharge_and_refund 3, retention_offers 3, technical_support 2.
Retrieval implementation used for the committed outputs: **TF-IDF local fallback**. The code automatically uses Chroma with ONNXMiniLM_L6_V2 and cosine distance when Chroma is installed; the execution environment used to build these committed outputs did not have Chroma installed, so the saved retrieval scores are from the local lexical fallback, not embedding cosine similarities. The Chroma branch is included but was not executed in this build environment.
On the committed fallback run: top-3 file hits 12/12; top-1 file correct 12/12; answerable top-1 score range 0.350–0.485 (mean 0.425); unanswerable top-1 scores 0.260, 0.260, 0.300, 0.305; keyword baseline 9/12. Grounded expected facts present 12/12; unanswerable fallbacks 4/4; ungrounded prompt distinct answers 1 (same confident invented answer for all questions).
The rejection threshold used in the run is 0.328. Its separation is thin: the closest answerable and unanswerable scores are close, so a different embedding implementation can move borderline questions. Meaning-based retrieval can match paraphrases that share few literal words, while keyword matching misses those paraphrases; keyword matching can also over-rank a shared word such as “discount” without understanding the missing student-specific condition. The question “Does the company offer a student discount?” is the closest unanswerable item because it overlaps with the retention-offer policy’s discount language but the policy has no student eligibility rule.
With size 200 / overlap 30: 25 chunks; correct facts appeared in top 3 for 10/12; grounded answers contained the expected fact for 7/12. Smaller chunks can split a rule from its condition or qualification, leaving the answer context incomplete.

### Retention copilot
All 15 of 15 briefs passed Pydantic validation and the subscriber/risk-band/policy-source consistency checks. Risk-band counts: High 14, Medium 1.
Distinct recommended-action counts:
- Offer an auto-renew setup call and a 7 day grace extension.: 4
- Offer a loyalty discount of 15 percent on the next three recharges.: 4
- Offer a free add-on pack for 2 months.: 6
- No retention offer applies; keep monitoring the account.: 1
| Rule | Result |
|---|---|
| High risk and ≥3 failed recharges | Auto-renew setup call and 7-day grace extension |
| Otherwise High risk and tenure ≥12 months | 15% loyalty discount on next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |
Every generated brief uses `retention_offers_policy.txt` as its policy source. `copilot.py` queries tenure and failed-recharge counts from SQLite, recomputes the shared feature row, checks its saved-model score against the priority-list probability to four decimals, then validates the mock JSON and consistency fields.

## Limitations and Next Steps
1. All subscribers, recharges, tickets and policies are synthetic and cannot establish real-world Tata Play performance.
2. The churn label comes from one observation window and one following month; temporal drift and repeat monthly validation are not measured.
3. The supplied mock LLM is deterministic and rule-based, not a real generative model; live mode is optional and was not called or evaluated.
4. The committed RAG outputs were generated with the TF-IDF lexical fallback because Chroma was unavailable in the build environment. The Chroma ONNX cosine path is included but must be executed in an environment where its dependencies and model download are available before claiming embedding-based results.
5. The rejection margin between answerable and unanswerable policy questions is narrow; borderline questions need human review and a larger evaluation set.
6. The revenue-at-risk priority list is calculated on held-out test subscribers whose churn outcomes are already known; it demonstrates integration, not prospective business impact.
7. The retention action rules are deterministic policy demonstrations; offers should be approved by policy owners and tested for eligibility, fairness and operational capacity before production use.

### Output inventory
- Part A: `data/clean/*.csv`, `data/tataplay.db`, `outputs/part_a_audit.json`, `sql/queries.sql`.
- Part B: `outputs/churn_model.joblib`, `outputs/test_scores.csv`, `outputs/part_b_report.json`.
- Part C: `outputs/segments.csv`, `outputs/retention_priority.csv`, `outputs/spend_ridge.joblib`, `outputs/segment_profile.csv`, `outputs/part_c_report.json`.
- Part D: `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl`, `outputs/part_d_report.json`, `outputs/llm_demos.json`.

All required deliverables are text, code, CSV, JSON/JSONL, SQLite and model files; no slide deck, PDF, screenshots, video or audio is part of this repository.
