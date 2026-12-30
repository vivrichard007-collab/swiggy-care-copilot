# Swiggy Care Co-pilot (prototype)
A support agent for policy Q&A, order tracking, tickets and refund risk. All data is synthetic and the policies are placeholders, not Swiggy's.

## Run
    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python -m unittest        # tests
    python risk.py            # PCA comparison
    python segment.py         # segment scores
    python app.py             # http://127.0.0.1:8000
Optional: set ANTHROPIC_API_KEY to let a small model handle unclear policy questions.

## Problem and stakeholders
| Who | Needs | In the design |
|---|---|---|
| Customer | Quick, correct answers | Policy text quoted as is, asks for the order number, sees own orders only |
| Seller | Fair handling of complaints | `sellers` table; every ticket goes to human review |
| Logistics | Delay and damage signals | delay and distance on `orders` |
| Support staff | Triage | risk score and segments, never shown in chat |
| Business | Low cost | rules, then retrieval, then a small model |

## Files
data.py (database, policies), feature.py (features, PCA), risk.py (logistic regression), segment.py (KMeans), agent.py, app.py + index.html (web view), vision.py (YOLO benchmark), test_agent.py

## Tasks, approaches and results
| Task | Approach | Result |
|---|---|---|
| Database | SQLite: customers, sellers, orders, tickets | Done |
| Feature reduction | PCA on 12 features | **Did not help.** 11 components needed for 95% variance |
| Refund risk | Logistic regression | Test AUC 0.944 with all features; PCA 10: 0.924, 8: 0.911, 5: 0.888, 3: 0.763. PCA dropped |
| Segmentation | KMeans, k=2 to 6 | Silhouette 0.27 to 0.31: weak separation. Dashboard uses k=4 for readability |
| Policy Q&A | Character TF-IDF with refusal threshold | Unit tests pass on a few hand-written questions |
| Tickets | Rules with follow-up question and ownership check | Unit tests pass |
| Token control | LLM only for mid-confidence questions, returns a policy ID, 10 output tokens, per-session budget | Not tested against the live API |
| Damage detection | YOLOv8 n/s/m benchmark script | **Not run.** Needs a labelled dataset |

A first end-to-end check hit a 300 s command limit, probably because the test web server was left running. Rerunning with a timeout worked.

The risk labels come from a rule written in data.py, so the AUC shows the pipeline works, not real-world accuracy.

## YOLO and edge plan
Start with YOLOv8n. Move to s or m only if recall on damaged packages is too low and the latency still fits. On a Jetson Nano, export with TensorRT at half precision and measure on the device; old Nano software may need a matching ultralytics version or container. Nothing here has been measured.

## Not done yet
Real policies and data, login, persistent storage, a pre-trained embedding model for retrieval (would handle paraphrases better), Hindi/Tamil support, a larger evaluation set, trained damage detector.

## Publish to GitHub
    gh repo create swiggy-care-copilot --public --source=. --push
