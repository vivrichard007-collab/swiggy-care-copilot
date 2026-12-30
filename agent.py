"""Tiered agent: rules first, TF-IDF retrieval second, small LLM only for unclear policy questions."""
import json, os, re, urllib.request
from sklearn.feature_extraction.text import TfidfVectorizer
import data, feature, risk

REFUSE = "I can help with order tracking, damaged or missing items, lateness, cancellations and refunds. Could you say which of these you mean?"
TOKEN_BUDGET = 2000  # per session

class Agent:
    def __init__(self, db):
        self.db, self.sessions = db, {}
        self.keys = list(data.POLICIES)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), stop_words=None)
        self.docs = self.vec.fit_transform([f"{k} {v}" for k, v in data.POLICIES.items()])
        X, y, ids = feature.load(db)
        self.model, self.auc = risk.train(X, y)
        self.risk = dict(zip(ids.tolist(), self.model.predict_proba(X)[:, 1].tolist()))

    def reply(self, customer, text):
        s = self.sessions.setdefault(customer, {"intent": None, "tokens": 0})
        t = text.lower()[:500]
        found = re.search(r"\b\d{4,}\b", t)
        question = re.match(r"\s*(what|how|when|can|is|are|do|does|will|why)\b", t)
        intent = None
        if re.search(r"where.*order|track|status|parcel", t):
            intent = "track"
        elif not question and re.search(r"damaged|spilt|spilled|broken|missing|wrong item", t):
            intent = "issue:" + ("missing" if re.search("missing|wrong", t) else "damaged")
        intent = intent or (s["intent"] if found else None)
        if not intent:
            if found:
                return "What do you need for that order: tracking, or reporting a damaged or missing item?"
            return self.policy(s, t)
        if not found:
            s["intent"] = intent
            return "Which order is this? Please send the order number."
        s["intent"] = None
        oid = int(found.group())
        row = self.db.execute("SELECT status, delay_minutes FROM orders WHERE id=? AND customer_id=?", (oid, customer)).fetchone()
        if not row:
            s["intent"] = intent
            return "I can't find that order on your account. Please check the number."
        if intent == "track":
            late = f", running {row[1]} minutes late" if row[1] > 0 and row[0] != "delivered" else ""
            return f"Order {oid} is {row[0]}{late}."
        if row[0] != "delivered":
            return f"Order {oid} is still {row[0]}, so I can't raise a delivery issue yet."
        issue = intent.split(":")[1]
        old = self.db.execute("SELECT id FROM tickets WHERE order_id=? AND issue=?", (oid, issue)).fetchone()
        tid = old[0] if old else self.db.execute("INSERT INTO tickets(order_id,issue,state) VALUES(?,?,'human review')", (oid, issue)).lastrowid
        self.db.commit()
        key = self.keys[0 if issue == "damaged" else 1]
        return f"Ticket {tid} is with our team for review. {data.POLICIES[key]} ({key})"

    def policy(self, s, t):
        scores = (self.docs @ self.vec.transform([t]).T).toarray().ravel()
        order = scores.argsort()[::-1]
        best = scores[order[0]]
        if best >= .2:
            return f"{data.POLICIES[self.keys[order[0]]]} ({self.keys[order[0]]})"
        if best >= .08 and os.getenv("ANTHROPIC_API_KEY") and s["tokens"] < TOKEN_BUDGET:
            return self.llm(s, t, [self.keys[i] for i in order[:2]])
        return REFUSE

    def llm(self, s, question, keys):
        """The model only picks a policy; the customer always sees our own policy text."""
        prompt = "Reply with only the ID of the policy that answers the question, or NONE.\n" + \
            "\n".join(f"{k}: {data.POLICIES[k]}" for k in keys) + f"\nQuestion: {question}"
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(
            {"model": "claude-haiku-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": prompt}]}).encode(),
            {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"})
        try:
            out = json.load(urllib.request.urlopen(req, timeout=10))
            s["tokens"] += out["usage"]["input_tokens"] + out["usage"]["output_tokens"]
            said = "".join(b.get("text", "") for b in out["content"])
        except Exception:
            return REFUSE
        for k in keys:
            if k.split()[0] in said:
                return f"{data.POLICIES[k]} ({k})"
        return REFUSE
