"""Local web demo: python app.py, then open http://127.0.0.1:8000 (demo only, no login)."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import agent, data, segment

bot = agent.Agent(data.build())

def dashboard():
    rows, labels, _ = segment.segment(bot.db, 4)
    seg = [{"size": int((labels == k).sum()), "ratio": round(float(sum(r[2] for r, l in zip(rows, labels) if l == k) / (labels == k).sum()), 3)} for k in range(4)]
    tickets = [{"id": i, "order": o, "issue": q, "risk": round(bot.risk[o], 2)} for i, o, q in bot.db.execute("SELECT id,order_id,issue FROM tickets")]
    sample = bot.db.execute("SELECT customer_id,id FROM orders WHERE status='delivered' LIMIT 1").fetchone()
    return {"segments": seg, "tickets": tickets, "tokens": sum(s["tokens"] for s in bot.sessions.values()), "auc": round(bot.auc, 3), "sample": sample}

class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())
    def do_GET(self):
        if self.path == "/data":
            self.send(json.dumps(dashboard()))
        else:
            self.send(open("index.html", encoding="utf-8").read(), "text/html")
    def do_POST(self):
        try:
            q = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 4000)))
            self.send(json.dumps({"reply": bot.reply(int(q["customer"]), str(q["text"]))}))
        except (ValueError, KeyError, TypeError):
            self.send_error(400, "Send a numeric customer ID and a message")

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
