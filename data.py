"""SQLite store seen from three sides (customer, seller, logistics) plus sample policies. All data is synthetic."""
import random, sqlite3

# Placeholder policies for the demo. These are NOT Swiggy's real policies.
POLICIES = {
    "P1 Damaged item": "Damaged or spilled items are eligible for refund or replacement if reported with a photo within 24 hours of delivery.",
    "P2 Missing item": "Missing or wrong items are refunded for the affected item only, if reported within 24 hours of delivery.",
    "P3 Late delivery": "Orders delayed more than 30 minutes past the promised time may receive a coupon. Late delivery alone is not refunded in full.",
    "P4 Cancellation": "Orders can be cancelled free of charge within 60 seconds of placing them. After the restaurant accepts, a cancellation fee may apply.",
    "P5 Refund timing": "Approved refunds reach the original payment method in 5 to 7 business days.",
}

SCHEMA = """
CREATE TABLE customers(id INTEGER PRIMARY KEY, tenure_days INT, orders INT, refunds INT);
CREATE TABLE sellers(id INTEGER PRIMARY KEY, rating REAL, complaint_rate REAL, prep_minutes INT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INT REFERENCES customers, seller_id INT REFERENCES sellers,
  amount REAL, delay_minutes INT, distance_km REAL, has_photo INT, hours_to_report REAL, status TEXT, refund_abuse INT);
CREATE TABLE tickets(id INTEGER PRIMARY KEY, order_id INT REFERENCES orders, issue TEXT, state TEXT);
"""

def build(path=":memory:", n=3000, seed=7):
    r = random.Random(seed)
    db = sqlite3.connect(path, check_same_thread=False)
    db.executescript(SCHEMA)
    for i in range(1, 301):
        orders = r.randint(1, 120)
        db.execute("INSERT INTO customers VALUES(?,?,?,?)", (i, r.randint(5, 1500), orders, int(orders * r.betavariate(1, 12))))
    for i in range(1, 51):
        db.execute("INSERT INTO sellers VALUES(?,?,?,?)", (i, round(r.uniform(3, 5), 1), r.uniform(0, .2), r.randint(8, 40)))
    for i in range(1001, 1001 + n):
        c = r.randint(1, 300)
        o, f = db.execute("SELECT orders, refunds FROM customers WHERE id=?", (c,)).fetchone()
        amount, photo, hours = r.uniform(80, 1500), int(r.random() < .6), r.expovariate(1 / 10)
        # Synthetic label: a noisy rule we chose, so model scores only show the pipeline works.
        score = 12 * f / o + amount / 900 - 1.5 * photo + hours / 15 - 2 + r.gauss(0, .7)
        db.execute("INSERT INTO orders VALUES(?,?,?,?,?,?,?,?,?,?)", (i, c, r.randint(1, 50), round(amount, 2), r.randint(-10, 60),
                   round(r.uniform(.5, 12), 1), photo, round(hours, 1), r.choice(["preparing", "out for delivery", "delivered"]), int(score > 0)))
    db.commit()
    return db
