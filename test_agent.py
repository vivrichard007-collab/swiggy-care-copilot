import unittest, agent, data
db = data.build(); bot = agent.Agent(db)
cid, oid = db.execute("SELECT customer_id,id FROM orders WHERE status='delivered' LIMIT 1").fetchone()

class T(unittest.TestCase):
    def test_policy(self):
        for q, p in [("how long do refunds take", "P5"), ("can I cancel my order", "P4"), ("is a late delivery refunded", "P3"), ("what if an item is missing", "P2")]:
            self.assertIn(p, bot.reply(1, q), q)
    def test_out_of_scope(self):
        for q in ["who won the cricket match", "write me a poem", "tell me a joke"]:
            self.assertEqual(bot.reply(1, q), agent.REFUSE, q)
    def test_asks_then_files_ticket(self):
        self.assertIn("order number", bot.reply(cid, "my food arrived damaged"))
        self.assertIn("Ticket", bot.reply(cid, str(oid)))
    def test_other_customers_order(self):
        self.assertIn("can't find", bot.reply(cid + 1, f"track order {oid}"))

if __name__ == "__main__":
    unittest.main()
