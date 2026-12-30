"""Feature table and PCA."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

NAMES = ["amount", "delay", "distance", "photo", "hours", "tenure", "orders", "refunds", "refund_ratio", "rating", "complaints", "prep"]
QUERY = """SELECT o.amount,o.delay_minutes,o.distance_km,o.has_photo,o.hours_to_report,c.tenure_days,c.orders,c.refunds,
  1.0*c.refunds/c.orders,s.rating,s.complaint_rate,s.prep_minutes,o.refund_abuse,o.id
  FROM orders o JOIN customers c ON c.id=o.customer_id JOIN sellers s ON s.id=o.seller_id"""

def load(db):
    rows = np.array(db.execute(QUERY).fetchall(), dtype=float)
    return rows[:, :12], rows[:, 12].astype(int), rows[:, 13].astype(int)

def variance_report(X, keep=.95):
    cum = np.cumsum(PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_)
    return int(np.searchsorted(cum, keep) + 1), cum
