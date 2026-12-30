"""Customer segments with KMeans on tenure, order count and refund ratio."""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import data

def segment(db, k):
    rows = db.execute("SELECT tenure_days, orders, 1.0*refunds/orders FROM customers").fetchall()
    X = StandardScaler().fit_transform(rows)
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    return rows, labels, silhouette_score(X, labels)

if __name__ == "__main__":
    db = data.build()
    for k in range(2, 7):
        print("k", k, "silhouette", round(segment(db, k)[2], 3))
