"""Refund risk with logistic regression. Compares all features against PCA."""
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import data, feature

def train(X, y, components=None):
    steps = [StandardScaler()] + ([PCA(components)] if components else []) + [LogisticRegression(max_iter=1000)]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=0, stratify=y)
    model = make_pipeline(*steps).fit(Xtr, ytr)
    return model, roc_auc_score(yte, model.predict_proba(Xte)[:, 1])

if __name__ == "__main__":
    X, y, _ = feature.load(data.build())
    print("positive rate", round(y.mean(), 3), "| PCs for 95% variance:", feature.variance_report(X)[0])
    for k in (None, 10, 8, 5, 3):
        print("components", k or "all 12 (no PCA)", "test AUC", round(train(X, y, k)[1], 3))
