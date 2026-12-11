import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay

# 1. Load and clean
df = pd.read_csv("telco.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges:", df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)   # blanks are new customers
df = df.drop(columns="customerID")
y = (df.pop("Churn") == "Yes").astype(int)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in df.columns if c not in num]

# 2. EDA
print("Shape:", df.shape, "Churn rate:", y.mean().round(3), "Duplicates:", df.duplicated().sum())
print(df[num].describe().round(1))
for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "SeniorCitizen", "gender"]:
    rate = y.groupby(df[c]).mean()
    print(rate.round(3))
    rate.plot.barh(title=f"Churn rate by {c}"); plt.tight_layout(); plt.savefig(f"eda_{c}.png"); plt.close()
for c in num:
    for v, name in [(0, "Stayed"), (1, "Churned")]:
        plt.hist(df[c][y == v], bins=30, alpha=0.6, label=name)
    plt.title(c); plt.legend(); plt.savefig(f"eda_{c}.png"); plt.close()
print(df[num].assign(Churn=y).corr().round(2))

# 3. Split and preprocess (fitted on training folds only, so no leakage)
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
prep = ColumnTransformer([("num", StandardScaler(), num),
                          ("cat", OneHotEncoder(drop="if_binary"), cat)])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "KNN": (KNeighborsClassifier(),
            {"m__n_neighbors": [5, 11, 21, 31, 51, 71], "m__weights": ["uniform", "distance"], "m__p": [1, 2]}),
    "Logistic Regression": (LogisticRegression(max_iter=2000),
            {"m__C": [0.01, 0.1, 1, 10, 100], "m__class_weight": [None, "balanced"]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
            {"m__n_estimators": [200, 400], "m__max_depth": [6, 10, None],
             "m__min_samples_leaf": [1, 5, 10], "m__class_weight": [None, "balanced"]}),
}

def scores(model):
    p, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    return {"accuracy": accuracy_score(y_test, p), "precision": precision_score(y_test, p),
            "recall": recall_score(y_test, p), "f1": f1_score(y_test, p), "roc_auc": roc_auc_score(y_test, prob)}

# 4. Baseline vs tuned
results, best = [], {}
for name, (m, grid) in models.items():
    pipe = Pipeline([("prep", prep), ("m", m)])
    base_cv = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
    results.append({"model": name, "setting": "default", "cv_f1": base_cv, **scores(pipe.fit(X_train, y_train))})
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
    best[name] = gs.best_estimator_
    results.append({"model": name, "setting": "tuned", "cv_f1": gs.best_score_, **scores(gs.best_estimator_)})
    print(name, gs.best_params_)
    ConfusionMatrixDisplay.from_estimator(gs.best_estimator_, X_test, y_test)
    plt.title(name); plt.savefig(f"cm_{name.replace(' ', '_')}.png"); plt.close()
table = pd.DataFrame(results).round(3)
print(table.to_string(index=False)); table.to_csv("results.csv", index=False)

# 5. Fairness check on the model with the best cross-validation F1
winner = max(best, key=lambda n: table[(table.model == n) & (table.setting == "tuned")].cv_f1.iloc[0])
pred = pd.Series(best[winner].predict(X_test), index=X_test.index)
print("Fairness check:", winner)
for c in ["gender", "SeniorCitizen"]:
    for g, idx in X_test.groupby(c).groups.items():
        print(c, g, "n", len(idx), "recall", round(recall_score(y_test[idx], pred[idx]), 3),
              "flagged", round(pred[idx].mean(), 3))
