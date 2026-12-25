import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data.csv")
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
                      LogisticRegression(C=10, max_iter=1000))
folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
print("accuracy", cross_val_score(model, df.text, df.category, cv=folds).mean())
model.fit(df.text, df.category)
vec, clf = model[0], model[1]
with open("model.json", "w") as f:
    json.dump({"vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
               "idf": vec.idf_.tolist(), "coef": clf.coef_.tolist(),
               "bias": clf.intercept_.tolist(), "classes": clf.classes_.tolist()}, f)
