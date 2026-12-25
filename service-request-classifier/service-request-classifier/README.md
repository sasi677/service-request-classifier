# Service Request Classifier

Predicts which home service a customer needs from a short description.
Categories: Plumbing, Electrical, Cleaning, Appliance Repair, Carpentry, Painting.

**Method:** TF-IDF (character n-grams) with logistic regression.

**Results:** about 40% accuracy in 4-fold cross-validation (random guessing is about 17%).
The dataset is small (48 hand-written, AI-generated examples), so this is a prototype.

**Run:** hosted on GitHub Pages. To retrain: `pip install pandas scikit-learn` then `python train.py`.

**Next steps:** collect real customer requests, add more examples, compare other models.
