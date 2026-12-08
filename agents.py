"""Four "agents": each is a plain Python class with one job, run in order."""
from pathlib import Path

import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from torch import nn

DATA_FILE = Path(__file__).parent / "data" / "processed.cleveland.data"
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]


class DataAgent:
    """Loads the data and fills missing values."""

    def load(self):
        data = pd.read_csv(DATA_FILE, names=COLUMNS, na_values="?")
        # 0 means no disease; 1 to 4 are degrees of disease.
        data["target"] = (data["target"] > 0).astype(int)
        features = data.drop(columns="target")
        return train_test_split(features, data["target"], test_size=0.2,
                                stratify=data["target"], random_state=42)

    def fit(self, train):
        # Learned from training data only, to avoid data leakage.
        self.medians = train.median()

    def clean(self, rows):
        return rows.fillna(self.medians)


class FeatureAgent:
    """Adds new features and scales every column."""

    def add_features(self, rows):
        rows = rows.copy()
        rows["max_hr_ratio"] = rows["thalach"] / (220 - rows["age"])
        rows["high_chol"] = (rows["chol"] > 240).astype(int)
        return rows

    def fit(self, train):
        full = self.add_features(train)
        self.mean = full.mean()
        self.std = full.std()

    def transform(self, rows):
        scaled = (self.add_features(rows) - self.mean) / self.std
        return torch.tensor(scaled.values, dtype=torch.float32)


class PredictionAgent:
    """A small neural network: inputs -> 16 neurons -> 1 probability."""

    def train(self, x, y, epochs=100):
        torch.manual_seed(42)
        self.model = nn.Sequential(
            nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(16, 1))
        target = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
        loss_function = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01,
                                     weight_decay=0.01)
        self.model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_function(self.model(x), target)
            loss.backward()
            optimizer.step()
        self.model.eval()

    def predict(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.model(x)).squeeze(1).numpy()


class ExplanationAgent:
    """Explains one prediction by swapping each value for the typical one."""

    def explain(self, patient, typical, probability_of):
        base = probability_of(patient)
        effects = {}
        for column in patient.columns:
            changed = patient.copy()
            changed[column] = typical[column]
            effects[column] = float(base - probability_of(changed))
        return pd.Series(effects).sort_values(key=abs, ascending=False)


def metrics(truth, predicted):
    return {
        "accuracy": round(float(accuracy_score(truth, predicted)), 3),
        "precision": round(float(precision_score(truth, predicted)), 3),
        "recall": round(float(recall_score(truth, predicted)), 3),
        "f1": round(float(f1_score(truth, predicted)), 3),
    }


class Pipeline:
    """Runs the agents in a fixed order."""

    def __init__(self):
        self.data, self.features = DataAgent(), FeatureAgent()
        self.predictor, self.explainer = PredictionAgent(), ExplanationAgent()

        x_train, x_test, y_train, y_test = self.data.load()
        self.data.fit(x_train)
        x_train, x_test = self.data.clean(x_train), self.data.clean(x_test)
        self.features.fit(x_train)
        train_tensor = self.features.transform(x_train)
        test_tensor = self.features.transform(x_test)
        self.predictor.train(train_tensor, y_train)

        self.typical = x_train.median()
        predicted = self.predictor.predict(test_tensor) >= 0.5
        self.scores = metrics(y_test, predicted)
        self.confusion = confusion_matrix(y_test, predicted).tolist()

        # A simpler model to compare against.
        baseline = LogisticRegression(max_iter=1000)
        baseline.fit(train_tensor.numpy(), y_train)
        self.baseline_scores = metrics(y_test, baseline.predict(test_tensor.numpy()))

    def probability(self, patient):
        x = self.features.transform(self.data.clean(patient))
        return float(self.predictor.predict(x)[0])

    def run(self, patient):
        return (self.probability(patient),
                self.explainer.explain(patient, self.typical, self.probability))


if __name__ == "__main__":
    pipeline = Pipeline()
    print("Neural network:     ", pipeline.scores)
    print("Logistic regression:", pipeline.baseline_scores)
    print("Confusion matrix [[TN, FP], [FN, TP]]:", pipeline.confusion)
