import numpy as np
import pytest
from sklearn.base import ClassifierMixin

from dlordinal.wrappers import CORNClassifierWrapper


class LogitClassifier(ClassifierMixin):
    def predict_proba(self, X):
        return X

    def predict(self, X):
        return X.argmax(axis=1)


@pytest.mark.parametrize(
    ("sample_weight", "expected"),
    [(None, 2 / 3), ([1, 4, 1], 5 / 6)],
)
def test_corn_score_uses_ordinal_predictions(sample_weight, expected):
    logits = np.array([[-5, -5], [6, 6], [6, 6]], dtype=np.float32)
    labels = [0, 2, 1]
    wrapper = CORNClassifierWrapper(LogitClassifier())

    assert wrapper.score(logits, labels, sample_weight) == pytest.approx(expected)
