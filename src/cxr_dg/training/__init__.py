"""Training loops, inference, and few-shot external domain adaptation."""

from cxr_dg.training.adaptation import run_few_shot_adaptation
from cxr_dg.training.trainer import predict_probabilities, train_model

__all__ = ["predict_probabilities", "train_model", "run_few_shot_adaptation"]
