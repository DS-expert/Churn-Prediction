from src.utils.config import load_config
from sklearn.linear_model import LogisticRegression
import joblib
config = load_config()

def train_logisticRegression(train_set, train_label):
    """
    Train Logistic Regression on training data.

    args:
        train_set: training set for training on models
        train_label: training labels for training the model.
    
    returns:
        model: It will return the models which can we deployed next.
    """

    logistic = LogisticRegression(max_iter=100, random_state=config["data"]["random_state"])

    logistic.fit(train_set, train_label)

    return logistic

def save_model(model, file_path=config["paths"]["model_path"]):
    joblib.dump(model, file_path)