
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from src.utils import save_object


class ModelTrainer:
    def train(self, X_train, X_test, y_train, y_test, scaler):
        mlflow.set_tracking_uri("http://127.0.0.1:5000/")
        mlflow.set_experiment("Premium_Prediction_Model_Comparison_v1")

        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        lr_r2 = r2_score(y_test, lr_pred)
        with mlflow.start_run(run_name="Linear_Regression"):
            mlflow.log_metric("R2", lr_r2)
            mlflow.sklearn.log_model(lr, "linear_regression_model")

        xgb_model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=50,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=10,
            n_jobs=-1,
        )
        xgb_model.fit(X_train, y_train)
        pred = xgb_model.predict(X_test)
        xgb_r2 = r2_score(y_test, pred)
        with mlflow.start_run(run_name="XGBoost"):
            mlflow.log_metric("R2", xgb_r2)
            mlflow.xgboost.log_model(xgb_model, "xgboost_model")

        best = xgb_model if xgb_r2 >= lr_r2 else lr
        artifact_path = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"
        artifact_payload = {
            "model": best,
            "scaler": scaler,
            "feature_columns": list(X_train.columns),
        }
        save_object(str(artifact_path), artifact_payload)
        return best
