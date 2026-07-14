import pandas as pd

from src.data_ingestion import DataIngestion
from src.data_transformation import DataTransformation
from src.model_trainer import ModelTrainer
from src.logger import logger


def main():
    logger.info("Training started")
    df = DataIngestion().load_data()
    X_train, X_test, y_train, y_test, scaler = DataTransformation().transform(df)
    ModelTrainer().train(X_train, X_test, y_train, y_test, scaler)
    logger.info("Training completed")


if __name__ == "__main__":
    main()
