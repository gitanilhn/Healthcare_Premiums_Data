
import pandas as pd
from src.logger import logger
from src.exception import CustomException

class DataIngestion:
    def __init__(self,data_path="G:/MLOPS_ANIL/Healthcare_Premiums_Data/rawdata/premiums_with_life_style.xlsx"):
        self.data_path=data_path

    def load_data(self):
        try:
            logger.info(f"Loading data from {self.data_path}")
            df=pd.read_excel(self.data_path)
            df.columns=df.columns.str.replace(" ","_").str.lower()
            logger.info(f"Loaded shape: {df.shape}")
            return df
        except Exception as e:
            raise CustomException(e)
