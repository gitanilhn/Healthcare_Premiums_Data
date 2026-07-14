
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

class DataTransformation:
    def transform(self, df):
        df=df.copy()
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        df=df[df.age<=100]
        income_limit=df.income_lakhs.quantile(0.999)
        df=df[df.income_lakhs<=income_limit]
        dep_limit=df.number_of_dependants.quantile(0.99)
        df=df[df.number_of_dependants<=dep_limit]

        risk_scores={
            "diabetes":6,"heart disease":8,
            "high blood pressure":6,"thyroid":5,
            "no disease":0,"none":0
        }
        df[["disease1","disease2"]]=df["medical_history"].str.split(" & ",expand=True)
        df["disease1"]=df["disease1"].fillna("none").str.lower()
        df["disease2"]=df["disease2"].fillna("none").str.lower()
        df["total_risk_score"]=df["disease1"].map(risk_scores)+df["disease2"].map(risk_scores)
        df["normalized_risk_score"]=(df["total_risk_score"]-df["total_risk_score"].min())/(df["total_risk_score"].max()-df["total_risk_score"].min())
        physical={"High":0,"Medium":1,"Low":4}
        stress={"High":4,"Medium":1,"Low":0}
        df["lifestyle_risk_score"]=df.apply(lambda x:physical[x["physical_activity"]]+stress[x["stress_level"]],axis=1)
        df["insurance_plan"]=df["insurance_plan"].map({"Bronze":1,"Silver":2,"Gold":3})
        df["income_level"]=df["income_level"].map({"<10L":1,"10L - 25L":2,"25L - 40L":3,"> 40L":4})
        nom=["gender","region","marital_status","bmi_category","smoking_status","employment_status"]
        df=pd.get_dummies(df,columns=nom,drop_first=True,dtype=int)
        df.drop(["medical_history","disease1","disease2","total_risk_score","physical_activity","stress_level"],axis=1,inplace=True)
        X=df.drop("annual_premium_amount",axis=1)
        y=df["annual_premium_amount"]
        cols=["age","number_of_dependants","income_level","income_lakhs","insurance_plan","lifestyle_risk_score"]
        scaler=MinMaxScaler()
        X[cols]=scaler.fit_transform(X[cols])
        X["normalized_risk_score"]=X["normalized_risk_score"].fillna(X["normalized_risk_score"].mean())
        X=X.drop("income_level",axis=1)
        return *train_test_split(X,y,test_size=0.30,random_state=10), scaler
