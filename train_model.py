import pandas as pd 
import numpy as np

df = pd.read_csv("housing.csv")

print(df.head())
print(df.tail())
print(df.info)
print(df.isnull().sum())
print(df.duplicated().sum())

df = df.dropna()

df["rooms_per_aera"]  = df["total_rooms"] /df["total_bedrooms"]
df["age_bathrooms"]  = df["housing_median_age"] * df["total_bedrooms"]

if "ocean_proximity" in df.columns:
    df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

x  = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(
    x,y, test_size = 0.2, random_state = 42
)

print(y.head())
print(x.head())

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
from  sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
print("x_test NaN values:")
print(pd.DataFrame(x_test).isnull().sum())

print("x_test infinity values:")
print(np.isinf(x_test).sum())

import joblib

joblib.dump(model, "house_price_model.pkl")