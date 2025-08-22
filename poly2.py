import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
data = pd.read_csv('housing.csv')
print(data.head())

data['Attrition'] = data['Attrition'].map({'No': 0, 'Yes': 1})
print(data.head())
X = data[['DistanceFromHome']].values
y = data['Attrition'].values  
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
degree = 3  
poly = PolynomialFeatures(degree=degree)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)
model = LinearRegression()
model.fit(X_poly_train, y_train)
y_pred = model.predict(X_poly_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R²): {r2:.2f}")
X_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
X_poly_range = poly.transform(X_range)
y_range_pred = model.predict(X_poly_range)


plt.scatter(X_test, y_test, color='blue', label='Données réelles') 
plt.plot(X_range, y_range_pred, color='red', label='Ligne de régression')  
plt.xlabel('DistanceFromHome')
plt.ylabel('Attrition')
plt.title(f'Régression polynomiale (degré {degree}) : DistanceFromHome vs Attrition')
plt.legend()
plt.show()

