import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import mean_squared_error, r2_score
data = pd.read_csv('C:\\Users\\khiya\\OneDrive\\Bureau\\régréssion multiple\\WA_Fn-UseC_-HR-Employee-Attrition.csv')
print("Colonnes dans le dataset :", data.columns)
data['Attrition'] = data['Attrition'].map({'No': 0, 'Yes': 1})
print(data.head())


X = data[['Age', 'DistanceFromHome']]  
y = data['Attrition'] 


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_test['Age'], X_test['DistanceFromHome'], y_test, color='blue', label='Données réelles')
x1_surf, x2_surf = np.meshgrid(np.linspace(X['Age'].min(), X['Age'].max(), 10),
                               np.linspace(X['DistanceFromHome'].min(), X['DistanceFromHome'].max(), 10))
y_surf = model.intercept_ + model.coef_[0] * x1_surf + model.coef_[1] * x2_surf
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error (MSE): ", mse)
print("R-squared (R²): ", r2)
print("Coefficients: ", model.coef_)
print("Intercept: ", model.intercept_)

ax.plot_surface(x1_surf, x2_surf, y_surf, color='red', alpha=0.5, rstride=100, cstride=100)
ax.set_xlabel('Age (X1)')
ax.set_ylabel('DistanceFromHome (X2)')
ax.set_zlabel('Attrition (Y)')
ax.set_title('Régression multiple : Age et DistanceFromHome  vs Attrition')

plt.legend()
plt.show()

