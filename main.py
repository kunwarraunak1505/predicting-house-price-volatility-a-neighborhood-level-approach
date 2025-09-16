import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

# Generate synthetic data
np.random.seed(42)
n_neighborhoods = 50
data = {
    'Neighborhood': [f'Neighborhood {i+1}' for i in range(n_neighborhoods)],
    'AvgHousePrice': np.random.randint(100000, 500000, n_neighborhoods),
    'CrimeRate': np.random.rand(n_neighborhoods) * 10,  # Crime rate (0-10)
    'SchoolRating': np.random.randint(1, 11, n_neighborhoods),  # School rating (1-10)
    'MedianIncome': np.random.randint(30000, 150000, n_neighborhoods),
    'InfrastructureScore': np.random.randint(1, 11, n_neighborhoods) # Infrastructure rating (1-10)

}
df = pd.DataFrame(data)

# Introduce volatility (simulated price change)
df['PriceVolatility'] = df['AvgHousePrice'] * (0.1 * np.random.randn(n_neighborhoods) + 1)


# Feature Engineering (Example: Price Change Percentage)
df['PriceChangePercentage'] = (df['PriceVolatility'] - df['AvgHousePrice']) / df['AvgHousePrice'] * 100


# Prepare data for modeling
X = df[['CrimeRate', 'SchoolRating', 'MedianIncome', 'InfrastructureScore']]
y = df['PriceChangePercentage']
X = sm.add_constant(X) # add constant for statsmodels

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training (using statsmodels for detailed statistics)
model = sm.OLS(y_train, X_train).fit()
print(model.summary())

#Prediction
y_pred = model.predict(X_test)

#Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")


#Further analysis and model improvement could be added here (e.g., feature scaling, different models, cross-validation)