import pandas as pd
import statsmodels.api as sm

# Load the regression data
reg_df = pd.read_csv('Capstone_project/data/EV_Adoption_Regression.csv')

# Prepare features and target
y = reg_df['EV_Adoption_Rate']
X = reg_df[[
    'Purchase_Price_Differential',
    'Government_Incentives',
    'Total_Cost_of_Ownership',
    'Budget_Constraints_Index',
    'Charging_Infrastructure_Count',
    'Charging_Speed_kW'
]]
X = sm.add_constant(X)

# Fit OLS regression
model = sm.OLS(y, X).fit()

# Print summary
print(model.summary())
