import pandas as pd 
# load the data and separete the target
file_path = 'data/data_train - Feuille 2.csv'
home_data = pd.read_csv(file_path)
y = home_data.SalePrice

# Create X
X = home_data.drop('SalePrice', axis=1)
#X.describe()

# import sklearn.model_selection labrarie
from sklearn.model_selection import train_test_split
# split into validation and training data
train_X, val_X, train_y, val_y = train_test_split(X,y, random_state=1)


# import RandomForest labrarie
from sklearn.ensemble import RandomForestRegressor
# define the random forest model
Model = RandomForestRegressor(random_state=1)
Model.fit(train_X, train_y)
# calcule the mean predictions as training data
val_predictions = Model.predict(val_X)
#import sklearn.metrics 
from sklearn.metrics import mean_absolute_error
# calcule the value of mean_absolute_erorr
val_mae = mean_absolute_error(val_predictions, val_y)
print("Validation the mae for random forest model : {:.2f}".format(val_mae))



#val_y.describe()
#val_X.describe()
#train_X.describe()
#tarin_y.describe()



# load the teat data
data_test = pd.read_csv('data/test - Feuille 1.csv')
# select the features
features = ['LotArea', 'YearBuilt', 'OverallQual', 'TotalBsmtSF', 'GrLivArea', 'FullBath', 'BedroomAbvGr']
test_x = data_test[features]
# make predictions wish the random forest model
test_predictions = Model.predict(test_x)
print("show the predictions as test data :",test_predictions)
#load the saleprice data
test_y = pd.read_csv('data/Saleprice_test.csv')
# calcule the value of mean_absolute_erorr
test_val_mae= mean_absolute_error(test_predictions, test_y)
print("validation the mae for random foest model as test data : {:.2f}".format(test_val_mae))




# Create a dataframe with Ids and predictions
output = pd.DataFrame({
    'Id': data_test.index + 1,
    'Predicted_SalePrice': test_predictions
})

# Save it as a CSV file
output.to_csv('predictions.csv', index=False)

print("Predictions saved successfully!")



# load the prediction values and reel values
pred = pd.read_csv('data/predictions.csv')        # predicted sale price
real = pd.read_csv('data/Saleprice_test.csv')     # actual sale price
# check the columns names
print(pred.columns)
print(real.columns)



# extract the columns as arrays
V_pred = pred["Predicted_SalePrice"]
V_real = real["SalePrice"]
print(V_real)
# calculate the mae for each house
mae_each_house = abs(V_real - V_pred)
# add it to the dataframe for better visualization
results = pd.DataFrame({
    "Real_price" : V_real,
    "predected_price" : V_pred,
    "absolute_erorr" : mae_each_house
 })

# show the results
results.head(10)

# Calculate Mean Absolute Error (average)
mae = mean_absolute_error(V_real, V_pred)
print("\n Mean Absolute Error (MAE):", mae)



sum = 0
for i in range(len(V_real)):
   sum = sum + V_real[i]
mean_V_real = sum / len(V_real) 
print("the avrege of real values Saleprice : {:.2f}".format(mean_V_real))
print("the mae avrege : {:.2f}".format(mae))
erorr = (mae / mean_V_real)*100
print("the erorr between the real values and the predicted values : {:.2f}%".format(erorr))
