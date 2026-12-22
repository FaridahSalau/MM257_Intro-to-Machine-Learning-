# Dataset Description
# holiday:Categorical US National holidays plus regional holiday, Minnesota State Fair
# temp Numeric Average temp in kelvin
# rain_1h Numeric Amount in mm of rain that occurred in the hour
# snow_1h Numeric Amount in mm of snow that occurred in the hour
# clouds_all Numeric Percentage of cloud cover
# weather_main Categorical Short textual description of the current weather
# weather_description Categorical Longer textual description of the current weather
# date_time DateTime Hour of the data collected in local CST time
# traffic_volume Numeric Hourly I-94 ATR 301 reported westbound traffic volume

# Import required packages
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Filter warnings in our console (NOT ADVISABLE,
# a bug in the pandas latest version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Read the titanic csv
df = pd.read_csv('Workshop 5//traffic.csv')

# Print the dataset
df

# Print the 1st row
df.iloc[0]

# TODO QUIZ 1
# Which features will we include in our classifier?

# TODO QUIZ 2
# Which ones to we need to encode in numerical values?

# Convert string of holiday column to numbers with pandas
df['holiday'] = pd.factorize(df['holiday'])[0]

# Convert string of weather_main column to numbers with pandas
df['weather_main'] = pd.factorize(df['weather_main'])[0]

# Convert string of weather_description column to numbers with pandas
df['weather_description'] = pd.factorize(df['weather_description'])[0]

# TODO QUIZ 3
# What about time as a feature?

# TODO QUIZ 4
# How do we format it?

# Examine the type
type(df['date_time'][0])

# Since it is a string we need to convert it to date-time format
df['date_time'] = pd.to_datetime(df['date_time'])

# We only want the hour of each day
df['hour'] = df['date_time'].dt.hour

# Select only the columns of features
X = df[['holiday',
        'temp',
        'rain_1h',
        'snow_1h',
        'clouds_all',
        'weather_main',
        'weather_description',
        'hour']]

# Select the column of prediction class
Y = df['traffic_volume']

# Ten-fold Cross Validation Split
# We want 10 splits, at a set starting point
kfold = KFold(n_splits=10, shuffle=True, random_state=33002385)

# Enumarator to be used inside the loop for reporting
FoldNum = 1

# Create a list to store Squared Error scores
SqEr = []

# Loop through each fold
for train, test in kfold.split(X, Y):
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum)
    # Fit the Linear Classifier to our train subset
clf = LinearRegression().fit(X.iloc[train], Y.iloc[train])
    # Predict the classes for our test subset
Y_pred = clf.predict(X.iloc[test])
    # Add the accuracy score as the next element of our accuracy scores list
SqEr.append(
         np.sqrt (mean_squared_error(Y.iloc[test], Y_pred,)))
    # Increase FoldNum value by one
FoldNum += 1


# TODO Now let's do the same prediction task with a neural network

# Import the appropriate packages
from keras.models import Model
from keras.layers import Input,Dense
from tensorflow.python.keras import backend

# We need to format the X into a simple row of vector values
X = X.values

# Enumarator to be used inside the loop for reporting
FoldNum = 1

# Loop through each fold
for train, test in kfold.split(X, Y):
    # Define the input, with the number of features
    input = Input(shape=(8,))
    # Define the Neural Single layer, and what will be fed into the layer
    dense = Dense(4, activation='relu')(input)
    # Define the number of final activation neurons, and what will be fed into the layer
    output = Dense(1)(dense)
    # Define the Model, with our predefined inputs and outputs
    model = Model(inputs=input, outputs=output)
    # Define the compile parameters of our model
    # Adam is the best performing stocastic gradient descend optimizer
    # Mean squared error is used as the loss function
    # The root of the mean squared error is used as metric to evaluate the progress of our training
    model.compile(optimizer='adam', loss='mean_squared_error',
                  metrics = ['RootMeanSquaredError'])
    # Fit the model and save the respective training and validation values per epoch in the history variable
    # 10 number of epochs is a good starting point
    # I have set the batch size as 64 for faster training, lower batch might produce slightly better results
    # Verbose can be set as 'auto', 0, 1, or 2. Different levels of information per epoch displayed
    # Validation split defines the percentage of training dataset that we will use as validation
    # We use 11% of the 90% of the training subset, 9.9% of the initial dataset size
    history = model.fit(X[train], Y[train], epochs=10, batch_size=64,
                        verbose=1, validation_split=0.11)
    # Evaluate our model in the test subset
    scores = model.evaluate(X[test], Y[test], verbose=1)
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum, 'is complete.')
    # Increase FoldNum value by one
    FoldNum += 1
    # Clear the trained models from computer memory
    backend.clear_session()

# Plot the training root mean squared error metric values per epoch
plt.plot(history.history['RootMeanSquaredError'])
# Plot the validation root mean squared error metric values per epoch
plt.plot(history.history['val_RootMeanSquaredError'])
# Add a title to the plot
plt.title('Model MSE')
# Add a label to Y axis
plt.ylabel('Root Mean Squared Error')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['training', 'validation'])
# Show the interactive plot
plt.show()


# Print the mean root squared error of our linear regression
print('The mean root square error of our linear regression is:', np.mean(SqEr))

# Print the mean root squared error of our neural regression
print('The mean root square error of our neural network is:', scores[1])