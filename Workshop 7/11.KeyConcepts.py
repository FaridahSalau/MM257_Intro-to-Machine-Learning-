# Dataset Decription
# ID: ID of each client
# LIMIT_BAL: Amount of given credit in NT dollars(includes individual and family / supplementary credit
# SEX: Gender(1 = male, 2 = female)
# EDUCATION: (1=graduate school, 2=university, 3=high school, 4=others, 5=unknown, 6=unknown)
# MARRIAGE: Marital status(1 = married, 2 = single, 3 = others)
# AGE: Age in years
# PAY_0: Repayment status in September, 2005(-1 = pay duly, 1 = payment delay for one month, 2=payment delay for two months, … 8=payment delay for eight months, 9=payment delay for nine months and above)
# PAY_2: Repayment  status in August, 2005(scale same as above)
# PAY_3: Repayment status in July, 2005(scale same as above)
# PAY_4: Repayment status in June, 2005(scale same as above)
# PAY_5: Repayment status in May, 2005(scale same as above)
# PAY_6: Repayment status in April, 2005(scale same as above)
# BILL_AMT1: Amount of bill statement in September, 2005(NT dollar)
# BILL_AMT2: Amount of bill statement in August, 2005(NT dollar)
# BILL_AMT3: Amount of bill statement in July, 2005(NT dollar)
# BILL_AMT4: Amount of bill statement in June, 2005(NT dollar)
# BILL_AMT5: Amount of bill statement in May, 2005(NT dollar)
# BILL_AMT6: Amount of bill statement in April, 2005(NT dollar)
# PAY_AMT1: Amount of previous payment in September, 2005(NT dollar)
# PAY_AMT2: Amount of previous payment in August, 2005(NT dollar)
# PAY_AMT3: Amount of previous payment in July, 2005(NT dollar)
# PAY_AMT4: Amount of previous payment in June, 2005(NT dollar)
# PAY_AMT5: Amount of previous payment in May, 2005(NT dollar)
# PAY_AMT6: Amount of previous payment in April, 2005(NT dollar)
# default.payment.next.month: Defaultpayment(1 = yes, 0 = no)

# Import required packages
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from keras.models import *
from keras.layers import *
from tensorflow import keras
from scipy import stats
from sklearn.preprocessing import StandardScaler
import os

# Filter warnings in our console (NOT ADVISABLE, a bug in the pandas latest version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Read the default csv
df = pd.read_csv('Workshop 7//default.csv')

# Print the dataset
df

# Print the 1st row
df.iloc[0]

# Check and remove outliers
# https://en.wikipedia.org/wiki/Standard_score#/media/File:The_Normal_Distribution.svg
df = df[(np.abs(stats.zscore(df)) < 3).any(axis=1)]

# Check the number of rows, is it the same as the original?
len(df)
# Then type
len(df.dropna())

# Two possible solutions
# Remove the rows with empty cells
# df = df.dropna()
# Fill the empty cells with a value
df = df.fillna(0)

# Select only the columns of features
X = df[['limitbal',
        'sex',
        'education',
        'marriage',
        'age',
        'pay1', 'pay2', 'pay3', 'pay4', 'pay5', 'pay6',
        'billamt1', 'billamt2', 'billamt3', 'billamt4', 'billamt5', 'billamt6',
        'payamt1', 'payamt2', 'payamt3', 'payamt4', 'payamt5', 'payamt6'
        ]]

# Select a reduced number of features
 X = df[['pay1', 'pay2', 'pay3', 'pay4', 'pay5', 'pay6',
        'billamt1', 'billamt2', 'billamt3', 'billamt4', 'billamt5', 'billamt6',
       'payamt1', 'payamt2', 'payamt3', 'payamt4', 'payamt5', 'payamt6'   ]]

# We need to format the X into a simple row of vector values
X = X.values

# LSTMs require the input as three-dimensional
# Therefore we simply add a static 3rd dimension
X = np.reshape(X, (X.shape[0],1,X.shape[1]))

# Select the column of prediction class
Y = df['default']

# Ten-fold Cross Validation Split
# We want 10 splits, at a set starting point
kfold = KFold(n_splits=10, shuffle=True, random_state=33002385)

# Create an empty DataFrame to store the score per fold
df_scores = pd.DataFrame(columns=[
    'Model',
    'Fold',
    'Loss',
    'Accuracy'
])

# Enumarator to be used inside the loop for reporting
FoldNum = 1

# Loop through each fold
for train, test in kfold.split(X, Y):
    # Print the start of fold training
    print('Fold:',FoldNum, ', is starting.')
    # Define the input, with the number of features
    input = Input(shape=(1,X.shape[2]))
    # Define the Simple LSTM and the number of LSTM cells (hidden units), and what will be fed into the layer
    lstm = LSTM(20)(input)
    # Define the number of final activation neurons, and what will be fed into the layer
    output = Dense(1)(lstm)
    # Define the Model, with our predefined inputs and outputs
    model = Model(inputs=input, outputs=output)
    # Define the compile parameters of our model
    # Adam is the best performing stocastic gradient descend optimizer
    # Binary Crossentropy is used as the loss function
    # Accuracy is used as metric to evaluate the progress of our training
    model.compile(optimizer='Adam', loss='binary_crossentropy', metrics = ['accuracy'])
    # Fit the model and save the respective training and validation values per epoch in the history variable
    # 10 number of epochs is a good starting point
    # I have set the batch size as 64 for faster training, lower batch might produce slightly better results
    # Verbose can be set as 'auto', 0, 1, or 2. Different levels of information per epoch displayed
    # Validation split defines the percentage of training dataset that we will use as validation
    # We use 11% of the 90% of the training subset, 9.9% of the initial dataset size
    history_LSTM = model.fit(X[train], Y[train], epochs=3,
                             batch_size=8, verbose=1, validation_split=0.11)
    # Print the number of fold and the start of testing
    print('Fold:',FoldNum, ', Testing phase.')
    # Evaluate our model in the test subset
    scores_LSTM = model.evaluate(X[test], Y[test], verbose=1)
    # Add the scores as a new row to our df_scores
    df_scores.loc[len(df_scores.index)] = ['LSTM', FoldNum, scores_LSTM[0], scores_LSTM[1]]
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum, 'is complete.')
    # Increase FoldNum value by one
    FoldNum += 1
    # Clear the keras graph from memory
    keras.backend.clear_session()

# Check for overfitting
# Plot the training accuracy values per epoch
plt.plot(history_LSTM.history['accuracy'])
# Plot the validation accuracy values per epoch
plt.plot(history_LSTM.history['val_accuracy'])
# Add a title to the plot
plt.title('LSTM Model Accuracy over Epoch')
# Add a label to Y axis
plt.ylabel('Accuracy')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['training', 'validation'])
# Show the interactive plot
plt.show()

# Plot the training loss values per epoch
plt.plot(history_LSTM.history['loss'])
# Plot the validation loss values per epoch
plt.plot(history_LSTM.history['val_loss'])
# Add a title to the plot
plt.title('LSTM Model Loss over Epoch')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['training', 'validation'])
# Show the interactive plot
plt.show()

# TODO Normalization
# Initialize the normalization scaler
scaler = StandardScaler()

# Check the max value of each column
df.max()

# Define the column you want to normalize
column2norm = ['billamt1', 'billamt2', 'billamt3', 'billamt4', 'billamt5', 'billamt6',
               'payamt1', 'payamt2', 'payamt3', 'payamt4', 'payamt5', 'payamt6']

#Apply the normalization scaler to the specified columns
df.loc[:, column2norm] = scaler.fit_transform(df.loc[:,column2norm].to_numpy())

# Check the new max value of each column
df.max()

# TODO Hyper Parameter Tuning and early stopping
# Most of these happen in line number 137
# history_LSTM = model.fit(X[train], Y[train], epochs=3, batch_size=8, verbose=1, validation_split=0.11)

# We can tune, amongst others:
#   The epoch number
#   The batch size
#   The validation percentage

# In line 130:
# model.compile(optimizer='Adam', loss='binary_crossentropy', metrics=['accuracy'])
# We can tune:
# The optimizer