# Import required packages
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from keras.models import *
from keras.layers import *
from tensorflow import keras
from tensorflow.python.keras import backend

# Filter warnings in our console (NOT ADVISABLE, a bug in the pandas latest version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Read the diabetes csv
df = pd.read_csv('Workshop 6//diabetes.csv')

# Print the dataset
df

# Print the 1st row
df.iloc[0]

# TODO QUIZ 1
# Which features will we include in our classifier?

# Select only the columns of features
X = df[['Pregnancies',
        'PlasmaGlucose',
        'DiastolicBloodPressure',
        'TricepsThickness',
        'SerumInsulin',
        'BMI',
        'DiabetesPedigree',
        'Age']]

# Select the column of prediction class
Y = df['Diabetic']

# Ten-fold Cross Validation Split
# We want 10 splits, at a set starting point
kfold = KFold(n_splits=10, shuffle=True, random_state=924833)

# We need to format the X into a simple row of vector values
X = X.values

# RNNs and LSTMs require the input as three-dimensional
# Therefore we simply add a static 3rd dimension
X = np.reshape(X, (X.shape[0],1,X.shape[1]))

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
    # Define the input, with the number of features
    input = Input(shape=(1,8))
    # Define the Simple Reccurent layer and the number of RNN cells (hidden units), and what will be fed into the layer
    rnn = SimpleRNN(10)(input)
    # Define the number of final activation neurons, and what will be fed into the layer
    output = Dense(1)(rnn)
    # Define the Model, with our predefined inputs and outputs
    model = Model(inputs=input, outputs=output)
    # Define the compile parameters of our model
    # Adam is the best performing stocastic gradient descend optimizer
    # Binary Crossentropy is used as the loss function
    # Accuracy is used as metric to evaluate the progress of our training
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics = ['accuracy'])
    # Fit the model and save the respective training and validation values
    # per epoch in the history variable
    # 10 number of epochs is a good starting point
    # I have set the batch size as 64 for faster training, lower batch might produce slightly better results
    # Verbose can be set as 'auto', 0, 1, or 2. Different levels of information per epoch displayed
    # Validation split defines the percentage of training dataset that we will use as validation
    # We use 11% of the 90% of the training subset, 9.9% of the initial dataset size
    history_RNN = model.fit(X[train], Y[train],
                            epochs=10, batch_size=16, verbose=2, validation_split=0.11)
    # Evaluate our model in the test subset
    scores_RNN = model.evaluate(X[test], Y[test], verbose=1)
    # Add the scores as a new row to our df_scores
    df_scores.loc[len(df_scores.index)] = ['RNN', FoldNum, scores_RNN[0], scores_RNN[1]]
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum, 'is complete.')
    # Increase FoldNum value by one
    FoldNum += 1
    # Clear the trained models from computer memory
    backend.clear_session()

# Plot the training accuracy values per epoch
plt.plot(history_RNN.history['accuracy'])
# Plot the validation accuracy values per epoch
plt.plot(history_RNN.history['val_accuracy'])
# Add a title to the plot
plt.title('RNN Model Accuracy over Epoch')
# Add a label to Y axis
plt.ylabel('Accuracy')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['training', 'validation'])
# Show the interactive plot
plt.show()

# Plot the training loss values per epoch
plt.plot(history_RNN.history['loss'])
# Plot the validation loss values per epoch
plt.plot(history_RNN.history['val_loss'])
# Add a title to the plot
plt.title('RNN Model Loss over Epoch')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['training', 'validation'])
# Show the interactive plot
plt.show()

# Enumarator to be used inside the loop for reporting
FoldNum = 1

# Loop through each fold
for train, test in kfold.split(X, Y):
    # Define the input, with the number of features
    input = Input(shape=(1,8))
    # Define the Simple LSTM and the number of LSTM cells (hidden units), and what will be fed into the layer
    lstm = LSTM(10)(input)
    # Define the number of final activation neurons, and what will be fed into the layer
    output = Dense(1)(lstm)
    # Define the Model, with our predefined inputs and outputs
    model = Model(inputs=input, outputs=output)
    # Define the compile parameters of our model
    # Adam is the best performing stocastic gradient descend optimizer
    # Binary Crossentropy is used as the loss function
    # Accuracy is used as metric to evaluate the progress of our training
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics = ['accuracy'])
    # Fit the model and save the respective training and validation values per epoch in the history variable
    # 10 number of epochs is a good starting point
    # I have set the batch size as 64 for faster training, lower batch might produce slightly better results
    # Verbose can be set as 'auto', 0, 1, or 2. Different levels of information per epoch displayed
    # Validation split defines the percentage of training dataset that we will use as validation
    # We use 11% of the 90% of the training subset, 9.9% of the initial dataset size
    history_LSTM = model.fit(X[train], Y[train],
                             epochs=10, batch_size=16, verbose=2, validation_split=0.11)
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

# Compare the loss of each model

# Plot the validation loss values per epoch
plt.plot(history_RNN.history['val_loss'])
# Plot the validation loss values per epoch
plt.plot(history_LSTM.history['val_loss'])
# Add a title to the plot
plt.title('RNN vs LSTM Model Validation Loss over Epoch')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Epoch')
# Add a legend to the plot
plt.legend(['RNN', 'LSTM'])
# Show the interactive plot
plt.show()

# We can also calculate metrics and plot the testing scores

# Print the average RNN testing accuracy scores
print('The average RNN model testing accuracy was:',
      df_scores['Accuracy'][df_scores['Model']=='RNN'].mean())
# Print the average LSTM testing accuracy scores
print('The average LSTM model testing accuracy was:',
      df_scores['Accuracy'][df_scores['Model']=='LSTM'].mean())

# Print the mean difference of testing accuracy
print('On average LSTM model was better than RNN model by:',
      df_scores['Accuracy'][df_scores['Model']=='LSTM'].mean() - df_scores['Accuracy'][df_scores['Model']=='RNN'].mean())

# Plot the Testing Loss per fold for each Model
# Add the RNN line to the plot
plt.plot(df_scores['Fold'][df_scores['Model']=='RNN'],
         df_scores['Loss'][df_scores['Model']=='RNN'])
# Add the LSTM line to the plot
plt.plot(df_scores['Fold'][df_scores['Model']=='LSTM'],
         df_scores['Loss'][df_scores['Model']=='LSTM'])
# Add a title to the plot
plt.title('RNN vs LSTM Model Testing Loss per Fold')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Fold')
# Add a legend to the plot
plt.legend(['RNN', 'LSTM'])
plt.show()


