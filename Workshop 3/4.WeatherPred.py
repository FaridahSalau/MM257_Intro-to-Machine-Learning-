# Import required packages
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.linear_model import Perceptron
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# Filter warnings in our console
# (NOT ADVISABLE, a bug in the pandas latest
# version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Read the weather csv
df = pd.read_csv('Week3//weather.csv')

# Print the dataset
df

# Print the 1st row
df.iloc[0]

# TODO QUIZ 1
# Which will be our prediction class?

# TODO QUIZ 2
# Which features will we include in our classifier?

# Factorize the 'string' column and store the dictionary in a variable
fdict = pd.factorize(df['StationState'])
df['StationState'] = pd.factorize(df['StationState'])[0]

# Retrieve the name of model factorized as '10'.
fdict[1][10]

# Select only the columns of features
X = df[['StationState',
        'DataTemperatureAvgTemp',
        'DataTemperatureMaxTemp',
        'DataTemperatureMinTemp',
        'DataWindDirection',
        'DataWindSpeed']]

# Select the column of prediction class
Y = df['DataPrecipitation']

# TODO QUIZ 3
# Can we use the DataPrecipitation column as is?

# Create a new column for our binary class and initialise it with 0 values
df['DataPrecipitationBinary'] = 0

# Set binary class values to 1 if DataPrecipitation is above 0.1mm
df['DataPrecipitationBinary'][ df['DataPrecipitation'] > 0.1 ] = 1

# Select the column of prediction class, properly formatted
Y = df['DataPrecipitationBinary']

# Confusion Matrix
# TP FP
# FN TN

# Errors
# Type I error -> FP
# Type II error -> FN

# Metrics
# Precision = TP / (TP + FP)
# Recall = TP / (TP + FN)
# F1 = (2 * Recall * Precision) / (Precision + Recall)
# Support is the number of data points (inputs) that correspond to each class

# Split the datasets in train and testing
X_train, X_test, Y_train, Y_test = (
        train_test_split(X, Y, test_size=0.20, random_state=924833))

# LINEAR CLASSIFIER

# Initialize and fit a Linear Classifier
lsvc = LinearSVC()
lsvc.fit(X_train, Y_train)

# Evaluate the training of the classifier based on the accuracy of our Classifier
lsvc.score(X_train, Y_train)

# Predict the classes for our test subset
Y_pred = lsvc.predict(X_test)

# Evaluate the predictions on the test dataset with a confusion matrix
confusion_matrix(Y_test, Y_pred)

# Print a classification report for our predictions
print(classification_report(Y_test, Y_pred))

# PERCEPTRON

# Initialize and fit a Perceptron Classifier
clf = Perceptron()
clf.fit(X_train, Y_train)

# Evaluate the training of the classifier based on the accuracy of our Classifier
clf.score(X_train, Y_train)

# Predict the classes for our test subset
Y_pred = clf.predict(X_test)
# Evaluate the predictions on the test dataset with a confusion matrix
confusion_matrix(Y_test, Y_pred)

# Print a classification report for our predictions
print(classification_report(Y_test, Y_pred))