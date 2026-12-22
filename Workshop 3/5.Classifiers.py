# Import required packages
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.linear_model import Perceptron
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from sklearn.model_selection import train_test_split

# Filter warnings in our console (NOT ADVISABLE, a bug in the pandas latest version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Create a small sample dataframe
df = pd.DataFrame({
    'Date': ["1 Jan.", "2 Jan.", "3 Jan.", "4 Jan.", "5 Jan."],
    'Humidity': [.93, .49, .79, .65, .90],
    'Pressure': [999.7, 1015.5, 1031.1, 984.9, 975.2],
    'Rain': [1, 0, 0, 1, 1]
})

# TODO QUIZ 1
# Which features will we include in our classifier?

# Plot our data points coloured by the occurrence of rain or not
sns.lmplot(x="Humidity", y="Pressure", data=df,
           ci=None, scatter=False, line_kws={'color': 'red'})
sns.scatterplot(x="Humidity", y="Pressure", hue='Rain', data=df)
plt.show()

# Select only the columns of features
X = df[
    ['Humidity', 'Pressure']
]

# Select the column of prediction class
Y = df['Rain']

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
confusion_matrix(Y_test,Y_pred)

# Print a classification report for our predictions
print(classification_report(Y_test,Y_pred))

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
