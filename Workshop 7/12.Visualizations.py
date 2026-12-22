# Dataset Decription
# ID: ID of each client
# LIMIT_BAL: Amount of given credit in NT dollars(includes individual and family / supplementary credit)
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

# Filter warnings in our console (NOT ADVISABLE, a bug in the pandas latest version creates excessive warnings)
import warnings
warnings.filterwarnings("ignore")

# Read the scores csv
dfscores = pd.read_csv('Workshop 7//scores.csv')

# Print the dataset
print(dfscores)

# Read the scores normalised csv
dfscores_norm = pd.read_csv('Workshop 7//scores_norm.csv')

# Print the dataset
dfscores_norm

# Plot a line plot of the achieved accuracy for dataframe dfscores
plt.plot(dfscores['accuracy'])
# Add a title to the plot
plt.title('Accuracy per Fold, initial model')
# Add a label to Y axis
plt.ylabel('Accuracy')
# Add a label to X axis
plt.xlabel('Fold')
# Show the plot
plt.show()

# Plot a line plot of the achieved accuracy for dataframe dfscores_norm
plt.plot(dfscores_norm['accuracy'])
# Add a title to the plot
plt.title('Accuracy per Fold, normalised model')
# Add a label to Y axis
plt.ylabel('Accuracy')
# Add a label to X axis
plt.xlabel('Fold')
# Show the plot
plt.show()

# Plot a line plot of the achieved accuracy for dataframe dfscores
plt.plot(dfscores['accuracy'])
# Add a line plot of the achieved accuracy for dataframe dfscores_norm
plt.plot(dfscores_norm['accuracy'])
# Add a title to the plot
plt.title('Accuracy per Fold')
# Add a label to Y axis
plt.ylabel('Accuracy')
# Add a label to X axis
plt.xlabel('Fold')
# Add a legend to the plot
plt.legend(['Initial', 'Normalised'])
# Show the plot
plt.show()

# Bar plot with a single bar per fold
# Plot a bar plot of the achieved loss for dataframe dfscores
plt.bar(dfscores['fold'],dfscores['loss'])
# Add a bar plot of the achieved loss for dataframe dfscores_norm
plt.bar(dfscores_norm['fold'],dfscores_norm['loss'])
# Add a title to the plot
plt.title('Loss per Fold')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Fold')
# Add a legend to the plot
plt.legend(['Initial', 'Normalised'])
# Show the plot
plt.show()

# Bar plot with two separate bars per fold
# Plot a bar plot of the achieved loss for dataframe dfscores
plt.bar(dfscores['fold']-.2,dfscores['loss'], width = 0.4)
# Add a bar plot of the achieved loss for dataframe dfscores_norm
plt.bar(dfscores_norm['fold']+.2,dfscores_norm['loss'], width = 0.4)
# Add a title to the plot
plt.title('Loss per Fold')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Fold')
# Add a legend to the plot
plt.legend(['Initial', 'Normalised'])
# Show the plot
plt.show()

#START HERE

# Read the default csv
df = pd.read_csv('Workshop 7//default.csv')

# Box plot of a single IQR ranges with pyplot (you can have better illustrations with seaborn)
# Plot a bar plot of the achieved loss for dataframe dfscores
plt.boxplot(df['age'])
# Add a title to the plot
plt.title('IQR range of Age')
# Add a label to Y axis
plt.ylabel('Age')
# Show the plot
plt.show()

# Box plot of IQR's of age per sex
# Plot a bar plot of the achieved loss for dataframe dfscores
plt.boxplot([
    df['age'][df['sex']==1],
    df['age'][df['sex']==2]
])
# Add a title to the plot
plt.title('IQR range of Age per Sex')
# Rename the x tick points
plt.xticks(
    [1,2],
    ['Male','Female']
)
# Add a label to Y axis
plt.ylabel('Age')
# Show the plot
plt.show()

# Box plot of IQR's of Limit Balance per sex
# Plot a bar plot of the achieved loss for dataframe dfscores
plt.boxplot([
            df['limitbal'][df['sex']==1],
            df['limitbal'][df['sex']==2]
             ])
# Add a title to the plot
plt.title('IQR range of Limit Balance per Sex')
# Rename the x tick points
plt.xticks([1,2],['Male','Female'])
# Add a label to Y axis
plt.ylabel('Limit Balance')
# Show the plot
plt.show()

# Plot a Histogram plot of the values in the Age column
plt.hist(df['age'],bins=100)
# Add a title to the plot
plt.title('Age Histogram Plot')
# Add a label to X axis
plt.xlabel('Age')
# Add a label to Y axis
plt.ylabel('Number of Customers')
# Show the plot
plt.show()

# Plot a Density plot of the values in the Age column
df['age'].plot.kde()
# Add a title to the plot
plt.title('Age Density Plot')
# Add a label to X axis
plt.xlabel('Age')
# Add a label to Y axis
plt.ylabel('Percentage of Customers')
# Show the plot
plt.show()

# Plot a Density plot of the values in the Age column per sex
df['age'][df['sex']==1].plot.kde()
df['age'][df['sex']==2].plot.kde()
# Add a title to the plot
plt.title('Age Density Plot')
# Add a label to X axis
plt.xlabel('Age')
# Add a label to Y axis
plt.ylabel('Percentage of Customers')
# Add a legend to the plot
plt.legend(['Male','Female'])
# Show the plot
plt.show()

# Let's reduce our dataset before we draw the correlation matrix
df = df[
    ['age','limitbal','sex','education','marriage','default']
]

# Draw the correlation matrix plot
plt.matshow(df.corr())
# Add a title
plt.title('Correlation Matrix')
# Rename the x tick points
plt.xticks([0,1,2,3,4,5],
           ['age','limitbal','sex','education','marriage','default'],
           rotation=15)
# Rename the x tick points
plt.yticks([0,1,2,3,4,5], ['age','limitbal','sex','education','marriage','default'])
# Add a colorbar on the right of the plot, also making sure it is the same size
plt.colorbar(fraction=0.046, pad=0.04)
# Show the plot
plt.show()

