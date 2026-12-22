# Import required packages
import pandas as pd

# Read the dataset
df = pd.read_csv('Workshop 3//cars.csv')

# Print the dataset
df

# Print the 1st row of the dataframe
df.iloc[0]

# TODO QUIZ 1
# Print the second row of our dataframe
df.iloc[1]

# Store the dictionary to a variable
fdict = pd.factorize(df['model'])

# Convert string to numbers with pandas
df['model'] = pd.factorize(df['model'])[0]

# Retrieve the name of model factorized as '10'.
fdict[1][10]

# TODO QUIZ 2
# Retrieve the name of model factorized as '8'.
fdict[1][8]