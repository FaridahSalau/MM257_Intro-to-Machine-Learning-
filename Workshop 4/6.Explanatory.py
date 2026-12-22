# Initialize a variable with value 1
TestNum = 1

# Method one of increasing the value by one
TestNum = TestNum + 1

# Method two of increasing the value by one (Pythonic, short and does the job)
TestNum += 1

# Iterate over the elements of the list
for i in [0, 1, 2, 3]:
    # Print the current value of element i
    print(i)

# Create an enumerator
MockNum = 0

# Iterate over the elements of the list
for i in [0, 1, 2, 3]:
    # Print the current value of element i
    print('Value of i is:','i', ', with enumerator value:', MockNum)
    # Increase MockNum value by one
    MockNum += 1
