# Create an integer variable 
CustomerAge = 38

# Find the type of the variable CustomerAge,using the type() function
type(CustomerAge)

# Create a float variable 
CustomerAgeDec = 38.0

# Find the type of the variable CustomerAgeDec, using the type() function 
type(CustomerAgeDec)

# Create a string variable
CustomerName = 'Faridah'
CustomerName = "Faridah"

# Create a list variable with the names of our new customers
NewCustomers= ['Faridah', 'Guowei', 'Margh']

# Retrieve the first element of the list ‘NewCustomers’
NewCustomers[0]

# Create a list variable with the balance of each new customer in US dollars as integers
NewCustomersBalance = [4000, 5000, 6000]

# Create a list variable with the balance of each new customer in US dollars as floats
NewCustomersBalanceFloat = [4000., 5000., 6000.]

# Create three variables, one with customer’s name, one with customer’s age, and one for the city in which the account was opened
CustomerName = 'Faridah'
CustomerAge = 38
AccountBranch = 'London'

# Print these variables
print(CustomerName, CustomerAge, AccountBranch)

# Print these variables with extra text for clarity
print('Customer’s name is', CustomerName, '. They are ', CustomerAge,
      'years old. Their account was opened in our branch located in',
      AccountBranch,'.')

# Create a list variable with three elements, one with customer’s name, one with customer’s age
# and one for the city in which the account was opened
CustomerDetails= ['Faridah', 38, 'London']

# Print these list elements with extra text for clarity
print('Customer’s name is', CustomerDetails[0],
      '. They are ', CustomerDetails[1],
      'years old. Their account was opened '
      'in our branch located in', CustomerDetails[2], '.')