# Import required packages
import pickle
from sys import getsizeof
import keras
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.layers import *
from keras.models import Model
from sklearn.model_selection import *
import warnings

# Filter warnings in our console (NOT ADVISABLE,
# a bug in the pandas latest version creates excessive warnings)
warnings.filterwarnings("ignore")

# Read the diabetes csv
df = pd.read_csv('Workshop 8//imdbsmall.csv')

# Print the dataset
df

# Print the 1st row
df.iloc[0]

# TODO Remove Numbers
# Only keep letters, remove punctuation, other characters and numbers
df['review'] = df['review'].str.replace('[^a-zA-Z]', ' ')

# TODO Remove Punctuation
# .translate(str.maketrans('', '', string.punctuation))

# TODO Lowercase
# Convert all letters to lowercase
df['review'] = df['review'].str.lower()

# TODO Stop Word removal
# Store the stop words in a variable, named stpwrds
stpwrds = ["0o", "0s", "3a", "3b", "3d", "6b", "6o", "a", "a1", "a2", "a3", "a4", "ab", "able", "about", "above", "abst",
          "ac", "accordance", "according", "accordingly", "across", "act", "actually", "ad", "added", "adj", "ae", "af",
          "affected", "affecting", "affects", "after", "afterwards", "ag", "again", "against", "ah", "ain", "ain't",
          "aj", "al", "all", "allow", "allows", "almost", "alone", "along", "already", "also", "although", "always",
          "am", "among", "amongst", "amoungst", "amount", "an", "and", "announce", "another", "any", "anybody",
          "anyhow", "anymore", "anyone", "anything", "anyway", "anyways", "anywhere", "ao", "ap", "apart", "apparently",
          "appear", "appreciate", "appropriate", "approximately", "ar", "are", "aren", "arent", "aren't", "arise",
          "around", "as", "a's", "aside", "ask", "asking", "associated", "at", "au", "auth", "av", "available", "aw",
          "away", "awfully", "ax", "ay", "az", "b", "b1", "b2", "b3", "ba", "back", "bc", "bd", "be", "became",
          "because", "become", "becomes", "becoming", "been", "before", "beforehand", "begin", "beginning",
          "beginnings", "begins", "behind", "being", "believe", "below", "beside", "besides", "best", "better",
          "between", "beyond", "bi", "bill", "biol", "bj", "bk", "bl", "bn", "both", "bottom", "bp", "br", "brief",
          "briefly", "bs", "bt", "bu", "but", "bx", "by", "c", "c1", "c2", "c3", "ca", "call", "came", "can", "cannot",
          "cant", "can't", "cause", "causes", "cc", "cd", "ce", "certain", "certainly", "cf", "cg", "ch", "changes",
          "ci", "cit", "cj", "cl", "clearly", "cm", "c'mon", "cn", "co", "com", "come", "comes", "con", "concerning",
          "consequently", "consider", "considering", "contain", "containing", "contains", "corresponding", "could",
          "couldn", "couldnt", "couldn't", "course", "cp", "cq", "cr", "cry", "cs", "c's", "ct", "cu", "currently",
          "cv", "cx", "cy", "cz", "d", "d2", "da", "date", "dc", "dd", "de", "definitely", "describe", "described",
          "despite", "detail", "df", "di", "did", "didn", "didn't", "different", "dj", "dk", "dl", "do", "does",
          "doesn", "doesn't", "doing", "don", "done", "don't", "down", "downwards", "dp", "dr", "ds", "dt", "du", "due",
          "during", "dx", "dy", "e", "e2", "e3", "ea", "each", "ec", "ed", "edu", "ee", "ef", "effect", "eg", "ei",
          "eight", "eighty", "either", "ej", "el", "eleven", "else", "elsewhere", "em", "empty", "en", "end", "ending",
          "enough", "entirely", "eo", "ep", "eq", "er", "es", "especially", "est", "et", "et-al", "etc", "eu", "ev",
          "even", "ever", "every", "everybody", "everyone", "everything", "everywhere", "ex", "exactly", "example",
          "except", "ey", "f", "f2", "fa", "far", "fc", "few", "ff", "fi", "fifteen", "fifth", "fify", "fill", "find",
          "fire", "first", "five", "fix", "fj", "fl", "fn", "fo", "followed", "following", "follows", "for", "former",
          "formerly", "forth", "forty", "found", "four", "fr", "from", "front", "fs", "ft", "fu", "full", "further",
          "furthermore", "fy", "g", "ga", "gave", "ge", "get", "gets", "getting", "gi", "give", "given", "gives",
          "giving", "gj", "gl", "go", "goes", "going", "gone", "got", "gotten", "gr", "greetings", "gs", "gy", "h",
          "h2", "h3", "had", "hadn", "hadn't", "happens", "hardly", "has", "hasn", "hasnt", "hasn't", "have", "haven",
          "haven't", "having", "he", "hed", "he'd", "he'll", "hello", "help", "hence", "her", "here", "hereafter",
          "hereby", "herein", "heres", "here's", "hereupon", "hers", "herself", "hes", "he's", "hh", "hi", "hid", "him",
          "himself", "his", "hither", "hj", "ho", "home", "hopefully", "how", "howbeit", "however", "how's", "hr", "hs",
          "http", "hu", "hundred", "hy", "i", "i2", "i3", "i4", "i6", "i7", "i8", "ia", "ib", "ibid", "ic", "id", "i'd",
          "ie", "if", "ig", "ignored", "ih", "ii", "ij", "il", "i'll", "im", "i'm", "immediate", "immediately",
          "importance", "important", "in", "inasmuch", "inc", "indeed", "index", "indicate", "indicated", "indicates",
          "information", "inner", "insofar", "instead", "interest", "into", "invention", "inward", "io", "ip", "iq",
          "ir", "is", "isn", "isn't", "it", "itd", "it'd", "it'll", "its", "it's", "itself", "iv", "i've", "ix", "iy",
          "iz", "j", "jj", "jr", "js", "jt", "ju", "just", "k", "ke", "keep", "keeps", "kept", "kg", "kj", "km", "know",
          "known", "knows", "ko", "l", "l2", "la", "largely", "last", "lately", "later", "latter", "latterly", "lb",
          "lc", "le", "least", "les", "less", "lest", "let", "lets", "let's", "lf", "like", "liked", "likely", "line",
          "little", "lj", "ll", "ll", "ln", "lo", "look", "looking", "looks", "los", "lr", "ls", "lt", "ltd", "m", "m2",
          "ma", "made", "mainly", "make", "makes", "many", "may", "maybe", "me", "mean", "means", "meantime",
          "meanwhile", "merely", "mg", "might", "mightn", "mightn't", "mill", "million", "mine", "miss", "ml", "mn",
          "mo", "more", "moreover", "most", "mostly", "move", "mr", "mrs", "ms", "mt", "mu", "much", "mug", "must",
          "mustn", "mustn't", "my", "myself", "n", "n2", "na", "name", "namely", "nay", "nc", "nd", "ne", "near",
          "nearly", "necessarily", "necessary", "need", "needn", "needn't", "needs", "neither", "never", "nevertheless",
          "new", "next", "ng", "ni", "nine", "ninety", "nj", "nl", "nn", "no", "nobody", "non", "none", "nonetheless",
          "noone", "nor", "normally", "nos", "not", "noted", "nothing", "novel", "now", "nowhere", "nr", "ns", "nt",
          "ny", "o", "oa", "ob", "obtain", "obtained", "obviously", "oc", "od", "of", "off", "often", "og", "oh", "oi",
          "oj", "ok", "okay", "ol", "old", "om", "omitted", "on", "once", "one", "ones", "only", "onto", "oo", "op",
          "oq", "or", "ord", "os", "ot", "other", "others", "otherwise", "ou", "ought", "our", "ours", "ourselves",
          "out", "outside", "over", "overall", "ow", "owing", "own", "ox", "oz", "p", "p1", "p2", "p3", "page",
          "pagecount", "pages", "par", "part", "particular", "particularly", "pas", "past", "pc", "pd", "pe", "per",
          "perhaps", "pf", "ph", "pi", "pj", "pk", "pl", "placed", "please", "plus", "pm", "pn", "po", "poorly",
          "possible", "possibly", "potentially", "pp", "pq", "pr", "predominantly", "present", "presumably",
          "previously", "primarily", "probably", "promptly", "proud", "provides", "ps", "pt", "pu", "put", "py", "q",
          "qj", "qu", "que", "quickly", "quite", "qv", "r", "r2", "ra", "ran", "rather", "rc", "rd", "re", "readily",
          "really", "reasonably", "recent", "recently", "ref", "refs", "regarding", "regardless", "regards", "related",
          "relatively", "research", "research-articl", "respectively", "resulted", "resulting", "results", "rf", "rh",
          "ri", "right", "rj", "rl", "rm", "rn", "ro", "rq", "rr", "rs", "rt", "ru", "run", "rv", "ry", "s", "s2", "sa",
          "said", "same", "saw", "say", "saying", "says", "sc", "sd", "se", "sec", "second", "secondly", "section",
          "see", "seeing", "seem", "seemed", "seeming", "seems", "seen", "self", "selves", "sensible", "sent",
          "serious", "seriously", "seven", "several", "sf", "shall", "shan", "shan't", "she", "shed", "she'd", "she'll",
          "shes", "she's", "should", "shouldn", "shouldn't", "should've", "show", "showed", "shown", "showns", "shows",
          "si", "side", "significant", "significantly", "similar", "similarly", "since", "sincere", "six", "sixty",
          "sj", "sl", "slightly", "sm", "sn", "so", "some", "somebody", "somehow", "someone", "somethan", "something",
          "sometime", "sometimes", "somewhat", "somewhere", "soon", "sorry", "sp", "specifically", "specified",
          "specify", "specifying", "sq", "sr", "ss", "st", "still", "stop", "strongly", "sub", "substantially",
          "successfully", "such", "sufficiently", "suggest", "sup", "sure", "sy", "system", "sz", "t", "t1", "t2", "t3",
          "take", "taken", "taking", "tb", "tc", "td", "te", "tell", "ten", "tends", "tf", "th", "than", "thank",
          "thanks", "thanx", "that", "that'll", "thats", "that's", "that've", "the", "their", "theirs", "them",
          "themselves", "then", "thence", "there", "thereafter", "thereby", "thered", "therefore", "therein",
          "there'll", "thereof", "therere", "theres", "there's", "thereto", "thereupon", "there've", "these", "they",
          "theyd", "they'd", "they'll", "theyre", "they're", "they've", "thickv", "thin", "think", "third", "this",
          "thorough", "thoroughly", "those", "thou", "though", "thoughh", "thousand", "three", "throug", "through",
          "throughout", "thru", "thus", "ti", "til", "tip", "tj", "tl", "tm", "tn", "to", "together", "too", "took",
          "top", "toward", "towards", "tp", "tq", "tr", "tried", "tries", "truly", "try", "trying", "ts", "t's", "tt",
          "tv", "twelve", "twenty", "twice", "two", "tx", "u", "u201d", "ue", "ui", "uj", "uk", "um", "un", "under",
          "unfortunately", "unless", "unlike", "unlikely", "until", "unto", "uo", "up", "upon", "ups", "ur", "us",
          "use", "used", "useful", "usefully", "usefulness", "uses", "using", "usually", "ut", "v", "va", "value",
          "various", "vd", "ve", "ve", "very", "via", "viz", "vj", "vo", "vol", "vols", "volumtype", "vq", "vs", "vt",
          "vu", "w", "wa", "want", "wants", "was", "wasn", "wasnt", "wasn't", "way", "we", "wed", "we'd", "welcome",
          "well", "we'll", "well-b", "went", "were", "we're", "weren", "werent", "weren't", "we've", "what", "whatever",
          "what'll", "whats", "what's", "when", "whence", "whenever", "when's", "where", "whereafter", "whereas",
          "whereby", "wherein", "wheres", "where's", "whereupon", "wherever", "whether", "which", "while", "whim",
          "whither", "who", "whod", "whoever", "whole", "who'll", "whom", "whomever", "whos", "who's", "whose", "why",
          "why's", "wi", "widely", "will", "willing", "wish", "with", "within", "without", "wo", "won", "wonder",
          "wont", "won't", "words", "world", "would", "wouldn", "wouldnt", "wouldn't", "www", "x", "x1", "x2", "x3",
          "xf", "xi", "xj", "xk", "xl", "xn", "xo", "xs", "xt", "xv", "xx", "y", "y2", "yes", "yet", "yj", "yl", "you",
          "youd", "you'd", "you'll", "your", "youre", "you're", "yours", "yourself", "yourselves", "you've", "yr", "ys",
          "yt", "z", "zero", "zi", "zz"]

# Apply a list comprehension to the whole column of reviews
df['review'] = df['review'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in (stpwrds)])
)

# TODO Lemmatize
# For this process we will use the WordNetLemmatizer and the WhitespaceTokenizer
# We store each in its own variable
lemmatizer = nltk.stem.WordNetLemmatizer()
w_tokenizer = nltk.tokenize.WhitespaceTokenizer()

# Define our own lemmatize function, which we will call lemmatize_text
def lemmatize_text(text):
    return ' '.join([lemmatizer.lemmatize(w) for w in w_tokenizer.tokenize(text)])

# Apply our function to every entry in the review column
df['review'] = df['review'].apply(lemmatize_text)

# TODO Filtering (a bit more advanced)
# Remove terms that appear very few times throughout the text
# There are advanced methods that we can do this, such as Term Frequency-Inverse Document Frequency

# TODO OneHotEncoding
# Create a list of all unique strings in our dataset
single_terms = ' '.join(df['review'].values.tolist()).split(' ')

# Initialize an empty dataframe
dfonehot=pd.DataFrame()

# creating new column for each value in unique_values
for term in single_terms:
    dfonehot[f'{term}'] = 0

# Populate the rows where the term appear in the review
for idx, row in df.iterrows():
    for number in row['review'].split(' '):
        dfonehot.loc[idx, f'{number}'] = 1

# Fill the empty cells
dfonehot = dfonehot.fillna(0)

# We have 88936 single terms but 15282 columns, why?

# Let us check the size it takes in memory
# Get the size of dfonehot in Megabytes
getsizeof(dfonehot)/10e6
# 12.23MB

# TODO Bag of Words
# Retrieve the number of unique terms in the dataset
score = df['review'].str.split().explode().value_counts()
# Retrieve the number of terms per review
count = df['review'].str.split().str.len()

# Keep only the values of the review column
X = df['review'].values

# We need the number of unique terms
max_words = len(score)
# The review with the highest number of words
max_len = count.max()

# We initialize a tokenizer with maximum words equal to the number of unique terms
tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=max_words, lower=True)
# We fit that tokenizer to our data
tokenizer.fit_on_texts(X)
# We save these vectors
X = tokenizer.texts_to_sequences(X)
# We add zeroes to every sentence that is smaller than the maximum length sentence.
X = tf.keras.preprocessing.sequence.pad_sequences(X, maxlen=max_len)

# Let us check the size it takes in memory
# Get the size of X in Megabytes
getsizeof(X)/10e6
# 0.18MB

# TODO Prepare Y
Y = df['sentiment']
# Replace 'positive' with 1
Y[Y=='positive']=1
# Replace 'negative' with 0
Y[Y=='negative']=0

# Set X and Y as matrices of float values
X = np.asarray(X).astype('float32')
Y = np.asarray(Y).astype('float32')

# Ten-fold Cross Validation Split
# We want 10 splits, at a set starting point
kfold = KFold(n_splits=10, shuffle=True, random_state=0)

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
    input = Input(shape=(max_len,))
    # Define the embedding size
    embedding = Embedding(max_words, max_len)(input)
    # Define the Simple Reccurent layer and the number of RNN cells (hidden units), and what will be fed into the layer
    rnn = SimpleRNN(10)(embedding)
    # Define the number of final activation neurons, and what will be fed into the layer
    output = Dense(1)(rnn)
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
    history_RNN = model.fit(X[train], Y[train], epochs=10, batch_size=8, verbose=2, validation_split=0.11)
    # Evaluate our model in the test subset
    scores_RNN = model.evaluate(X[test], Y[test], verbose=1)
    # Add the scores as a new row to our df_scores
    df_scores.loc[len(df_scores.index)] = ['RNN', FoldNum, scores_RNN[0], scores_RNN[1]]
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum, 'is complete.')
    # Increase FoldNum value by one
    FoldNum += 1
    break

# Save the tokenizer
with open('Week8//tokenizer.pickle', 'wb') as handle:
     pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Save the model
model.save('Week8//RNN')


# Enumarator to be used inside the loop for reporting
FoldNum = 1

# Loop through each fold
for train, test in kfold.split(X, Y):
    # Define the input, with the number of features
    input = Input(shape=(max_len,))
    # Define the embedding size
    embedding = Embedding(max_words, max_len)(input)
    # Define the Simple Reccurent layer and the number of RNN cells (hidden units), and what will be fed into the layer
    lstm = LSTM(10)(embedding)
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
    history_LSTM = model.fit(X[train], Y[train], epochs=10, batch_size=16, verbose=2, validation_split=0.11)
    # Evaluate our model in the test subset
    scores_LSTM = model.evaluate(X[test], Y[test], verbose=1)
    # Add the scores as a new row to our df_scores
    df_scores.loc[len(df_scores.index)] = ['LSTM', FoldNum, scores_LSTM[0], scores_LSTM[1]]
    # Print the number of fold we are currently fitting
    print('Fold:',FoldNum, 'is complete.')
    # Increase FoldNum value by one
    FoldNum += 1

# Save the tokenizer
with open('Week8//tokenizer.pickle', 'wb') as handle:
     pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

# Save the model
model.save('Week8//LSTM')

# Clear the keras graph from memory, before we train another model
keras.backend.clear_session()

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

# Plot the training loss values per epoch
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
print('The average RNN model testing accuracy was:', df_scores['Accuracy'][df_scores['Model']=='NN'].mean())
# Print the average LSTM testing accuracy scores
print('The average LSTM model testing accuracy was:', df_scores['Accuracy'][df_scores['Model']=='LSTM'].mean())

# Print the mean difference of testing accuracy
print('On average LSTM model was better than RNN model by:',
      df_scores['Accuracy'][df_scores['Model']=='LSTM'].mean()- df_scores['Accuracy'][df_scores['Model']=='NN'].mean())

# Plot the Testing Loss per fold for each Model
# Add the RNN line to the plot
plt.plot(df_scores['Fold'][df_scores['Model']=='RNN'],
         df_scores['Accuracy'][df_scores['Model']=='RNN'])
# Add the LSTM line to the plot
plt.plot(df_scores['Fold'][df_scores['Model']=='LSTM'],
         df_scores['Accuracy'][df_scores['Model']=='LSTM'])
# Add a title to the plot
plt.title('NN vs LSTM Model Testing Accuracy per Fold')
# Add a label to Y axis
plt.ylabel('Loss')
# Add a label to X axis
plt.xlabel('Fold')
# Add a legend to the plot
plt.legend(['RNN', 'LSTM'])
plt.show()
