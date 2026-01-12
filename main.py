import nltk
import re
import string  
# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

#input text
text = "My name is Nguyen Hong Phuong Nhu. My birthday is 04/12/2005. I am 20 years old. I am a student at HUFLIT university. I live in Tan Phu district. My email is nhutina4112005@gmail.com."

print("Original Text:")
print(text) 

#tokenization
tokens = word_tokenize(text)
print("\nTokens:")
print(tokens)

#lowercasing
lower_tokens = [token.lower() for token in tokens]
print("\nLowercased Tokens:")
print(lower_tokens)

#stop word removal
stop_words = set(stopwords.words('english'))
filtered_tokens = [token for token in lower_tokens if token not in stop_words]
print("\nFiltered Tokens (Stop Words Removed):")
print(filtered_tokens)

#punctuation removal
punctuation_removed_tokens = [token for token in filtered_tokens if token not in string.punctuation]
print("\nPunctuation Removed Tokens:")
print(punctuation_removed_tokens)

#stemming
stemmer = PorterStemmer()
stemmed_tokens = [stemmer.stem(token) for token in punctuation_removed_tokens]
print("\nStemmed Tokens:") 
print(stemmed_tokens)

#lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_removed_tokens]
print("\nLemmatized Tokens:")
print(lemmatized_tokens)

#text normalization function
def normalize_text(input_text):
    # Tokenization
    tokens = word_tokenize(input_text)
    
    # Lowercasing
    lower_tokens = [token.lower() for token in tokens]
    
    # Stop word removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in lower_tokens if token not in stop_words]
    
    # Punctuation removal
    punctuation_removed_tokens = [token for token in filtered_tokens if token not in string.punctuation]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in punctuation_removed_tokens]
    
    return lemmatized_tokens
