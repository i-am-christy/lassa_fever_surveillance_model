import re 
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

def split_camel_case(word):
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', word)


def clean_text(text): 
    if not isinstance(text, str): 
        return "" 
    #remove URLs, mentions, hashtags, camel case, and convert to lowercase
    text = re.sub(r'https?://\S+|www\.\S+', '', text) 
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text) 
    text = re.sub(r'#(\w+)', lambda m: split_camel_case(m.group(1)), text)
    text = text.lower() 
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\brt\b', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation)) 
    text = re.sub(r'\s+', ' ', text).strip() 

    #tokenize the text and remove stopwords
    word_tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    cleaned_tokens = [word for word in word_tokens if word not in stop_words]
    cleaned_text = " ".join(cleaned_tokens)
    return cleaned_text

