import re
import string
import html

import emoji
import contractions
import nltk
import spacy

from textblob import TextBlob
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from langchain_community.document_loaders import TextLoader


class TextNormalizer:
    """Text normalization toolkit with 12 methods."""

    MENU = """
    ===== TEXT NORMALIZATION =====

    1.  Lowercase and Strip
    2.  Remove Extra Spaces
    3.  Remove URLs
    4.  Remove HTML Tags
    5.  Remove Special Characters
    6.  Remove Duplicate Paragraphs
    7.  Remove Emojis
    8.  Expand Contractions
    9.  Correct Spelling
    10. Remove Punctuation
    11. Lemmatization (NLTK)
    12. Lemmatization (spaCy)
    """

    def __init__(self, file_path="note.txt", encoding="utf-8"):
        # Load text file
        loader = TextLoader(file_path, encoding=encoding)
        documents = loader.load()
        self.data = documents[0].page_content

        # NLTK resources (downloaded only if missing)
        for pkg in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
            nltk.download(pkg, quiet=True)
        self.lemmatizer = WordNetLemmatizer()

        # spaCy model (loaded only when method 12 is used)
        self._nlp = None

    # 1. Lowercase and Strip
    def lowercase_strip(self, data):
        return data.lower().strip()

    # 2. Remove Extra Spaces
    def remove_extra_spaces(self, data):
        return re.sub(r'\s+', ' ', data).strip()

    # 3. Remove URLs
    def remove_urls(self, data):
        return re.sub(
            r'https?://\S+|www\.\S+|\b[\w-]+(?:\.[\w-]+)+(?:/\S*)?',
            ' ',
            data
        )

    # 4. Remove HTML Tags
    def remove_html(self, data):
        data = re.sub(r'<[^>]+>', ' ', data)
        return html.unescape(data)

    # 5. Remove Special Characters
    def remove_special_characters(self, data):
        return re.sub(r'[^a-z0-9. ]', ' ', data.lower())

    # 6. Remove Duplicate Paragraphs
    def remove_duplicate_paragraphs(self, data):
        paragraphs = re.split(r'\n\s*\n', data)
        unique = []
        for text in paragraphs:
            text = text.strip()
            if text and text not in unique:
                unique.append(text)
        return '\n\n'.join(unique)

    # 7. Remove Emojis
    def remove_emojis(self, data):
        return emoji.replace_emoji(data, ' ')

    # 8. Expand Contractions
    def expand_contractions(self, data):
        return contractions.fix(data)

    # 9. Correct Spelling
    def correct_spelling(self, data):
        return str(TextBlob(data).correct())

    # 10. Remove Punctuation
    def remove_punctuation(self, data):
        return re.sub(f'[{re.escape(string.punctuation)}]', ' ', data)

    # 11. Lemmatization (NLTK)
    def lemmatize_nltk(self, data):
        tokens = word_tokenize(data)
        lemmas = []
        for token in tokens:
            lemma = self.lemmatizer.lemmatize(token)
            print(f"{token} -----> {lemma}")
            lemmas.append(lemma)
        return ' '.join(lemmas)

    # 12. Lemmatization (spaCy)
    def lemmatize_spacy(self, data):
        if self._nlp is None:
            self._nlp = spacy.load("en_core_web_sm")
        doc = self._nlp(data)
        lemmas = []
        for token in doc:
            print(f"{token.text} {token.lemma_}")
            lemmas.append(token.lemma_)
        return ' '.join(lemmas)

    def get_method(self, choice):
        methods = {
            '1': self.lowercase_strip,
            '2': self.remove_extra_spaces,
            '3': self.remove_urls,
            '4': self.remove_html,
            '5': self.remove_special_characters,
            '6': self.remove_duplicate_paragraphs,
            '7': self.remove_emojis,
            '8': self.expand_contractions,
            '9': self.correct_spelling,
            '10': self.remove_punctuation,
            '11': self.lemmatize_nltk,
            '12': self.lemmatize_spacy,
        }
        return methods.get(choice)

    def run(self):
        print(self.MENU)

        # Ask once, apply one method, then stop
        choice = input("Which method (1-12) do you want to apply? ").strip()

        method = self.get_method(choice)
        if method is None:
            print("Invalid choice!")
        else:
            result = method(self.data)

            print("\n========== RESULT ==========")
            print(result)
            print("============================")

        print("Program Terminated!")

if __name__ == "__main__":
    print("Text Normalizer module ready!")