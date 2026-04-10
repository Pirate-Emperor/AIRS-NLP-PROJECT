from util import *

from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer


class InflectionReduction:

	def __init__(self):
		self.porter_stemmer = PorterStemmer()
		self.wordnet_lemmatizer = WordNetLemmatizer()

	def porterStemmer(self, text):
		"""
		Inflection Reduction using Porter Stemmer

