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

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			stemmed tokens representing a sentence
		"""

		reducedText = []
		for sentence in text:
			reducedText.append([self.porter_stemmer.stem(word) for word in sentence])

		return reducedText

	def wordnetLemmatizer(self, text):
		"""
		Inflection Reduction using WordNet Lemmatizer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			lemmatized tokens representing a sentence
		"""

		reducedText = []
		for sentence in text:
			reducedText.append([self.wordnet_lemmatizer.lemmatize(word) for word in sentence])

		return reducedText

