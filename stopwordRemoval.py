from util import *

import nltk
from nltk.corpus import stopwords
from collections import defaultdict
import string

MODE = 1  # 0 means punctuation marks are not removed (not included in stopwords list) while 1 means it gets included in stopword list
class StopwordRemoval():

	def __init__(self):
		self.custom_stopwords = set() # To be used for storing stopwords obtained from custom method 
		try:
			if (MODE==0):
				self.stop_words = set(stopwords.words('english'))
			else:
				self.stop_words = set(stopwords.words('english')).union(set(string.punctuation))
		except LookupError:
			nltk.download('stopwords')
			if (MODE==0):
				self.stop_words = set(stopwords.words('english'))
			else:
				self.stop_words = set(stopwords.words('english')).union(set(string.punctuation))
		
	def fromList(self, text):
		"""
		Stopword removal using NLTK corpus

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence with stopwords removed
		"""

		stopwordRemovedText = []
		for sentence in text: stopwordRemovedText.append([word for word in sentence if word.lower() not in self.stop_words]) # Remove words that are found in the NLTK english stopword list
		return stopwordRemovedText

	def buildCustomStopwords(self, corpus, threshold=0.75, print_analysis=False, log_file_path="stopword_report.txt"):
		"""
		Analyzes the entire corpus to build a custom stopword list based on Document Frequency. Stores the resulting stopwords in the class variable `self.custom_stopwords`. 
		It should only be called once (otherwise will use more compuation power than required)
		Parameters
		----------
		corpus : list
			A list of documents. Each document is a list of sentences, and each sentence is a list of tokens.
		threshold : float, optional
			The frequency threshold (0.75 means 75%). Defaults to 0.75.
		print_analysis : bool, optional
			If True, prints a summarized comparison report to the screen and logs the detailed word lists to a .txt file. Defaults to False.
		log_file_path : str, optional
			The file path where the detailed stopword analysis report will be saved.
		"""
		df = defaultdict(int)
		num_docs = len(corpus)

		# To calculate Document Frequency (DF) for every unique term in the corpus
		for doc in corpus:
			unique_words_in_doc = set()
			for sentence in doc: # document is a list of sentences
				for word in sentence:
					unique_words_in_doc.add(word.lower())
			
			# inc DF for each unique word found in this doc
			for word in unique_words_in_doc:
				df[word] += 1
		cutoff_count = num_docs * threshold # cutoff threshold based on the corpus size

		# words exceeding the threshold forms the custom stopword list
		self.custom_stopwords = set(word for word, count in df.items() if count > cutoff_count)

		# To compare with NLTK if requested and log the report (in a separate .txt file than the one after stopword removal)
		if print_analysis:
			overlap = self.custom_stopwords.intersection(self.stop_words)
			custom_only = self.custom_stopwords - self.stop_words
			nltk_only = self.stop_words - self.custom_stopwords
			
			# use for printing/logging
			print(f"Total Custom Stopwords Identified : {len(self.custom_stopwords)}")
			print(f"Total NLTK Stopwords              : {len(self.stop_words)}")
			print(f"Overlap between both lists        : {len(overlap)}")
			print(f"Words in Custom List but NOT in NLTK ({len(custom_only)}):")
			print(f"Words in NLTK but NOT in Custom List ({len(nltk_only)}):")
			print(f"(Detailed word lists logged to: {log_file_path})")

			# logging
			if log_file_path:
				with open(log_file_path, 'w', encoding='utf-8') as f:
					f.write(f"Total Custom Stopwords Identified : {len(self.custom_stopwords)}\n")
					f.write(f"Total NLTK Stopwords              : {len(self.stop_words)}\n")
					f.write(f"Overlap between both lists        : {len(overlap)}\n")
					f.write(f"Words in Custom List but NOT in NLTK ({len(custom_only)}):\n")
					f.write(str(sorted(list(custom_only))) + "\n")
					f.write(f"Words in NLTK but NOT in Custom List ({len(nltk_only)}):\n")
					f.write(str(sorted(list(nltk_only))) + "\n")

	def bottomUp(self, text):
		"""
		Stopword removal using the proposed approach (Document Frequency Thresholding)

		Parameters
		----------
		text : list
			A list of lists representing a single document (sentences -> tokens).

		Returns
		-------
		list
			The input document with the data-driven stopwords removed.
		"""
		if not self.custom_stopwords:
			print("Warning: Custom stopword list is empty.")

		stopwordRemovedText = []
		# This remove words that are found in the custom stopword list
		for sentence in text:
			stopwordRemovedText.append([word for word in sentence if word.lower() not in self.custom_stopwords])
		return stopwordRemovedText

