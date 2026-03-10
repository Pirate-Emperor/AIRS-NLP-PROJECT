from util import *
import math
import numpy as np
import time
import os
import json




PIPELINE_START_TIME = time.time()



import matplotlib
matplotlib.use('Agg')

from scipy.sparse import lil_matrix, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import networkx as nx

PIPELINE_START_TIME = time.time()

class InformationRetrievalPR():

	def __init__(self, use_spellcheck=False, pr_weight=0.2, damping=0.85, knn=10, use_ppr=False):
		"""
		Initialize the PageRank-based IR system.
		pr_weight: Weight given to the PageRank structural authority vs the VSM lexical score (0.0 to 1.0).
		damping: The PageRank damping factor (probability of clicking a link vs randomly teleporting).
		knn: Number of nearest neighbors to connect in the similarity graph to simulate citations.
		use_ppr: If True, computes query-specific Personalized PageRank using VSM scores as teleport bounds.
		"""
		self.use_spellcheck = use_spellcheck
		self.pr_weight = pr_weight
		self.damping = damping
		self.knn = knn
		self.use_ppr = use_ppr
		
		self.vocab = {}
		self.term_freqs = {}
		self.idf = {}
		self.docIDs = None
		self.X_tfidf = None
		self.doc_term_freqs = {} 
		
		
		self.graph = None
		self.global_pagerank_scores = {}
		self.global_pr_max = 1.0 

	def spell_correct(self, token):
		if token in self.vocab: return token
		candidates = [w for w in self.vocab.keys() if abs(len(w) - len(token)) <= 2]
		if not candidates: return token
		best_match = min(candidates, key=lambda w: (nltk.edit_distance(token, w), -self.term_freqs.get(w, 0)))
		if nltk.edit_distance(token, best_match) <= 2: return best_match
		return token

	def buildIndex(self, docs, docIDs):
		self.docIDs = docIDs
		N = len(docs)
		df = {}
		doc_term_freqs = []
		
		for idx, doc in enumerate(docs):
			docID = docIDs[idx]
			tf = {}
			for sentence in doc:
				for token in sentence:
					tf[token] = tf.get(token, 0) + 1
					self.term_freqs[token] = self.term_freqs.get(token, 0) + 1
			doc_term_freqs.append(tf)
			self.doc_term_freqs[docID] = tf
			for term in tf: df[term] = df.get(term, 0) + 1 

		for term, count in df.items():
			self.idf[term] = math.log10(float(N) / float(count))
			self.vocab[term] = len(self.vocab)

		matrix = lil_matrix((N, len(self.vocab)), dtype=np.float32)
		for i, tf in enumerate(doc_term_freqs):
			for term, count in tf.items():
				matrix[i, self.vocab[term]] = float(count) * self.idf[term]
		self.X_tfidf = matrix.tocsr()

		
		try:
			out_dir = "output"
			if not os.path.exists(out_dir):
				os.makedirs(out_dir)
			
			tf_idf_representation = {}
			for docID, term_freqs in self.doc_term_freqs.items():
				doc_tfidf = {}
				for term, count in term_freqs.items():
					doc_tfidf[term] = round(float(count) * self.idf[term], 4)
				tf_idf_representation[docID] = doc_tfidf
			
			with open(os.path.join(out_dir, "tf_idf_vectors.json"), "w") as f:
				json.dump(tf_idf_representation, f, indent=4)
			print(f"[INFO] Saved TF-IDF Vector Space instances to '{out_dir}/tf_idf_vectors.json'")
		except Exception as e:
			print(f"[Warning] Could not save TF-IDF vectors: {e}")

		
		print(f"[INFO] Building Structural Network Graph (k={self.knn})...")
		sim_matrix = cosine_similarity(self.X_tfidf, self.X_tfidf)
		self.graph = nx.DiGraph()
		
		for i in range(N):
			self.graph.add_node(i, doc_id=self.docIDs[i])
			
		for i in range(N):
			scores = sim_matrix[i]
			top_k_indices = scores.argsort()[-(self.knn + 1):][::-1]
			for j in top_k_indices:
				if i != j and scores[j] > 0:
					self.graph.add_edge(i, j, weight=scores[j])

		
		print(f"[INFO] Computing Global PageRank Authority (Damping={self.damping})...")
		self.global_pagerank_scores = nx.pagerank(self.graph, alpha=self.damping, weight='weight')
		if self.global_pagerank_scores:
			self.global_pr_max = max(self.global_pagerank_scores.values())

	def rank(self, queries):
		Q = len(queries)
		query_matrix = lil_matrix((Q, len(self.vocab)), dtype=np.float32)

		for i, query in enumerate(queries):
			tf = {}
			for sentence in query:
				for token in sentence:
					t = self.spell_correct(token) if self.use_spellcheck else token
					tf[t] = tf.get(t, 0) + 1
			for term, count in tf.items():
				if term in self.vocab:
					query_matrix[i, self.vocab[term]] = float(count) * self.idf[term]

		Q_tfidf = query_matrix.tocsr()
		vsm_sim_matrix = cosine_similarity(Q_tfidf, self.X_tfidf)

		doc_IDs_ordered = []
		
		if self.use_ppr:
			print(f"[INFO] Computing Personalized PageRank on-the-fly for {Q} queries...")
			
		for i in range(Q):
			vsm_scores = vsm_sim_matrix[i]
			hybrid_scored_docs = []
			
			
			if self.use_ppr:
				
				personalization = {idx: score for idx, score in enumerate(vsm_scores) if score > 0}
				
				if personalization:
					try:
						
						pr_scores = nx.pagerank(self.graph, alpha=self.damping, weight='weight', personalization=personalization)
						pr_max = max(pr_scores.values()) if pr_scores else 1.0
					except:
						pr_scores = self.global_pagerank_scores
						pr_max = self.global_pr_max
				else:
					pr_scores = self.global_pagerank_scores
					pr_max = self.global_pr_max
			else:
				pr_scores = self.global_pagerank_scores
				pr_max = self.global_pr_max
			
			for doc_idx, vsm_score in enumerate(vsm_scores):
				if vsm_score > 0:
					norm_pr = pr_scores.get(doc_idx, 0.0) / pr_max
					final_score = ((1.0 - self.pr_weight) * vsm_score) + (self.pr_weight * norm_pr)
				else:
					final_score = 0.0
					
				hybrid_scored_docs.append((final_score, self.docIDs[doc_idx]))

			hybrid_scored_docs.sort(key=lambda x: x[0], reverse=True)
			doc_IDs_ordered.append([docID for score, docID in hybrid_scored_docs])

		global PIPELINE_START_TIME
		if PIPELINE_START_TIME is not None:
			elapsed = time.time() - PIPELINE_START_TIME
			print(f"\n{'='*70}\n TOTAL SYSTEM RUN TIME (PageRank Pipeline): {elapsed:.4f} seconds\n{'='*70}\n")
			PIPELINE_START_TIME = None

		return doc_IDs_ordered
		
	def demonstrate_graph_stats(self):
		num_nodes = self.graph.number_of_nodes()
		num_edges = self.graph.number_of_edges()
		density = nx.density(self.graph)
		
		sorted_pr = sorted(self.global_pagerank_scores.items(), key=lambda item: item[1], reverse=True)
		top_5 = sorted_pr[:5]
		
		dangling = [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]
		
		output = []
		output.append(f"\n=======================================================")
		output.append(f" PAGERANK GRAPH TOPOLOGY & STRUCTURAL AUTHORITY DEMO")
		output.append(f" k-NN Edges: {self.knn} | Damping Factor (Alpha): {self.damping}")
		output.append(f"=======================================================")
		output.append(f" Graph Statistics:")
		output.append(f"  * Total Documents (Nodes): {num_nodes}")
		output.append(f"  * Total Simulated Citations (Edges): {num_edges}")
		output.append(f"  * Network Density: {density:.6f}")
		output.append(f"  * Dangling Nodes (No outbound links): {len(dangling)}")
		output.append(f"")
		output.append(f" Top 5 Most 'Authoritative' Documents Globally (Highest PR):")
		for i, (node_idx, pr_score) in enumerate(top_5):
			output.append(f"  {i+1}. DocID: {self.docIDs[node_idx]:<5} | PageRank Mass: {pr_score:.6f}")
		output.append(f"=======================================================\n")
		
		final_txt = "\n".join(output)
		print(final_txt)
		
		return final_txt, {
			"nodes": num_nodes,
			"edges": num_edges,
			"density": density,
			"dangling_count": len(dangling),
			"top_5_authoritative_docIDs": [self.docIDs[n] for n, score in top_5]
		}

