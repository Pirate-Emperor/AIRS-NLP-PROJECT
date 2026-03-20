from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from informationRetrieval_lsa import InformationRetrievalLSA
from evaluation import Evaluation

import argparse
import json
import os
import time
import shlex
from datetime import datetime

class SearchEngineLSA:
	def __init__(self, args):
		self.args = args
		self.tokenizer = Tokenization()
		self.sentenceSegmenter = SentenceSegmentation()
		self.inflectionReducer = InflectionReduction()
		self.stopwordRemover = StopwordRemoval()
		self.informationRetriever = InformationRetrievalLSA(n_components=args.n_components)
		self.evaluator = Evaluation()

		if not os.path.exists(self.args.out_folder):
			os.makedirs(self.args.out_folder)

	def segmentSentences(self, text):
		if self.args.segmenter == "naive": return self.sentenceSegmenter.naive(text)
		elif self.args.segmenter == "punkt": return self.sentenceSegmenter.punkt(text)
		elif self.args.segmenter == "spacySeg": return self.sentenceSegmenter.spacySegmenter(text)

	def tokenize(self, text):
		if self.args.tokenizer == "naive": return self.tokenizer.naive(text)
		elif self.args.tokenizer == "ptb": return self.tokenizer.pennTreeBank(text)
		elif self.args.tokenizer == "spacyTok": return self.tokenizer.spacyTokenizer(text)

	def reduceInflection(self, text):
		return self.inflectionReducer.reduce(text, type=self.args.reducer)

	def removeStopwords(self, text):
		if self.args.stopword == "nltk": return self.stopwordRemover.fromList(text)
		
		return self.stopwordRemover.fromList(text) 

	def preprocessQueries(self, queries):
		return [self.removeStopwords(self.reduceInflection(self.tokenize(self.segmentSentences(q)))) for q in queries]

	def preprocessDocs(self, docs):
		return [self.removeStopwords(self.reduceInflection(self.tokenize(self.segmentSentences(d)))) for d in docs]


def get_parser():
	parser = argparse.ArgumentParser(description='LSA-based Information Retrieval System')
	parser.add_argument('-mode', default='command', choices=['command', 'batch'], help="Execution mode")
	parser.add_argument('-batch_file', default='lsa_batch_tests.txt', help="Path to batch testing file")
	parser.add_argument('-dataset', default='cranfield/', help="Path to dataset")
	parser.add_argument('-out_folder', default='output/', help="Path to output folder")
	parser.add_argument('-segmenter', default='punkt')
	parser.add_argument('-tokenizer', default='ptb')
	parser.add_argument('-reducer', default='lemmatizer')
	parser.add_argument('-stopword', default='nltk')
	parser.add_argument('-n_components', type=int, default=100, help="Number of LSA Dimensions")
	return parser

def run_pipeline(args):
	engine = SearchEngineLSA(args)
	t_start = time.time()

	
	docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
	doc_ids = [item["id"] for item in docs_json]
	docs = [item["body"] for item in docs_json]
	
	queries_json = json.load(open(os.path.join(args.dataset, "cran_queries.json"), 'r'))[:]
	query_ids = [item["query number"] for item in queries_json]
	queries = [item["query"] for item in queries_json]
	
	qrels = json.load(open(os.path.join(args.dataset, "cran_qrels.json"), 'r'))[:]

	
	processedDocs = engine.preprocessDocs(docs)
	processedQueries = engine.preprocessQueries(queries)
	t_preprocess = time.time()

	
	engine.informationRetriever.buildIndex(processedDocs, doc_ids)
	t_index = time.time()

	
	doc_IDs_ordered = engine.informationRetriever.rank(processedQueries)
	t_rank = time.time()

	
	engine.evaluator._printed_globals = True 
	
	k = 10
	P = engine.evaluator.meanPrecision(doc_IDs_ordered, query_ids, qrels, k)
	R = engine.evaluator.meanRecall(doc_IDs_ordered, query_ids, qrels, k)
	F = engine.evaluator.meanFscore(doc_IDs_ordered, query_ids, qrels, k)
	MAP_10 = engine.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, k)
	nDCG_10 = engine.evaluator.meanNDCG(doc_IDs_ordered, query_ids, qrels, k)
	MRR_10 = engine.evaluator.meanReciprocalRank(doc_IDs_ordered, query_ids, qrels, k)
	
	
	Global_MAP = engine.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, 9999)
	qrels_dict = engine.evaluator._get_qrels_dict(qrels)
	total_rr = sum(engine.evaluator.queryReciprocalRank(doc_IDs_ordered[i], qid, qrels_dict.get(str(qid), set()), 9999) for i, qid in enumerate(query_ids) if len(qrels_dict.get(str(qid), set())) > 0)
	valid_queries = sum(1 for qid in query_ids if len(qrels_dict.get(str(qid), set())) > 0)
	Global_MRR = total_rr / valid_queries if valid_queries > 0 else 0

	metrics = {
		"P@10": round(P, 4), "R@10": round(R, 4), "F0.5@10": round(F, 4),
		"MAP@10": round(MAP_10, 4), "nDCG@10": round(nDCG_10, 4), "MRR@10": round(MRR_10, 4),
		"Global_MAP": round(Global_MAP, 4), "Global_MRR": round(Global_MRR, 4),
		"Time_Prep": round(t_preprocess - t_start, 2),
		"Time_LSA": round(t_index - t_preprocess, 2),
		"Time_Rank": round(t_rank - t_index, 2),
		"Time_Total": round(t_rank - t_start, 2)
	}
	return metrics

def print_table_header():
	header = f"| {'n_comp':<6} | {'P@10':<6} | {'R@10':<6} | {'F@10':<6} | {'MAP@10':<6} | {'nDCG@10':<7} | {'Glbl_MAP':<8} | {'Glbl_MRR':<8} | {'Time(s)':<7} |"
	print("-" * len(header))
	print(header)
	print("-" * len(header))
	return header

def format_table_row(args, m):
	return f"| {args.n_components:<6} | {m['P@10']:<6.4f} | {m['R@10']:<6.4f} | {m['F0.5@10']:<6.4f} | {m['MAP@10']:<6.4f} | {m['nDCG@10']:<7.4f} | {m['Global_MAP']:<8.4f} | {m['Global_MRR']:<8.4f} | {m['Time_Total']:<7.2f} |"

if __name__ == "__main__":
	parser = get_parser()
	args = parser.parse_args()

	log_data = []
	table_lines = []

	if args.mode == 'command':
		print(f"\n[COMMAND MODE] Running LSA with n_components = {args.n_components}")
		header = print_table_header()
		table_lines.append(header)
		
		metrics = run_pipeline(args)
		row = format_table_row(args, metrics)
		print(row)
		table_lines.append(row)
		
		log_data.append({"args": vars(args), "metrics": metrics})

	elif args.mode == 'batch':
		print(f"\n[BATCH MODE] Reading tests from {args.batch_file}")
		header = print_table_header()
		table_lines.append(header)

		with open(args.batch_file, 'r') as f:
			lines = f.readlines()
		
		for line in lines:
			line = line.strip()
			if not line or line.startswith('#'): continue
			
			
			batch_args = parser.parse_args(shlex.split(line))
			
			metrics = run_pipeline(batch_args)
			row = format_table_row(batch_args, metrics)
			print(row)
			table_lines.append(row)
			
			log_data.append({"args": vars(batch_args), "metrics": metrics})

	print("-" * len(header))

	
	txt_path = os.path.join(args.out_folder, "lsa_metrics_log.txt")
	with open(txt_path, 'a') as f:
		f.write(f"\n--- Run Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
		f.write("\n".join(table_lines) + "\n")
		f.write("-" * len(header) + "\n")
	
	
	json_path = os.path.join(args.out_folder, "lsa_metrics_log.json")
	
	
	if os.path.exists(json_path):
		try:
			with open(json_path, 'r') as f:
				existing_data = json.load(f)
		except json.JSONDecodeError:
			existing_data = []
	else:
		existing_data = []
		
	existing_data.extend(log_data)
	with open(json_path, 'w') as f:
		json.dump(existing_data, f, indent=4)

	print(f"\n[SUCCESS] Results appended to {txt_path} and {json_path}\n")

