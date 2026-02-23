from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from informationRetrieval_esa_wiki import InformationRetrievalESAWiki
from evaluation import Evaluation

import argparse
import json
import os
import time
import shlex
from datetime import datetime

class SearchEngineESAWiki:
	def __init__(self, args):
		self.args = args
		self.tokenizer = Tokenization()
		self.sentenceSegmenter = SentenceSegmentation()
		self.inflectionReducer = InflectionReduction()
		self.stopwordRemover = StopwordRemoval()
		self.informationRetriever = InformationRetrievalESAWiki(
			use_spellcheck=args.spellcheck,
			seed=args.seed,
			wiki_path=args.wiki_path,
			wiki_limit=args.wiki_limit
		)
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
	parser = argparse.ArgumentParser(description='External Wiki-ESA IR System')
	parser.add_argument('-mode', default='command', choices=['command', 'batch', 'autocomplete'])
	parser.add_argument('-batch_file', default='test/batch_tests_esa_wiki.txt')
	parser.add_argument('-wiki_path', default='wiki_kb/')
	parser.add_argument('-wiki_limit', type=int, default=5000, help='Suffix limit value of the loaded Wiki KB')
	parser.add_argument('-dataset', default='cranfield/')
	parser.add_argument('-out_folder', default='output/')
	parser.add_argument('-segmenter', default='punkt')
	parser.add_argument('-tokenizer', default='ptb')
	parser.add_argument('-reducer', default='lemmatizer')
	parser.add_argument('-stopword', default='nltk')
	parser.add_argument('-spellcheck', action='store_true')
	parser.add_argument('-seed', type=int, default=42)
	parser.add_argument('-prefix', type=str, default="aero", help="Prefix for autocomplete mode demo")
	return parser

def run_pipeline(args):
	engine = SearchEngineESAWiki(args)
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

	
	engine.informationRetriever.buildIndex(processedDocs, doc_ids)

	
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
		"Time_Total": round(t_rank - t_start, 2)
	}
	return metrics

def run_autocomplete_demo(args):
	engine = SearchEngineESAWiki(args)
	docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
	docs = [item["body"] for item in docs_json]
	processedDocs = engine.preprocessDocs(docs)
	
	
	engine.informationRetriever.buildIndex(processedDocs, [item["id"] for item in docs_json])
	
	txt_output = []
	txt_output.append(f"\n=======================================================")
	txt_output.append(f" EXTERNAL WIKI-ESA AUTOCOMPLETE DEMO (Prefix: '{args.prefix}')")
	txt_output.append(f"=======================================================\n")
	
	json_log = {
		"demo_type": "esa_wiki_autocomplete",
		"prefix": args.prefix,
		"wiki_limit": args.wiki_limit
	}
	
	
	t0 = time.time()
	suggestions_prefix = engine.informationRetriever.autocomplete_prefix(args.prefix, top_k=5)
	t1 = time.time()
	
	txt_output.append(f"1. Lexical Prefix Matching (Local Corpus Frequency):")
	lexical_results = []
	for i, word in enumerate(suggestions_prefix):
		freq = engine.informationRetriever.term_freqs.get(word, 0)
		txt_output.append(f"   {i+1}. {word} (Local Frequency: {freq})")
		lexical_results.append({"word": word, "frequency": freq})
	txt_output.append(f"   [Execution Time: {(t1 - t0):.6f} seconds]\n")
	
	json_log["lexical_execution_time"] = round(t1 - t0, 6)
	json_log["lexical_results"] = lexical_results

	
	t2 = time.time()
	target_word, suggestions_esa = engine.informationRetriever.autocomplete_semantic(args.prefix, top_k=5)
	t3 = time.time()
	
	txt_output.append(f"2. Wikipedia-Grounded Semantic Suggestion (Global Knowledge):")
	semantic_results = []
	if not target_word:
		txt_output.append("   [No local match found for this prefix]")
	elif not suggestions_esa:
		txt_output.append(f"   [Local word '{target_word}' not found in External Wikipedia KB]")
	else:
		txt_output.append(f"   (Resolved typed prefix '{args.prefix}' -> Local Root: '{target_word}')")
		for i, (word, score) in enumerate(suggestions_esa):
			txt_output.append(f"   {i+1}. {word} (Wiki Concept Cosine Similarity: {score:.4f})")
			semantic_results.append({"word": word, "similarity": float(score)})
	txt_output.append(f"   [Execution Time: {(t3 - t2):.6f} seconds]\n")
	
	json_log["semantic_execution_time"] = round(t3 - t2, 6)
	json_log["target_word_resolved"] = target_word
	json_log["semantic_results"] = semantic_results
	
	final_txt = "\n".join(txt_output)
	print(final_txt)
	
	return final_txt, json_log

def print_table_header():
	header = f"| {'Approach':<10} | {'W_Limit':<7} | {'Spell':<5} | {'P@10':<6} | {'R@10':<6} | {'F@10':<6} | {'MAP@10':<6} | {'nDCG@10':<7} | {'G_MAP':<8} | {'G_MRR':<8} | {'Time(s)':<7} |"
	print("-" * len(header))
	print(header)
	print("-" * len(header))
	return header

def format_table_row(args, m):
	spell_val = "Yes" if args.spellcheck else "No"
	return f"| {'Wiki-ESA':<10} | {args.wiki_limit:<7} | {spell_val:<5} | {m['P@10']:<6.4f} | {m['R@10']:<6.4f} | {m['F0.5@10']:<6.4f} | {m['MAP@10']:<6.4f} | {m['nDCG@10']:<7.4f} | {m['Global_MAP']:<8.4f} | {m['Global_MRR']:<8.4f} | {m['Time_Total']:<7.2f} |"

if __name__ == "__main__":
	parser = get_parser()
	args = parser.parse_args()

	log_data = []
	table_lines = []
	demo_lines = []

	if args.mode == 'autocomplete':
		print(f"\n[COMMAND MODE] Running External Wiki-ESA Autocomplete Demo")
		txt_log, json_log = run_autocomplete_demo(args)
		demo_lines.append(txt_log)
		log_data.append({"args": vars(args), "demo_results": json_log})

	elif args.mode == 'command':
		print(f"\n[COMMAND MODE] Running Wiki-ESA (KB Limit: {args.wiki_limit}, Spellcheck: {args.spellcheck})")
		header = print_table_header()
		table_lines.append(header)
		metrics = run_pipeline(args)
		row = format_table_row(args, metrics)
		print(row)
		table_lines.append(row)
		log_data.append({"args": vars(args), "metrics": metrics})

	elif args.mode == 'batch':
		print(f"\n[BATCH MODE] Reading tests from {args.batch_file}")
		header_printed = False

		with open(args.batch_file, 'r') as f:
			lines = f.readlines()
		
		for line in lines:
			line = line.strip()
			if not line or line.startswith('#'): continue
			batch_args = parser.parse_args(shlex.split(line))
			
			if batch_args.mode == 'autocomplete':
				txt_log, json_log = run_autocomplete_demo(batch_args)
				demo_lines.append(txt_log)
				log_data.append({"args": vars(batch_args), "demo_results": json_log})
			else:
				if not header_printed:
					header = print_table_header()
					table_lines.append(header)
					header_printed = True
				metrics = run_pipeline(batch_args)
				row = format_table_row(batch_args, metrics)
				print(row)
				table_lines.append(row)
				log_data.append({"args": vars(batch_args), "metrics": metrics})

	
	if table_lines or demo_lines:
		txt_path = os.path.join(args.out_folder, "esa_wiki_metrics_log.txt")
		with open(txt_path, 'a') as f:
			f.write(f"\n--- Run Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
			if table_lines:
				f.write("\n".join(table_lines) + "\n")
				f.write("-" * len(table_lines[0]) + "\n")
			if demo_lines:
				f.write("\n".join(demo_lines) + "\n")
		
		json_path = os.path.join(args.out_folder, "esa_wiki_metrics_log.json")
		if os.path.exists(json_path):
			try:
				with open(json_path, 'r') as f: existing_data = json.load(f)
			except json.JSONDecodeError: existing_data = []
		else: existing_data = []
			
		existing_data.extend(log_data)
		with open(json_path, 'w') as f: json.dump(existing_data, f, indent=4)
		print(f"\n[SUCCESS] Results appended to {txt_path} and {json_path}\n")

