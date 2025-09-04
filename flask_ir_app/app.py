from flask import Flask, render_template, request
from collections import defaultdict
import math, csv, re

app = Flask(__name__)

# --- Simple IR System ---
class SimpleIRSystem:
    def __init__(self):
        self.documents = {}
        self.terms = set()
        self.inverted_index = defaultdict(set)
        self.tf = defaultdict(dict)
        self.idf = {}
        self.tfidf = defaultdict(dict)
        self.doc_lengths = {}

    def load_documents(self, filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    self.documents[row[0].strip()] = row[1].lower()

    def tokenize(self, text):
        return re.findall(r'\b\w+\b', text.lower())

    def build_indexes(self):
        doc_term_counts = defaultdict(dict)
        for doc, content in self.documents.items():
            terms = self.tokenize(content)
            self.doc_lengths[doc] = len(terms)
            for term in terms:
                self.terms.add(term)
                self.inverted_index[term].add(doc)
                doc_term_counts[doc][term] = doc_term_counts[doc].get(term, 0) + 1

        for doc in self.documents:
            for term, count in doc_term_counts[doc].items():
                term_freq_ratio = count / self.doc_lengths[doc]
                self.tf[doc][term] = math.log10(1 + term_freq_ratio)

        total_docs = len(self.documents)
        for term in self.terms:
            self.idf[term] = math.log10(total_docs / len(self.inverted_index[term]))

        for doc in self.documents:
            for term in doc_term_counts[doc]:
                self.tfidf[doc][term] = self.tf[doc][term] * self.idf[term]

    def search(self, query, top_k=5):
        query_terms = self.tokenize(query)
        doc_scores = defaultdict(float)
        for term in query_terms:
            if term in self.inverted_index:
                for doc in self.inverted_index[term]:
                    doc_scores[doc] += self.tfidf[doc].get(term, 0)
        results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return results, query_terms


# --- Initialize IR system ---
ir_system = SimpleIRSystem()
ir_system.load_documents("documents.csv")
ir_system.build_indexes()


# app.py (same imports and IR system as before)

@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    query = ""
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if query:
            results, query_terms = ir_system.search(query, top_k=10)
            highlighted_results = []
            for doc, score in results:
                content = ir_system.documents[doc][:500] + "..."  # snippet
                for term in query_terms:
                    content = re.sub(f"(?i)({term})", r"<mark>\1</mark>", content)
                highlighted_results.append({"doc": doc, "score": score, "content": content})
            return render_template("index.html", results=highlighted_results, query=query)
    return render_template("index.html", results=results, query=query)


if __name__ == "__main__":
    app.run(debug=True)
