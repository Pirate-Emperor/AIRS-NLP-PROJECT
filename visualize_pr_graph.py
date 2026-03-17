import json
import os
import math
import numpy as np
import networkx as nx


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import lil_matrix

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    print("[WARN] 'plotly' is not installed. Interactive HTML generation will be skipped.")
    print("       Run 'pip install plotly' to enable the fully interactive visualization.")

def build_toy_graph(dataset_path="cranfield/", num_docs=150, knn=3, damping=0.85):
    """
    Builds a localized k-NN graph from a subset of Cranfield documents 
    to visualize how PageRank distributes authority mass.
    """
    print(f"[INFO] Loading top {num_docs} documents from {dataset_path}...")
    try:
        docs_json = json.load(open(os.path.join(dataset_path, "cran_docs.json"), 'r'))[:num_docs]
    except FileNotFoundError:
        print(f"[ERROR] Could not find dataset at {dataset_path}.")
        return None, None
        
    doc_ids = [item["id"] for item in docs_json]
    docs = [item["body"] for item in docs_json]

    
    print("[INFO] Computing TF-IDF Vectors...")
    vocab = {}
    term_freqs = []
    df = {}
    for doc in docs:
        tf = {}
        for sentence in doc:
            for token in sentence:
                tf[token] = tf.get(token, 0) + 1
        term_freqs.append(tf)
        for term in tf:
            df[term] = df.get(term, 0) + 1
            if term not in vocab: vocab[term] = len(vocab)
            
    matrix = lil_matrix((num_docs, len(vocab)), dtype=np.float32)
    for i, tf in enumerate(term_freqs):
        for term, count in tf.items():
            idf = math.log10(num_docs / df[term])
            matrix[i, vocab[term]] = count * idf
    X_tfidf = matrix.tocsr()

    
    print(f"[INFO] Constructing k-NN Directed Graph (k={knn})...")
    sim_matrix = cosine_similarity(X_tfidf, X_tfidf)
    G = nx.DiGraph()
    
    for i in range(num_docs):
        G.add_node(i, label=str(doc_ids[i]))
        
    for i in range(num_docs):
        scores = sim_matrix[i]
        top_k_indices = scores.argsort()[-(knn + 1):][::-1]
        for j in top_k_indices:
            if i != j and scores[j] > 0:
                G.add_edge(i, j, weight=scores[j])

    
    print(f"[INFO] Calculating PageRank (Damping={damping})...")
    pr_scores = nx.pagerank(G, alpha=damping, weight='weight')
    
    return G, pr_scores

def visualize_graph_static(G, pr_scores, output_dir="output"):
    """
    Renders the graph using matplotlib and saves it as a static PNG. 
    Node sizes reflect PageRank authority.
    """
    if G is None: return
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("[INFO] Rendering Static Plot (PNG)...")
    plt.figure(figsize=(14, 10))
    plt.title("Simulated Document Citation Graph\n(Node Size = PageRank Authority | Node Color = In-Degree)", fontsize=16, fontweight='bold')
    
    
    pos = nx.spring_layout(G, k=0.15, iterations=50, seed=42)
    
    
    pr_values = list(pr_scores.values())
    max_pr = max(pr_values) if pr_values else 1.0
    node_sizes = [(pr_scores[node] / max_pr) * 1500 + 100 for node in G.nodes()]
    
    
    node_colors = [G.in_degree(node) for node in G.nodes()]

    
    nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, 
                                   cmap=plt.cm.viridis, alpha=0.85, edgecolors='black')
    
    
    nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=10, edge_color='gray', 
                           alpha=0.4, connectionstyle='arc3,rad=0.1')
    
    
    top_10_nodes = sorted(pr_scores, key=pr_scores.get, reverse=True)[:10]
    labels = {n: G.nodes[n]['label'] for n in top_10_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=11, font_weight='bold', font_color='darkred')

    
    cbar = plt.colorbar(nodes, pad=0.02)
    cbar.set_label('In-Degree (Number of incoming citations)', fontsize=12)

    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.02, 0.02, 
           "HOW TO READ THIS GRAPH:\n"
           "- Node Size: Larger nodes have higher PageRank (more authority).\n"
           "- Node Color: Brighter colors indicate more incoming simulated citations (In-Degree).\n"
           "- Red Labels: Display the Document IDs of the Top 10 most authoritative nodes.\n"
           "- Edges (Arrows): Represent k-NN semantic similarities simulating a citation.", 
           transform=plt.gca().transAxes, fontsize=10, verticalalignment='bottom', bbox=props)

    plt.axis('off')
    plt.tight_layout()
    
    output_img = os.path.join(output_dir, "pagerank_network_viz.png")
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Static Plot saved to {output_img}")
    
    

def visualize_graph_interactive(G, pr_scores, output_dir="output"):
    """
    Renders a fully interactive HTML graph using Plotly.
    Allows zooming, dragging, and detailed hover-tooltips for every node.
    """
    if not HAS_PLOTLY or G is None: return
    
    os.makedirs(output_dir, exist_ok=True)

    print("[INFO] Generating Interactive Web Visualization (HTML)...")
    pos = nx.spring_layout(G, k=0.15, iterations=50, seed=42)
    
    
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines')

    
    node_x = []
    node_y = []
    hover_text = []
    node_sizes = []
    node_colors = []
    text_labels = []
    
    pr_values = list(pr_scores.values())
    max_pr = max(pr_values) if pr_values else 1.0
    top_10_nodes = sorted(pr_scores, key=pr_scores.get, reverse=True)[:10]

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        pr = pr_scores[node]
        in_deg = G.in_degree(node)
        out_deg = G.out_degree(node)
        doc_id = G.nodes[node]['label']
        
        
        hover_text.append(
            f"<b>Document ID:</b> {doc_id}<br>"
            f"<b>PageRank Score:</b> {pr:.6f}<br>"
            f"<b>Incoming Citations:</b> {in_deg}<br>"
            f"<b>Outgoing Citations:</b> {out_deg}"
        )
        
        node_sizes.append((pr / max_pr) * 50 + 10)
        node_colors.append(in_deg)
        
        if node in top_10_nodes:
            text_labels.append(f"Doc {doc_id}")
        else:
            text_labels.append("")

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        hoverinfo='text',
        hovertext=hover_text,
        text=text_labels,
        textposition="top center",
        textfont=dict(color="red", size=12, family="Arial Black"),
        marker=dict(
            showscale=True,
            colorscale='Viridis',
            color=node_colors,
            size=node_sizes,
            colorbar=dict(
                thickness=15,
                title=dict(
                    text='In-Degree (Citations)',
                    side='right'
                )
            ),
            line_width=1.5,
            line_color='black'
        ))

    
    fig = go.Figure(data=[edge_trace, node_trace],
                 layout=go.Layout(
                    title=dict(
                        text='<br><b>Interactive Simulated Document Citation Graph</b><br><i>Node Size = PageRank | Node Color = In-Degree | Hover for Details</i>',
                        font=dict(size=16)
                    ),
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=5,t=60),
                    annotations=[ dict(
                        text="<b>How to read:</b> Hover over any node to see its stats. Red labels indicate the Top 10 global authorities.",
                        showarrow=False,
                        xref="paper", yref="paper",
                        x=0.005, y=-0.02 ) ],
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                    )
                    
    output_html = os.path.join(output_dir, "pagerank_network_interactive.html")
    fig.write_html(output_html)
    print(f"[SUCCESS] Interactive Web Graph saved to {output_html}.")

if __name__ == "__main__":
    
    output_folder = "output"
    G, pr_scores = build_toy_graph(num_docs=150, knn=3, damping=0.85)
    visualize_graph_static(G, pr_scores, output_dir=output_folder)
    
    visualize_graph_interactive(G, pr_scores, output_dir=output_folder)

