import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from transformers import AutoTokenizer, AutoModel
import torch
import os
from embeddings_lab import load_glove, extract_bert_embedding

# Setup categories and words
WORD_CATEGORIES = {
    "Geography": [
        "usa", "china", "russia", "ukraine", "france", "germany", "italy", "spain", "japan", "india",
        "brazil", "canada", "australia", "egypt", "turkey", "london", "paris", "tokyo", "beijing", "moscow",
        "berlin", "madrid", "rome", "cairo", "athens", "lisbon", "warsaw", "vienna", "seoul", "bangkok",
        "singapore", "jakarta", "mexico", "argentina", "chile", "peru", "colombia", "nigeria", "kenya", "morocco"
    ],
    "Sports": [
        "soccer", "football", "basketball", "baseball", "tennis", "golf", "cricket", "rugby", "hockey", "volleyball",
        "swimming", "athletics", "boxing", "wrestling", "cycling", "marathon", "olympics", "stadium", "coach", "player",
        "match", "game", "win", "loss", "score", "medal", "champion", "tournament", "referee", "league",
        "team", "skiing", "surfing", "skating", "gymnastics", "fencing", "rowing", "archery", "karate", "judo"
    ],
    "Technology": [
        "computer", "software", "hardware", "internet", "database", "network", "algorithm", "programming", "server", "cloud",
        "data", "security", "digital", "mobile", "robotics", "intelligence", "virtual", "cyber", "hacker", "code",
        "app", "website", "interface", "system", "technology", "innovation", "gadget", "smartphone", "laptop", "processor",
        "memory", "storage", "bandwidth", "encryption", "developer", "automation", "artificial", "quantum", "blockchain", "biotech"
    ],
    "Finance": [
        "market", "stock", "bank", "investment", "trade", "currency", "profit", "loss", "finance", "economy",
        "company", "business", "industry", "product", "customer", "service", "sales", "revenue", "tax", "budget",
        "audit", "asset", "liability", "equity", "capital", "insurance", "mortgage", "loan", "interest", "inflation",
        "recession", "growth", "entrepreneur", "startup", "merger", "acquisition", "corporation", "shareholder", "dividends", "accounting"
    ],
    "Emotions": [
        "happy", "sad", "angry", "excited", "scared", "fear", "joy", "love", "hate", "calm",
        "tense", "bored", "lonely", "brave", "proud", "shame", "guilt", "surprise", "disgust", "hope",
        "peace", "war", "freedom", "justice", "truth", "lie", "life", "death", "health", "pain",
        "pleasure", "wisdom", "kind", "cruel", "smart", "stupid", "rich", "poor", "success", "failure"
    ]
}

def visualize_word_embeddings(glove_path):
    print("--- Word Embedding Visualization ---")
    glove = load_glove(glove_path)
    
    words = []
    labels = []
    vectors = []
    
    for category, word_list in WORD_CATEGORIES.items():
        for word in word_list:
            if word in glove:
                words.append(word)
                labels.append(category)
                vectors.append(glove[word])
    
    vectors = np.array(vectors)
    print(f"Projecting {len(vectors)} words...")
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    vectors_2d = tsne.fit_transform(vectors)
    
    plt.figure(figsize=(12, 10))
    for category in WORD_CATEGORIES.keys():
        idx = [i for i, l in enumerate(labels) if l == category]
        plt.scatter(vectors_2d[idx, 0], vectors_2d[idx, 1], label=category, alpha=0.7)
    
    # Annotate 10 notable words (2 from each category)
    for category in WORD_CATEGORIES.keys():
        idx = [i for i, l in enumerate(labels) if l == category]
        # Pick first 2 found
        for i in range(min(2, len(idx))):
            plt.annotate(words[idx[i]], (vectors_2d[idx[i], 0], vectors_2d[idx[i], 1]), 
                         xytext=(5, 2), textcoords='offset points', fontsize=9)
            
    plt.legend()
    plt.title("GloVe Word Embeddings (2D t-SNE Projection)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig("word_embeddings.png", dpi=300, bbox_inches='tight')
    print("Saved word_embeddings.png")

def visualize_document_embeddings(csv_path):
    print("\n--- Document Embedding Visualization ---")
    df = pd.read_csv(csv_path)
    
    # Select 20 articles: 4 from each category
    categories = df['category'].unique()
    sampled_df = pd.concat([df[df['category'] == cat].head(4) for cat in categories])
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    
    print(f"Computing BERT embeddings for {len(sampled_df)} articles...")
    embeddings = []
    for text in sampled_df['text']:
        embeddings.append(extract_bert_embedding(text, tokenizer, model))
    
    embeddings = np.array(embeddings)
    
    tsne = TSNE(n_components=2, perplexity=5, random_state=42, init='pca', learning_rate='auto')
    embeddings_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 10))
    for category in categories:
        idx = sampled_df[sampled_df['category'] == category].index
        # Map original index to sampled index
        sampled_indices = [i for i, orig_idx in enumerate(sampled_df.index) if orig_idx in idx]
        plt.scatter(embeddings_2d[sampled_indices, 0], embeddings_2d[sampled_indices, 1], label=category, s=100)
        
        # Annotate with first 30 chars of text
        for s_idx in sampled_indices:
            text_snippet = sampled_df.iloc[s_idx]['text'][:30] + "..."
            plt.annotate(text_snippet, (embeddings_2d[s_idx, 0], embeddings_2d[s_idx, 1]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.8)
            
    plt.legend()
    plt.title("BBC News Document Embeddings (2D t-SNE Projection)")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig("document_embeddings.png", dpi=300, bbox_inches='tight')
    print("Saved document_embeddings.png")

if __name__ == "__main__":
    glove_path = "data/glove_50k_50d.txt"
    csv_path = "data/bbc_news.csv"
    
    if os.path.exists(glove_path):
        visualize_word_embeddings(glove_path)
    else:
        print(f"GloVe file not found at {glove_path}")
        
    if os.path.exists(csv_path):
        visualize_document_embeddings(csv_path)
    else:
        print(f"BBC News file not found at {csv_path}")
