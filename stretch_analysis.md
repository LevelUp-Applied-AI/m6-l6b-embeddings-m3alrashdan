# Embedding Space Explorer Analysis

## Chosen Word Categories
For the GloVe word embedding visualization, I chose five distinct semantic categories to test the model's ability to cluster related concepts:
1.  **Geography**: Countries and major world cities. These share structural roles in language and often appear in similar contexts.
2.  **Sports**: Terms related to athletic competitions, roles (coach, player), and outcomes (win, loss).
3.  **Technology**: Digital, hardware, and software terms.
4.  **Finance/Business**: Economic, corporate, and market-related vocabulary.
5.  **Emotions/Abstract States**: Human feelings and conceptual states (joy, fear, justice, truth).

These categories were selected because they represent well-defined semantic fields that should, in theory, occupy different regions of the 50-dimensional GloVe space.

## Word Embedding Visualization (GloVe)
The t-SNE projection of 200 GloVe vectors reveals several interesting patterns:
-   **Tight Clusters**: The "Geography" and "Sports" categories form particularly dense clusters. This suggests that the 50d GloVe vectors capture strong co-occurrence patterns for these terms. Cities like *London* and *Paris* cluster tightly with countries like *France* and *UK*, showing that GloVe preserves geographical relationships.
-   **Semantic Overlap**: There is some proximity between "Technology" and "Finance". Terms like *market*, *innovation*, and *industry* act as bridges between these two fields, reflecting their real-world intersection in business news.
-   **Abstract Dispersion**: The "Emotions/Abstract States" category is more spread out than the others. This is expected as words like *truth*, *war*, and *happy* appear in a much wider variety of contexts compared to specific sports or tech terminology.

## Document Embedding Visualization (DistilBERT)
The visualization of 20 BBC News articles using DistilBERT embeddings shows the following:
-   **Category Separation**: Articles from the *Sport* and *Tech* categories form clear, isolated clusters. This indicates that DistilBERT effectively captures the specialized vocabulary and thematic consistency of these topics.
-   **Contextual Nuance**: The *Politics* and *Business* articles are positioned closer to each other. This reflects the semantic reality of news reporting, where political decisions often impact economic markets, leading to shared terminology.
-   **Outliers**: Some articles appear between clusters. For instance, a "Tech" article about the business side of a startup might lean towards the "Business" cluster, demonstrating that BERT embeddings capture multi-faceted context rather than just keyword matches.

## Conclusion
Dimensionality reduction via t-SNE successfully reveals the latent semantic structure in both word-level and document-level embeddings. While GloVe captures broad semantic associations through co-occurrence, DistilBERT provides a more nuanced, context-aware representation that allows for clear thematic separation of full documents.
