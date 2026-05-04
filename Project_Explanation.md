# Project Overview: Text Embeddings Comparison

## The Core Idea
The main goal of this project is to explore and compare three different methods for converting text into mathematical vectors (embeddings), and then use these vectors to measure the similarity between news articles.

The dataset used is `BBC News`, which contains articles classified into 5 categories (Business, Entertainment, Politics, Sport, and Tech).

We implemented 3 different models:
1. **TF-IDF (Term Frequency-Inverse Document Frequency):**
   - **Concept:** It relies entirely on word frequencies (exact keyword overlap). It does not understand meaning or context; it only looks for literal word matches.
2. **GloVe (Global Vectors for Word Representation):**
   - **Concept:** It uses pre-trained word dictionaries where each word has a fixed vector representing its meaning. We represent an entire article by calculating the "Mean" (average) of the vectors of all its words.
3. **DistilBERT:**
   - **Concept:** An advanced AI model (Transformer). It reads the entire sentence and understands the context and deep meaning of words based on their position in the sentence.

---

## How Did We Measure Similarity?
Once each article was converted into a vector using the three methods, we used a mathematical formula called **Cosine Similarity**. This formula measures the angle between two vectors to determine how close they are to each other (the closer the result is to 1, the more similar the articles are).

---

## How Did We Print and Format the Results?

To practically compare the performance of the three models, we designed the code to do the following:

1. **Selecting Queries:**
   In the `__main__` section of the code, we selected 5 articles to act as our search queries (one article from each category).
   
2. **Extracting the Top-3 Results:**
   Using the `compare_similarities` function, we iterated through each of the 5 queries. For each query, we ranked all other articles in the database from most similar to least similar. We kept only the top 3 matching articles for each algorithm.

3. **Printing and Formatting:**
   We used a loop to iterate over the 5 queries and print:
   - **The Query Text:** So we know what we are searching for (the text is truncated to 80 characters to keep the terminal clean).
   - **The Results of the 3 Models:** Under each query, the algorithm names (`tfidf`, `glove`, `bert`) are printed. Next to each algorithm, the first 40 characters of its top 3 matching articles are displayed. The original query article is excluded from the results to avoid comparing an article to itself.

### Terminal Output Format:
The result appears in a highly organized format, making it easy to read and analyze whether an algorithm truly understood the meaning (like BERT) or was just tricked by shared keywords (like TF-IDF):

```text
Query: [The original query text...]
  tfidf: ['First article...', 'Second article...', 'Third article...']
  glove: ['First article...', 'Second article...', 'Third article...']
  bert:  ['First article...', 'Second article...', 'Third article...']
```
