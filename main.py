import numpy as np
from openai import OpenAI
from scipy.spatial import distance

# Initialize the OpenAI client
# Make sure to set your OPENAI_API_KEY in your environment variables
client = OpenAI()

def create_embeddings(texts):
    """
    Generates embeddings for a given list of strings using OpenAI API.
    Optimized to access attributes directly for better performance.
    """
    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        # Directly accessing the data attribute is cleaner than using model_dump()
        return [item.embedding for item in response.data]
    except Exception as e:
        print(f"Error creating embeddings: {e}")
        return []

def find_n_closest(query_vector, embeddings, n=3):
    """
    Finds the top N most similar embeddings to a query vector 
    using cosine distance.
    """
    distances = []
    for index, embedding in enumerate(embeddings):
        # Calculate cosine distance (0 means identical, 1 means orthogonal)
        dist = distance.cosine(query_vector, embedding)
        distances.append({"distance": dist, "index": index})
    
    # Sort by distance (ascending: closest first)
    sorted_hits = sorted(distances, key=lambda x: x["distance"])
    return sorted_hits[:n]

# --- Main Search Logic ---

# Example data initialization (replace with your actual data)
query_text = "computer"
# We wrap query_text in a list and take the first result [0]
query_vector = create_embeddings([query_text])[0]

# product_embeddings should be pre-calculated to save API costs
hits = find_n_closest(query_vector, product_embeddings, n=5)

print(f'Search results for "{query_text}":')
for hit in hits:
    product = products[hit["index"]]
    print(f"- {product['title']} (Distance: {hit['distance']:.4f})")

# --- Recommendation System (User History Based) ---

# 1. Process user history: create text representations and get embeddings
history_texts = [create_product_text(article) for article in user_history]
history_embeddings = create_embeddings(history_texts)

# 2. Calculate the 'User Profile' vector by averaging their history
# axis=0 calculates the mean of each coordinate across all vectors
mean_history_vector = np.mean(history_embeddings, axis=0)

# 3. Filter out products the user has already seen
products_filtered = [p for p in products if p not in user_history]

# 4. Generate embeddings for the remaining catalog
product_texts = [create_product_text(p) for p in products_filtered]
catalog_embeddings = create_embeddings(product_texts)

# 5. Find recommendations based on the user's mean profile
rec_hits = find_n_closest(mean_history_vector, catalog_embeddings, n=3)

print("\nRecommended for you:")
for hit in rec_hits:
    product = products_filtered[hit['index']]
    print(f"- {product['title']}")
