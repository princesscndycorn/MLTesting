import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import uuid

# -----------------------
# Config
# -----------------------
SIMILARITY_THRESHOLD = 0.60

# -----------------------
# Normalization
# -----------------------
def normalize(log):
    log = re.sub(r"\d+\.\d+\.\d+\.\d+", "<IP>", log)
    log = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", log)
    log = re.sub(r"\b\d+\b", "<NUM>", log)
    return log

# -----------------------
# Model
# -----------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

embedding_dim = 384
index = faiss.IndexFlatIP(embedding_dim)  # cosine similarity
clusters = {}
cluster_vectors = []

# -----------------------
# Add cluster
# -----------------------
def create_cluster(vector, log):
    cluster_id = str(uuid.uuid4())
    clusters[cluster_id] = {
        "logs": [log],
        "centroid": vector
    }
    cluster_vectors.append(vector)
    index.add(np.array([vector]))
    return cluster_id

# -----------------------
# Assign cluster
# -----------------------
def assign_cluster(log):
    normalized = normalize(log)
    # print(f"LOGGING: {log}")
    # print(f"NORMALIZED: {normalized}")
    vector = model.encode(log)
    # print(vector)
    vector = vector / np.linalg.norm(vector)  # normalize for cosine

    if index.ntotal == 0:
        return create_cluster(vector, log)

    D, I = index.search(np.array([vector]), k=1)
    similarity = D[0][0]
    nearest_idx = I[0][0]

    if similarity >= SIMILARITY_THRESHOLD:
        cluster_id = list(clusters.keys())[nearest_idx]
        clusters[cluster_id]["logs"].append(log)

        # Update centroid (simple average)
        old_centroid = clusters[cluster_id]["centroid"]
        new_centroid = (old_centroid + vector) / 2
        clusters[cluster_id]["centroid"] = new_centroid

        return cluster_id
    else:
        return create_cluster(vector, log)

# -----------------------
# Simulated stream
# -----------------------
def log_stream():
    logs = [
        "kernel crash at 0x7ffdfc pid 1933",
        "kernel crash at 0x123abc pid 8888",
        "sshd failed password from 10.0.0.1",
        "sshd failed password from 192.168.1.2",
        "kernel panic NULL pointer dereference",
    ]
    for log in logs:
        yield log

# -----------------------
# Run streaming service
# -----------------------
for log in log_stream():
    cluster_id = assign_cluster(log)
    print(f"[Cluster {cluster_id}] {log}")

print("\nFinal Clusters:\n")
for cid, data in clusters.items():
    print(f"Cluster {cid}")
    for l in data["logs"]:
        print("  ", l)
    print()
