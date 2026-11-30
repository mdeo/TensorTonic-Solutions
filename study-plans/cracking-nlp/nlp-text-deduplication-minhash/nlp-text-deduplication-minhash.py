import numpy as np

import numpy as np

def minhash_dedup(documents: list,
                  num_hashes: int,
                  shingle_size: int,
                  threshold: float,
                  seed: int = 42) -> dict:

    P = 2147483647
    N = len(documents)
    H = num_hashes
    m = shingle_size

    # Generate shared hash coefficients: [H,]
    rng = np.random.RandomState(seed)
    a = rng.randint(1, P, size=H, dtype=np.int64)
    b = rng.randint(0, P, size=H, dtype=np.int64)

    all_shingles = []
    signatures = []

    # Step 1: Generate shingles and signatures
    for doc in documents:

        shingles = sorted({
            doc[i:i+m]
            for i in range(len(doc) - m + 1)
        })

        all_shingles.append(shingles)

        # Convert each shingle into an integer
        values = []

        for s in shingles:
            val = 0

            for ch in s:
                val = (val * 256 + ord(ch)) % P

            values.append(val)

        values = np.asarray(values, dtype=np.int64)  # [S,]

        # Compute MinHash signature
        if len(values) == 0:
            sig = np.full(H, P, dtype=np.int64)
        else:
            hashes = (values[:, None] * a + b) % P  # [S,H]
            sig = hashes.min(axis=0)                # [H,]

        signatures.append(sig.tolist())

    # Signature matrix: [N,H]
    sig_matrix = np.asarray(
        signatures, dtype=np.int64
    ).reshape(N, H)

    # Step 2: Compute pairwise similarities
    estimated_similarities = []
    sim_matrix = np.eye(N)

    for i in range(N):
        for j in range(i + 1, N):

            similarity = float(np.mean(
                sig_matrix[i] == sig_matrix[j]
            ))

            similarity = round(similarity, 4)

            sim_matrix[i, j] = similarity
            sim_matrix[j, i] = similarity

            estimated_similarities.append(
                [i, j, similarity]
            )

    # Step 3: Greedy deduplication
    unique_indices = []
    duplicate_pairs = []

    for i in range(N):

        for j in unique_indices:

            if sim_matrix[j, i] >= threshold:
                duplicate_pairs.append([j, i])
                break

        else:
            unique_indices.append(i)

    duplicate_pairs.sort()

    return {
        "shingles": all_shingles,
        "signatures": signatures,
        "estimated_similarities": estimated_similarities,
        "duplicate_pairs": duplicate_pairs,
        "unique_indices": unique_indices
    }