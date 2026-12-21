"""Batch normalized embeddings without constructing a second full matrix."""
import os
import numpy as np


def encode(model, texts):
    batch = int(os.getenv("IR_BATCH_SIZE", "32"))
    if batch < 1:
        raise ValueError("IR_BATCH_SIZE must be positive")
    result = np.empty((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    for start in range(0, len(texts), batch):
        stop = min(start + batch, len(texts))
        chunk = model.encode(list(texts[start:stop]), batch_size=batch,
                             normalize_embeddings=True, show_progress_bar=False)
        if np.shape(chunk) != result[start:stop].shape or not np.isfinite(chunk).all():
            raise ValueError(f"Invalid embeddings for rows {start}:{stop}")
        result[start:stop] = chunk
    return result
