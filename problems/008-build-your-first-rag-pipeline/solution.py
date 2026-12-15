def answer(question, documents, model, k=3):
    """Chunk, retrieve, build context, and ask the model."""
    
    if len(documents) == 0:
        return model.ask(question)

    chunks = [chunk for doc in documents for chunk in chunk_document(doc, 40, 10)]
    embeddings = embed(chunks)

    question_embedding = embed([question])

    similarity = (embeddings @ question_embedding.T).flatten()

    top_k_indices = np.argsort(-similarity)[:k]

    top_k_chunks = [chunks[i] for i in top_k_indices]

    context = "\n\n".join(top_k_chunks)

    prompt = question + "\n\n" + context

    return model.ask(prompt)



