def chunk_document(text, chunk_size, overlap):
    """Split text into overlapping word chunks."""
    
    chunks = []

    words = text.split()
    
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    
    return chunks
