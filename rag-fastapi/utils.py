def print_sources(sources):
    """
    Pretty print the list of source documents returned by the RAG chain.
    """
    print("\n--- SOURCE DOCUMENTS ---")
    for i, doc in enumerate(sources, 1):
        print(f"[{i}] {doc.page_content[:200]}...")
    print("------------------------\n")

