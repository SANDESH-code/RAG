from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

CHROMA_DIR = "chroma_db"


def get_retriever():
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    return retriever


def get_local_llm(model_name="google/flan-t5-small"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    return llm


def get_rag_chain():
    retriever = get_retriever()
    llm = get_local_llm()
    
    prompt_template = """Answer the following question based only on the provided context:

{context}

Question: {question}
Answer:"""
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template
    )
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    def rag_chain_func(question):
        docs = retriever.invoke(question)
        context = format_docs(docs)
        formatted_prompt = prompt.format(context=context, question=question)
        answer = llm.invoke(formatted_prompt)
        return {
            "answer": answer,
            "source_documents": docs
        }
    
    # Create a wrapper to maintain compatibility with old API
    class ChainWrapper:
        def __init__(self, func):
            self.func = func
            
        def invoke(self, inputs):
            question = inputs.get("input", "")
            return self.func(question)
    
    return ChainWrapper(rag_chain_func)

