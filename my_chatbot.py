# my_chatbot.py
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
import PyPDF2

def load_pdf(file_path: str) -> str:
    """Extract text from PDF file."""
    pdf_reader = PyPDF2.PdfReader(file_path)
    text = "".join([page.extract_text() or "" for page in pdf_reader.pages])
    return text

def build_vectorstore(text: str):
    """Create embeddings and vectorstore from text."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents([text])

    embeddings = OllamaEmbeddings(model="nomic-embed-text")  # light embedding model
    vectorstore = DocArrayInMemorySearch.from_documents(docs, embedding=embeddings)
    return vectorstore

def build_chatbot(file_path: str):
    """Build a RetrievalQA chatbot from a PDF."""
    text = load_pdf(file_path)
    vectorstore = build_vectorstore(text)
    retriever = vectorstore.as_retriever()

    llm = OllamaLLM(model="phi3:mini")   # main chatbot model

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )
    return qa

def ask_question(qa, question: str) -> str:
    """Ask a question to the chatbot."""
    return qa.run(question)

if __name__ == "__main__":
    qa = build_chatbot("mlschool.pdf")   # replace with your actual PDF
    while True:
        q = input("Ask a question (or type 'exit'): ")
        if q.lower() == "exit":
            break
        print("Answer:", ask_question(qa, q))
