import os
import glob
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

MODELO_EMBEDDING = "nomic-embed-text"

def carregar_documentos(pasta: str):
    caminhos_pdfs = glob.glob(os.path.join(pasta, "*.pdf"))
    
    documentos = []
    
    for caminho in caminhos_pdfs:
        loader = PyPDFLoader(caminho)
        documentos.extend(loader.load())
        
    
def dividir_em_chunks(documentos):
    recursivo = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    
    return recursivo.split_documents(documentos)

def criar_vector_store(chunks, pasta_persistencia="./chroma_db"):
    embedd = OllamaEmbeddings(
        model=MODELO_EMBEDDING
    )
    
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embedd,
        persist_directory=pasta_persistencia
    )
    
    
    
    return vs

def chain(vs):
    retriever = vs.as_retriever()
    
    llm = ChatOllama(
        model = "llama3.1",
        temperature=0
    )
    
    prompt = ChatPromptTemplate.from_template("""
                                              Responda à pergunta usando apenas o contexto fornecido, caso não saiba responda: "não sei"
                                              
                                              Pergunta: {pergunta}
                                              
                                              Contexto: {contexto}
                                              """)
    
    def formatar_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    
    chain = (
        {"contexto": retriever | formatar_docs,
         "pergunta": RunnablePassthrough()} 
        | prompt
        | llm
        | StrOutputParser
    )
    
    
    return chain
    


def main():
    print("Hello World") 

if __name__=="__main__":
    main()