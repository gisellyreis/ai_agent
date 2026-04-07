"""
Assistente RAG de Políticas Internas (RH)
- Streamlit (interface)
- LangChain com LCEL (orquestração)
- FAISS (banco vetorial)
- OpenAI (embeddings + LLM)
"""
# streamlit run app_basic.py

# Sistema RAG: Retrieval Augmented Generation

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


load_dotenv()  # Carrega as variáveis de ambiente do arquivo .env

# ============================================================
#  RAG context Logic
# ============================================================

def load_pdf():
    pdf_loader = PyPDFLoader("politica_rh.pdf")
    text = pdf_loader.load()
    return text

pdf_text = load_pdf()

def split_into_chunks(pdf_text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200)
    chunks = splitter.split_documents(pdf_text)
    return chunks

chunks = split_into_chunks(pdf_text)

# ============================================================
#  Embeddings
# ============================================================

def create_vector_store(chunks):
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store

vector_store = create_vector_store(chunks)


# ============================================================
#  AI Agent Logic
# ============================================================

def create_agent_chain(vector_store):
    prompt_template = ChatPromptTemplate.from_template(
        """Você é um assistente de RH que responde perguntas sobre políticas internas da empresa.
    Use APENAS as informações do contexto abaixo para responder.
    Se não encontrar a resposta, diga claramente que não sabe responder.
    Responda em português do Brasil, de forma clara e objetiva.

    Contexto: {context}

    A pergunta: {question}

    Resposta:""")

    retriever = vector_store.as_retriever()
    
    llm = ChatOpenAI(model="gpt-4o-mini")

    chain = ({"context": retriever, "question": RunnablePassthrough()} 
             | prompt_template 
             | llm # {model: "gpt-4o-mini", tokens_used: 150, tokens_response: 400, response: "Resposta do modelo"}
             | StrOutputParser())
    
    return chain


# ============================================================
# INTERFACE
# ============================================================

st.title("Assistente RAG — Políticas Internas")

# carregar chain e vector store
chain = create_agent_chain(vector_store)

# inicia a lista de mensagens
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# exibe as mensagens na tela
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Pergunte sobre as políticas da empresa...")
if prompt :
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Buscando..."):
            answer = chain.invoke(prompt)
            st.write(answer)

    st.session_state["messages"].append({"role": "assistant", "content": answer})