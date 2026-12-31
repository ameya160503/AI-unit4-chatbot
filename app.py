import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

st.title("WELCOME TO AMEYA'S PROJECT:-")
AUTH_KEY=st.secrets["myauth"]
@st.cache_resource
def load_data():
    loader = PyPDFLoader('ai unit 4 prop proj.pdf')
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(docs)
    os.environ["GOOGLE_API_KEY"]=st.secrets["myapi"]
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma.from_documents(docs, embeddings)
    return db

db = load_data()

query = st.text_input("ask you question FROM unit 4 i.e-rnn,vae,gan,diffusion models,transformers,llm, xai,alignment,quick refrence")

if query:
    results = db.similarity_search(query)

    for doc in results:
        st.write(doc.page_content)
        st.write("---")
