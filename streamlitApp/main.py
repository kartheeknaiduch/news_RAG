import os
import streamlit as st

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQAWithSourcesChain


from dotenv import load_dotenv
load_dotenv()

st.title("News Research Tool")
st.sidebar.title("News article URLs")

main_placeholder = st.empty()
folder_name = "faiss_index"
llm = ChatOpenAI(temperature=0.6, max_tokens=500, model_name='gpt-3.5-turbo')

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_btn = st.sidebar.button("Process URLs")

if process_url_btn:

    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Gathering URL data...")
    documents = loader.load()

    main_placeholder.text("Preprocessing data...")
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n','\n', ' '],
        chunk_size=1000
    )

    chunks = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()

    main_placeholder.text("Parsing data")
    index_openai = FAISS.from_documents(chunks, embeddings)

    # Save the FAISS index
    index_openai.save_local(folder_name)


query = main_placeholder.text_input("Question: ")
print(query)
if query:
    if os.path.exists(folder_name):
        index_openai = FAISS.load_local(folder_name, OpenAIEmbeddings(), allow_dangerous_deserialization=True)
        main_placeholder.text("inferencing...")
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=index_openai.as_retriever())
        result = chain.invoke({"question": query})
        main_placeholder.empty()
        st.header("Answer")
        st.write(result["answer"])

        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources:")
            sources_list = sources.split("\n")  # Split the sources by newline
            for source in sources_list:
                st.write(source)
