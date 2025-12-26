from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# Setup API Key, see .env.example file
load_dotenv()

# ------------------------------------------------------------------
# 1. Setup the Data (The "Knowledge Base")
# ------------------------------------------------------------------
# In a real app, this would come from PDFs, Web pages, etc.
docs = [
    Document(page_content="LangChain is a framework for developing applications powered by language models."),
    Document(page_content="The core implementation of LangChain is in Python and JavaScript."),
    Document(page_content="RAG stands for Retrieval-Augmented Generation.")
]

# Create a Vector Store (Database) in memory
vectorstore = Chroma.from_documents(
    documents=docs, 
    embedding=OpenAIEmbeddings()
)

# Create a Retriever (The component that searches the DB)
retriever = vectorstore.as_retriever()

# ------------------------------------------------------------------
# 3. Define the Components
# ------------------------------------------------------------------

# A simple helper to join retrieved document text
def format_docs(input_docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in input_docs)

# The Prompt Template
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# The LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# ------------------------------------------------------------------
# 4. Build the Chain (LCEL - LangChain Expression Language)
# ------------------------------------------------------------------
# This is the exact snippet you requested
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ------------------------------------------------------------------
# 5. Run it
# ------------------------------------------------------------------
# We pass the question string. RunnablePassthrough() passes it to the retriever
# AND to the 'question' key in the prompt.
response = rag_chain.invoke(input("Your question:"))

print(response)