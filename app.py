import os
import google.generativeai as genai
from flask import Flask, request, jsonify, render_template
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain.docstore.document import Document
from dotenv import load_dotenv

load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# --- Gemini API Configuration ---
try:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables.")
    genai.configure(api_key=api_key)
    llm = genai.GenerativeModel('gemini-2.5-flash')
except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    llm = None


# --- Embedding Model Setup ---
model_name = 'hkunlp/instructor-large'
model_kwargs = {'device': 'cpu'} # Change to {'device': 'cuda'} if you have a GPU
encode_kwargs = {'normalize_embeddings': True}
embeddings = HuggingFaceInstructEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs,
    cache_folder='./model_cache'
)

# --- ChromaDB Persistent Storage Setup ---
persist_directory = 'db_chroma'
collection_name = 'schema_collection'
vector_store = Chroma(
    collection_name=collection_name,
    embedding_function=embeddings,
    persist_directory=persist_directory
)

def format_schema_for_embedding(table_name, columns, description, keywords):
    """Formats the schema details into a single string for vector embedding."""
    columns_str = ", ".join(columns)
    keywords_str = ", ".join(keywords)
    return (
        f"Represent the database table schema for retrieval: "
        f"Table Name: {table_name}. "
        f"Columns: {columns_str}. "
        f"Description: {description}. "
        f"Keywords: {keywords_str}."
    )

# --- Flask Routes ---
@app.route('/')
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/add_schema', methods=['POST'])
def add_schema():
    """Endpoint to add a new table schema to the vector store."""
    global vector_store

    try:
        data = request.get_json()
        table_name = data.get('table_name')
        columns = data.get('columns', [])
        description = data.get('description', '')
        keywords = data.get('keywords', [])

        if not all([table_name, columns, description]):
            return jsonify({'status': 'error', 'message': 'Missing required fields: table_name, columns, description.'}), 400

        formatted_text = format_schema_for_embedding(table_name, columns, description, keywords)
        
        # **FIX**: Convert the list of columns into a single comma-separated string
        # ChromaDB metadata does not support lists, only simple types like strings.
        columns_as_string = ", ".join(columns)
        new_doc = Document(page_content=formatted_text, metadata={'table_name': table_name, 'columns': columns_as_string})

        vector_store.add_documents([new_doc])
        vector_store.persist()
            
        return jsonify({'status': 'success', 'message': f"Schema for table '{table_name}' added successfully."})

    except Exception as e:
        app.logger.error(f"Error in add_schema: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/query_schema', methods=['POST'])
def query_schema():
    """Endpoint to query for relevant tables based on a natural language prompt."""
    global vector_store

    if vector_store._collection.count() == 0:
        return jsonify({'status': 'error', 'message': 'Vector store is empty. Add a schema first.'}), 400

    try:
        data = request.get_json()
        query = data.get('query')
        if not query:
            return jsonify({'status': 'error', 'message': 'Query cannot be empty.'}), 400
        
        instructed_query = f"Represent the user question for retrieving relevant database tables: {query}"
        results = vector_store.max_marginal_relevance_search(instructed_query, k=3, fetch_k=10)
        relevant_tables = [doc.metadata['table_name'] for doc in results]
        
        return jsonify({'status': 'success', 'relevant_tables': relevant_tables})

    except Exception as e:
        app.logger.error(f"Error in query_schema: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/generate_sql', methods=['POST'])
def generate_sql():
    """
    Finds relevant table schemas from the vector DB based on a user query,
    and uses an LLM to generate an SQL query.
    """
    if not llm:
        return jsonify({'status': 'error', 'message': 'Gemini API not configured. Check server logs.'}), 500
        
    if vector_store._collection.count() == 0:
        return jsonify({'status': 'error', 'message': 'Vector store is empty. Add a schema first.'}), 400

    try:
        data = request.get_json()
        query = data.get('query')
        if not query:
            return jsonify({'status': 'error', 'message': 'Query cannot be empty.'}), 400

        # 1. Retrieve relevant schemas from the vector store
        instructed_query = f"Represent the user question for retrieving relevant database tables: {query}"
        # We fetch more results to build a richer context
        relevant_docs = vector_store.max_marginal_relevance_search(instructed_query, k=3, fetch_k=10)

        if not relevant_docs:
            return jsonify({'status': 'error', 'message': 'Could not find any relevant tables for your query.'}), 404

        # 2. Construct the context for the LLM
        context = "You are a SQL expert. Given the following database schemas, write a SQL query that answers the user's question. Only output the SQL query and nothing else.\n\n--- CONTEXT ---\n"
        for doc in relevant_docs:
            table_name = doc.metadata['table_name']
            columns = doc.metadata['columns']
            context += f"Table: {table_name}, Columns: [{columns}]\n"
        context += "--- END CONTEXT ---\n\n"

        # 3. Construct the final prompt
        prompt = context + f"--- QUESTION ---\n{query}\n--- END QUESTION ---\n\nSQL QUERY:"

        # 4. Call the Gemini API to generate the SQL
        response = llm.generate_content(prompt)
        
        # Clean up the response to get just the SQL
        generated_sql = response.text.strip().replace('```sql', '').replace('```', '').strip()

        return jsonify({'status': 'success', 'sql_query': generated_sql})

    except Exception as e:
        app.logger.error(f"Error in generate_sql: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# --- Main Execution ---

if __name__ == '__main__':
    os.makedirs('./model_cache', exist_ok=True)
    app.run(debug=True, port=5001)
