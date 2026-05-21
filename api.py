from fastapi import FastAPI, Query
from sentence_transformers import SentenceTransformer
import chromadb
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # permitir cualquier origen
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar modelo
modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Cargar base de datos
chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_or_create_collection(name="articulos")

def buscar(query, n_resultados=3):
    embedding_query = modelo.encode(query).tolist()

    resultados = collection.query(
        query_embeddings=[embedding_query],
        n_results=n_resultados
    )

    ids = resultados["ids"][0]
    documentos = resultados["documents"][0]
    metadatos = resultados["metadatas"][0]
    distancias = resultados["distances"][0]

    respuesta = []
    for i in range(len(ids)):
        respuesta.append({
            "id": ids[i],
            "titulo": metadatos[i]["titulo"],
            "contenido": documentos[i],
            "score": 1 - distancias[i]
        })

    return respuesta

@app.get("/buscar")
def endpoint_buscar(q: str = Query(..., description="Texto a buscar")):
    return buscar(q)
