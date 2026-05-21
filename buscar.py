import chromadb
from sentence_transformers import SentenceTransformer

# Cargar modelo de embeddings
modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Conectar con la base de datos Chroma
chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_or_create_collection(name="articulos")

def buscar(query, n_resultados=3):
    # 1. Generar embedding de la query
    embedding_query = modelo.encode(query).tolist()

    # 2. Buscar en Chroma
    resultados = collection.query(
        query_embeddings=[embedding_query],
        n_results=n_resultados
    )

    # 3. Formatear salida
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
            "score": 1 - distancias[i]  # convertir distancia → similitud
        })

    return respuesta

if __name__ == "__main__":
    consultas = [
        "¿cómo hacer una API en Python?",
        "diferencias entre frameworks de frontend",
        "cómo funciona la autenticación en aplicaciones web",
        "herramientas para trabajar con modelos de lenguaje"
    ]

    for q in consultas:
        print("\n==============================")
        print("Query:", q)
        print("==============================")

        resultados = buscar(q)

        for r in resultados:
            print(f"- {r['titulo']} (score: {r['score']:.4f})")
