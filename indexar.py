import chromadb
from sentence_transformers import SentenceTransformer
import hashlib

# ============================
# 1. Cargar modelo de embeddings (HuggingFace)
# ============================
print("Cargando modelo de embeddings...")
modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ============================
# 2. Crear base de datos Chroma
# ============================
chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_or_create_collection(name="articulos")

# ============================
# Funciones auxiliares
# ============================

def hash_texto(texto):
    """Devuelve un hash MD5 del contenido para detectar cambios."""
    return hashlib.md5(texto.encode()).hexdigest()

def existe_articulo(id):
    """Comprueba si un artículo ya está indexado."""
    res = collection.get(ids=[id])
    return len(res["ids"]) > 0

def obtener_hash_guardado(id):
    """Devuelve el hash guardado en Chroma para un artículo."""
    res = collection.get(ids=[id])
    if len(res["metadatas"]) == 0:
        return None
    return res["metadatas"][0].get("hash")

# ============================
# 3. Dataset de artículos
# ============================
articulos = [
    {"id": "1", "titulo": "FastAPI vs Flask", "contenido": "FastAPI ofrece validación automática con Pydantic, documentación Swagger integrada y mejor rendimiento asíncrono que Flask."},
    {"id": "2", "titulo": "React vs Vue", "contenido": "React tiene un ecosistema más grande y es mantenido por Meta. Vue tiene una curva de aprendizaje más suave y una sintaxis más intuitiva."},
    {"id": "3", "titulo": "PostgreSQL para principiantes", "contenido": "PostgreSQL es una base de datos relacional open source con soporte para JSON, búsqueda de texto completo y extensiones como pgvector."},
    {"id": "4", "titulo": "Introducción a los LLMs", "contenido": "Los Large Language Models son redes neuronales entrenadas para predecir la siguiente palabra. GPT-4, Claude y Gemini son ejemplos populares."},
    {"id": "5", "titulo": "Despliegue con Docker", "contenido": "Docker permite empaquetar aplicaciones en contenedores que se ejecutan de forma consistente en cualquier entorno."},
    {"id": "6", "titulo": "Autenticación JWT", "contenido": "JSON Web Tokens permiten transmitir información verificada entre partes. Se usan para autenticación stateless en APIs REST."},
    {"id": "7", "titulo": "LangChain para agentes", "contenido": "LangChain simplifica la construcción de aplicaciones con LLMs, proporcionando abstracciones para cadenas, agentes y memoria."},
    {"id": "8", "titulo": "Python vs JavaScript para IA", "contenido": "Python domina el ecosistema de IA gracias a librerías como NumPy, PyTorch y HuggingFace. JavaScript tiene opciones como TensorFlow.js pero es menos maduro."},
]

# ============================
# 4. Indexación incremental
# ============================
print("Iniciando indexación incremental...\n")

ids_actuales = [a["id"] for a in articulos]

# 4.1 Eliminar artículos que ya no existen
ids_en_chroma = collection.get()["ids"]

for id in ids_en_chroma:
    if id not in ids_actuales:
        print(f"🗑️ Eliminando artículo {id} (ya no existe en el dataset)")
        collection.delete(ids=[id])

# 4.2 Indexar o actualizar artículos
for articulo in articulos:
    id = articulo["id"]
    texto = articulo["titulo"] + " " + articulo["contenido"]
    titulo = articulo["titulo"]
    nuevo_hash = hash_texto(texto)

    if existe_articulo(id):
        hash_guardado = obtener_hash_guardado(id)

        if hash_guardado == nuevo_hash:
            print(f"⏭️  Saltando artículo {id} (sin cambios)")
            continue
        else:
            print(f"🔄 Reindexando artículo {id} (contenido modificado)")
            collection.delete(ids=[id])
    else:
        print(f"➕ Indexando artículo nuevo {id}")

    # Generar embedding
    embedding = modelo.encode(texto).tolist()

    # Guardar en Chroma
    collection.add(
        ids=[id],
        embeddings=[embedding],
        metadatas=[{"titulo": titulo, "hash": nuevo_hash}],
        documents=[texto]
    )

print("\nIndexación incremental completada con éxito.")

# ============================
# 5. Estadísticas de tokens y coste
# ============================

def contar_tokens(texto):
    # aproximación simple: 1 token ≈ 0.75 palabras
    palabras = len(texto.split())
    return int(palabras / 0.75)

total_tokens = 0

for articulo in articulos:
    total_tokens += contar_tokens(articulo["contenido"])

coste_estimado = total_tokens * 0.000001  # coste ficticio

print("\n===== Estadísticas =====")
print(f"Tokens procesados: {total_tokens}")
print(f"Coste estimado: {coste_estimado:.6f} €")
