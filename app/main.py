import os
import time
import datetime
import requests
import json
import uuid
import re
import logging
import base64
import hashlib
import hmac
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import Depends, FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pathlib import Path
from app.ingest import (
    delete_document_from_knowledge_base,
    format_log_message,
    ingest_single_file,
    get_knowledge_base_summary,
    get_transcript_path,
    SUPPORTED_EXTENSIONS,
    EMBEDDING_DIMENSION,
    embedding_model,
)
from pydantic import BaseModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient

# === LangChain imports ===
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain


class QuietIngestStatusFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/ingest/status/" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(QuietIngestStatusFilter())

# ===============================
# Load .env
# ===============================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("QDRANT_COLLECTION", "vectorbase_proyekakhir")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "admin123")
AUTH_SECRET = os.getenv("AUTH_SECRET") or GEMINI_API_KEY or "local-development-secret"
AUTH_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "86400"))

# ===============================
# Initialize Core Components
# ===============================
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.2
)

app = FastAPI(title="Chatbot Proyek Akhir")
app.mount("/static", StaticFiles(directory="static"), name="static")
auth_scheme = HTTPBearer(auto_error=False)


@app.get("/")
def index():
    return FileResponse("static/index.html")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

INGEST_JOBS = {}


class QueryInput(BaseModel):
    query: str


class LoginInput(BaseModel):
    username: str
    password: str


def normalize_username(username: str) -> str:
    return username.strip().lower()


def create_auth_token(username: str) -> str:
    expires_at = int(time.time()) + AUTH_TOKEN_TTL_SECONDS
    payload = f"{username}:{expires_at}"
    signature = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    raw_token = f"{payload}:{signature}"
    return base64.urlsafe_b64encode(raw_token.encode("utf-8")).decode("utf-8")


def verify_auth_token(token: str) -> str:
    try:
        decoded = base64.urlsafe_b64decode(token.encode("utf-8")).decode("utf-8")
        username, expires_at_text, signature = decoded.rsplit(":", 2)
        expires_at = int(expires_at_text)
    except Exception:
        raise HTTPException(status_code=401, detail="Token login tidak valid")

    payload = f"{username}:{expires_at}"
    expected_signature = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(status_code=401, detail="Token login tidak valid")

    if expires_at < int(time.time()):
        raise HTTPException(status_code=401, detail="Sesi login sudah berakhir")

    return username


def require_auth(credentials: HTTPAuthorizationCredentials = Depends(auth_scheme)) -> str:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Login diperlukan")

    return verify_auth_token(credentials.credentials)


@app.post("/auth/login")
def login(data: LoginInput):
    username = normalize_username(data.username)
    username_ok = hmac.compare_digest(username, normalize_username(APP_USERNAME))
    password_ok = hmac.compare_digest(data.password, APP_PASSWORD)

    if not username_ok or not password_ok:
        raise HTTPException(status_code=401, detail="Username atau password salah")

    return {
        "token": create_auth_token(username),
        "username": username,
        "expires_in": AUTH_TOKEN_TTL_SECONDS,
    }


@app.get("/auth/me")
def current_user(username: str = Depends(require_auth)):
    return {"username": username}


def add_ingest_log(job_id: str, message: str):
    if job_id in INGEST_JOBS:
        INGEST_JOBS[job_id]["logs"].append(format_log_message(message))


def run_ingest_job(job_id: str, file_path: Path, force_reingest: bool = False):
    try:
        INGEST_JOBS[job_id]["status"] = "running"
        add_ingest_log(job_id, "[START] Proses ingest dimulai...")

        result = ingest_single_file(
            file_path,
            log_callback=lambda message: add_ingest_log(job_id, message),
            force_reingest=force_reingest,
        )

        INGEST_JOBS[job_id]["status"] = result.get("status", "success")
        INGEST_JOBS[job_id]["result"] = result

        add_ingest_log(job_id, "[DONE] Proses ingest selesai.")

    except Exception as e:
        INGEST_JOBS[job_id]["status"] = "error"
        INGEST_JOBS[job_id]["error"] = str(e)
        add_ingest_log(job_id, f"[ERROR] {str(e)}")


@app.get("/health")
def health_check():
    try:
        collection_exists = client.collection_exists(collection_name=COLLECTION)

        return {
            "status": "ok",
            "qdrant_url": QDRANT_URL,
            "collection": COLLECTION,
            "collection_exists": collection_exists
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.post("/ingest/upload")
async def upload_and_ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    username: str = Depends(require_auth),
):
    filename = Path(file.filename).name
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format file tidak didukung: {suffix}"
        )

    file_path = DATA_DIR / filename

    try:
        content = await file.read()
        file_path.write_bytes(content)

        job_id = uuid.uuid4().hex

        INGEST_JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "file": filename,
            "logs": [
                f"[QUEUE] File diterima: {filename}",
                "[QUEUE] Menunggu proses ingest dimulai..."
            ],
            "result": None,
            "error": None,
        }

        background_tasks.add_task(run_ingest_job, job_id, file_path)

        return {
            "status": "queued",
            "job_id": job_id,
            "file": filename,
            "message": "File berhasil diupload. Proses ingest berjalan di background."
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    
@app.get("/ingest/status/{job_id}")
def get_ingest_status(job_id: str, username: str = Depends(require_auth)):
    job = INGEST_JOBS.get(job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job ingest tidak ditemukan"
        )

    return job

@app.get("/knowledge-base")
def knowledge_base(username: str = Depends(require_auth)):
    try:
        return get_knowledge_base_summary()
    except Exception as e:
        error_text = str(e)

        if is_qdrant_storage_error(error_text):
            return {
                "collection": COLLECTION,
                "total_files": 0,
                "total_chunks": 0,
                "items": [],
                "status": "error",
                "error": "QDRANT_STORAGE_ERROR",
                "message": (
                    "Qdrant gagal membaca storage collection. "
                    "Folder qdrant_storage/collection kemungkinan rusak atau tidak konsisten. "
                    "Reset/recreate collection Qdrant lalu ingest ulang dokumen dari folder data."
                ),
                "detail": error_text,
            }

        raise HTTPException(status_code=500, detail=error_text)


@app.post("/knowledge-base/{filename}/reingest")
def reingest_knowledge_document(filename: str, background_tasks: BackgroundTasks, username: str = Depends(require_auth)):
    safe_filename = Path(filename).name
    file_path = DATA_DIR / safe_filename

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"File lokal tidak ditemukan di folder data: {safe_filename}"
        )

    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format file tidak didukung: {suffix}"
        )

    job_id = uuid.uuid4().hex

    INGEST_JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "file": safe_filename,
        "logs": [
            f"[QUEUE] Re-ingest diminta: {safe_filename}",
            "[QUEUE] Menunggu proses re-ingest dimulai..."
        ],
        "result": None,
        "error": None,
    }

    background_tasks.add_task(run_ingest_job, job_id, file_path, True)

    return {
        "status": "queued",
        "job_id": job_id,
        "file": safe_filename,
        "message": "Re-ingest berjalan di background."
    }


@app.get("/knowledge-base/{filename}/transcript")
def download_audio_transcript(filename: str, username: str = Depends(require_auth)):
    safe_filename = Path(filename).name
    transcript_path = get_transcript_path(safe_filename, data_folder=str(DATA_DIR))

    if not transcript_path.exists() or not transcript_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Transkrip tidak ditemukan untuk file: {safe_filename}"
        )

    return FileResponse(
        transcript_path,
        media_type="text/plain; charset=utf-8",
        filename=f"{safe_filename}.transcript.txt",
    )


@app.delete("/knowledge-base/{filename}")
def delete_knowledge_document(filename: str, username: str = Depends(require_auth)):
    result = delete_document_from_knowledge_base(filename, data_folder=str(DATA_DIR))

    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result["message"])

    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])

    return result

global_memory = ConversationBufferMemory(
    memory_key="chat_history",
    input_key="query",
    return_messages=True
)


HISTORY_DIR = Path("logs")
HISTORY_DIR.mkdir(exist_ok=True)

HISTORY_FILE = HISTORY_DIR / "testing_history.json"


def load_testing_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_testing_history(
    query: str,
    answer: str = "",
    sources=None,
    chunks_found: int = 0,
    execution_time: float = 0,
    status: str = "success",
    mode: str = "rag_chat",
    error: str | None = None,
    context_len: int = 0,
    retrieval_time: float | None = None,
    generation_time: float | None = None,
    step_times=None,
):
    if sources is None:
        sources = []

    history = load_testing_history()

    record = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "answer": answer,
        "sources": sources,
        "chunks_found": chunks_found,
        "execution_time": execution_time,
        "status": status,
        "mode": mode,
        "error": error,
        "context_len": context_len,
        "sources_count": len(sources),
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "step_times": step_times or [],
    }

    history.insert(0, record)

    # Batasi agar file tidak terlalu besar
    history = history[:500]

    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

# ======================================================
# SERPAPI � GOOGLE IMAGES SCRAPER
# ======================================================
def search_images_serpapi(query: str, max_results: int = 5):
    api_key = SERPAPI_API_KEY
    if not api_key:
        print(format_log_message("[WARNING] SERPAPI_API_KEY belum di .env"))
        return []

    url = "https://serpapi.com/search"
    params = {
        "q": query,
        "engine": "google_images",
        "api_key": api_key
    }

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()

        results = data.get("images_results", [])
        return [img.get("original") for img in results[:max_results] if img.get("original")]

    except Exception as e:
        print(format_log_message(f"[ERROR] SerpAPI Image Search error: {e}"))
        return []


def is_greeting(query: str) -> bool:
    normalized = re.sub(r"[^a-zA-Z'\s]", "", query.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    compact = normalized.replace(" ", "")
    collapsed = re.sub(r"(.)\1+", r"\1", compact)

    greetings = {
        "halo",
        "hallo",
        "hai",
        "hi",
        "hello",
        "hey",
        "pagi",
        "siang",
        "sore",
        "malam",
        "assalamualaikum",
        "assalamu'alaikum",
    }

    return compact in greetings or collapsed in greetings


def is_qdrant_storage_error(error_text: str) -> bool:
    lowered = error_text.lower()
    return (
        "outputtoosmall" in lowered
        or "read operations failed" in lowered
        or ("task" in lowered and "panicked" in lowered)
    )


def normalize_for_search(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_last_human_query() -> str:
    for message in reversed(global_memory.chat_memory.messages):
        if getattr(message, "type", "") == "human":
            return message.content

    return ""


def build_retrieval_query(query: str) -> str:
    normalized = normalize_for_search(query)
    short_followups = {
        "ada lagi",
        "apakah ada lagi",
        "lainnya",
        "yang lain",
        "selain itu",
        "lanjut",
    }

    if len(normalized.split()) <= 3 or normalized in short_followups:
        previous_query = get_last_human_query()
        if previous_query:
            return f"{previous_query}\n{query}"

    return query


def keyword_score(query: str, text: str) -> float:
    normalized_query = normalize_for_search(query)
    normalized_text = normalize_for_search(text)

    if not normalized_query or not normalized_text:
        return 0.0

    score = 0.0
    if normalized_query in normalized_text:
        score += 5.0

    terms = [
        term for term in normalized_query.split()
        if len(term) > 3 and term not in {"yang", "dapat", "berupa", "atau", "lagi"}
    ]

    if not terms:
        return score

    matched_terms = sum(1 for term in terms if term in normalized_text)
    return score + (matched_terms / len(terms))


def keyword_search_points(query: str, limit: int = 5):
    scored_points = []
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION,
            limit=100,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            text = payload.get("text", "")
            score = keyword_score(query, text)

            if score > 0:
                scored_points.append({
                    "id": point.id,
                    "score": score,
                    "payload": payload,
                })

        if next_offset is None:
            break

    scored_points.sort(key=lambda item: item["score"], reverse=True)
    return scored_points[:limit]


def retrieve_context_chunks(query: str, vector_limit: int = 12, final_limit: int = 8):
    query_vector = embedding_model.embed_query(
        query,
        output_dimensionality=EMBEDDING_DIMENSION,
    )

    vector_hits = client.search(
        collection_name=COLLECTION,
        query_vector=query_vector,
        limit=vector_limit
    )

    combined = {}

    for hit in vector_hits:
        combined[hit.id] = {
            "id": hit.id,
            "score": float(hit.score),
            "payload": hit.payload or {},
        }

    for item in keyword_search_points(query):
        existing = combined.get(item["id"])
        boosted_score = 0.75 + (item["score"] * 0.08)

        if existing:
            existing["score"] += boosted_score
        else:
            combined[item["id"]] = {
                "id": item["id"],
                "score": boosted_score,
                "payload": item["payload"],
            }

    return sorted(
        combined.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:final_limit]


@app.get("/testing-history")
def get_testing_history(username: str = Depends(require_auth)):
    history = load_testing_history()

    return {
        "total": len(history),
        "items": history
    }


@app.delete("/testing-history")
def clear_testing_history(username: str = Depends(require_auth)):
    HISTORY_FILE.write_text("[]", encoding="utf-8")

    return {
        "status": "success",
        "message": "Riwayat pengujian berhasil dihapus"
    }


# ======================================================
# MAIN WEBHOOK ENDPOINT
# ======================================================
@app.post("/webhook")
async def webhook(data: QueryInput, username: str = Depends(require_auth)):
    start_time = time.perf_counter()
    query = data.query.strip()

    print(format_log_message(f"[QUERY] {query}"))

    if not query:
        return {
            "answer": "Silakan tulis pertanyaan dulu ya.",
            "images": [],
            "sources": [],
            "context_len": 0,
            "chunks_found": 0,
            "execution_time": round(time.perf_counter() - start_time, 3),
        }

    lower_q = query.lower()

    image_keywords = [
        "gambar", "foto",
        "tampilkan gambar", "tunjukkan gambar",
        "show image", "image of"
    ]

    wants_image = any(kw in lower_q for kw in image_keywords)

    # ============================
    # HANDLE IMAGE REQUEST
    # ============================
    if wants_image:
        search_q = query
        for kw in image_keywords:
            if kw in lower_q:
                idx = lower_q.find(kw)
                tail = query[idx + len(kw):].strip()
                if tail:
                    search_q = tail
                break

        print(format_log_message(f"[IMAGE] Searching images (SerpAPI) for: {search_q}"))

        images = search_images_serpapi(search_q, max_results=5)

        if images:
            img_md = "\n".join([f"![img]({url})" for url in images])
            execution_time = round(time.perf_counter() - start_time, 3)

            response_data = {
                "answer": f"Saya menemukan {len(images)} gambar untuk **'{search_q}'**:\n\n{img_md}",
                "images": images,
                "sources": [],
                "context_len": 0,
                "chunks_found": 0,
                "execution_time": execution_time
            }

            save_testing_history(
                query=query,
                answer=response_data["answer"],
                sources=[],
                chunks_found=0,
                execution_time=execution_time,
                status="success",
                mode="image_search"
            )

            return response_data

        execution_time = round(time.perf_counter() - start_time, 3)

        response_data = {
            "answer": f"Maaf, saya tidak menemukan gambar untuk **'{search_q}'**.",
            "images": [],
            "sources": [],
            "context_len": 0,
            "chunks_found": 0,
            "execution_time": execution_time
        }

        save_testing_history(
            query=query,
            answer=response_data["answer"],
            sources=[],
            chunks_found=0,
            execution_time=execution_time,
            status="success",
            mode="image_search"
        )

        return response_data

    if is_greeting(query):
        execution_time = round(time.perf_counter() - start_time, 3)
        answer = "Halo! Ada yang bisa saya bantu terkait knowledge base atau dokumen yang sudah di-ingest?"

        save_testing_history(
            query=query,
            answer=answer,
            sources=[],
            chunks_found=0,
            execution_time=execution_time,
            status="success",
            mode="direct_chat"
        )

        return {
            "answer": answer,
            "images": [],
            "sources": [],
            "context_len": 0,
            "chunks_found": 0,
            "execution_time": execution_time
        }

    # =====================================================================
    # NORMAL CHAT MODE � QDRANT RETRIEVAL
    # =====================================================================
    try:
        step_times = []

        t0 = time.perf_counter()
        retrieval_query = build_retrieval_query(query)
        search_result = retrieve_context_chunks(retrieval_query)
        retrieval_time = time.perf_counter() - t0
        step_times.append({
            "step": "retrieve_context",
            "duration": round(retrieval_time, 3),
        })

        context_chunks = []
        sources = set()

        for hit in search_result:
            payload = hit.get("payload", {})
            text = payload.get("text", "")
            src = payload.get("source", "Unknown Source")
            score = hit.get("score", 0)

            context_chunks.append(f"[{src} | score={score:.3f}] {text}")
            sources.add(src)

        context = "\n\n".join(context_chunks)

        prompt = PromptTemplate(
            input_variables=["context", "chat_history", "query"],
            template="""Kamu adalah asisten AI untuk menjawab berdasarkan knowledge base.
Jawab dengan bahasa Indonesia yang rapi, jelas, dan mudah dibaca.

Aturan jawaban:
1. Gunakan teks biasa. Jangan gunakan Markdown seperti **tebal**, *miring*, heading dengan #, atau bullet simbol.
2. Jika jawaban berupa daftar, gunakan format angka: 1. ..., 2. ..., 3. ...
3. Mulai langsung dari jawaban, tanpa mengulang pertanyaan pengguna.
4. Jangan menebak atau menambahkan informasi di luar konteks.
5. Jangan menulis bagian "Sumber:" di jawaban, karena sumber akan ditampilkan otomatis oleh sistem.
6. Jika konteks tidak cukup, katakan bahwa informasi tersebut belum ditemukan di knowledge base.
7. Jika konteks berisi daftar bernomor atau berhuruf yang menjawab pertanyaan, tuliskan semua item relevan yang ada di daftar tersebut.

Konteks:
{context}

Riwayat:
{chat_history}

Pertanyaan:
{query}

Jawaban:
"""
        )

        t0 = time.perf_counter()
        chain = LLMChain(llm=model, prompt=prompt, memory=global_memory)
        answer = chain.run(context=context, query=query)
        generation_time = time.perf_counter() - t0
        step_times.append({
            "step": "generate_answer",
            "duration": round(generation_time, 3),
        })

        total_time = time.perf_counter() - start_time
        print(format_log_message(f"[DONE] Query selesai dalam {total_time:.3f}s"))

        response_data = {
            "answer": answer,
            "images": [],
            "sources": list(sources),
            "context_len": len(context),
            "chunks_found": len(search_result),
            "execution_time": round(total_time, 3),
            "retrieval_time": round(retrieval_time, 3),
            "generation_time": round(generation_time, 3),
            "step_times": step_times,
        }

        save_testing_history(
            query=query,
            answer=answer,
            sources=list(sources),
            chunks_found=len(search_result),
            execution_time=round(total_time, 3),
            status="success",
            mode="rag_chat",
            context_len=len(context),
            retrieval_time=round(retrieval_time, 3),
            generation_time=round(generation_time, 3),
            step_times=step_times,
        )

        return response_data

    except Exception as e:
        import traceback

        error_text = str(e)
        trace_text = traceback.format_exc()
        execution_time = round(time.perf_counter() - start_time, 3)

        print(format_log_message(f"[ERROR] {e}"))

        if is_qdrant_storage_error(error_text):
            answer = (
                "Qdrant sedang gagal membaca storage collection. "
                "Ini biasanya terjadi karena folder `qdrant_storage` rusak atau collection dibuat ulang dengan data vector yang tidak utuh. "
                "Solusinya: reset/recreate collection Qdrant lalu jalankan ingest ulang dari menu knowledge base."
            )

            save_testing_history(
                query=query,
                answer=answer,
                sources=[],
                chunks_found=0,
                execution_time=execution_time,
                status="error",
                mode="rag_chat",
                error=error_text
            )

            return {
                "answer": answer,
                "images": [],
                "sources": [],
                "context_len": 0,
                "chunks_found": 0,
                "execution_time": execution_time,
                "error": "QDRANT_STORAGE_ERROR"
            }

        save_testing_history(
            query=query,
            answer="",
            sources=[],
            chunks_found=0,
            execution_time=execution_time,
            status="error",
            mode="rag_chat",
            error=error_text
        )

        return {
            "error": error_text,
            "trace": trace_text,
            "execution_time": execution_time
        }
