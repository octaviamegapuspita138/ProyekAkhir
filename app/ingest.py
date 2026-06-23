import os
import time
import uuid
import datetime
import json
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    Filter,
    FilterSelector,
    FieldCondition,
    MatchValue,
    PointStruct,
    PointIdsList,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from google import genai

import docx
import PyPDF2


# ===============================
# Load environment
# ===============================
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("QDRANT_COLLECTION", "vectorbase_proyekakhir")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Model untuk embedding dokumen
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1024"))
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE") or None
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

# Model untuk transkripsi audio
GEMINI_AUDIO_MODEL = os.getenv("GEMINI_AUDIO_MODEL", "gemini-2.5-flash")
AUDIO_TRANSCRIBER = os.getenv("AUDIO_TRANSCRIBER", "local").strip().lower()
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")


# ===============================
# Supported file extensions
# ===============================
TEXT_EXTENSIONS = {".txt", ".pdf", ".docx", ".json"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | AUDIO_EXTENSIONS
TRANSCRIPT_DIR = Path("data") / "transcripts"


# ===============================
# Logging helpers
# ===============================
def current_log_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_log_message(message: str) -> str:
    if message.startswith("[20") and "] " in message[:24]:
        return message

    return f"[{current_log_time()}] {message}"


def write_log(message: str, log_callback=None) -> None:
    formatted_message = format_log_message(message)
    print(formatted_message)

    if log_callback:
        log_callback(formatted_message)


def format_elapsed(seconds: float) -> str:
    return f"{seconds:.3f}s"


# ===============================
# Local embedding model BGE-M3
# ===============================
class LocalBGEEmbeddings:
    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ValueError(
                    "Local embedding membutuhkan package sentence-transformers. "
                    "Install dependency dengan: pip install -r requirements.txt"
                ) from exc

            kwargs = {}
            if self.device:
                kwargs["device"] = self.device

            self._model = SentenceTransformer(self.model_name, **kwargs)

        return self._model

    def embed_documents(self, texts, output_dimensionality=None):
        if not texts:
            return []

        model = self._load_model()
        vectors = model.encode(
            list(texts),
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True, 
            show_progress_bar=False,
        )

        return vectors.tolist()

    def embed_query(self, text, output_dimensionality=None):
        vectors = self.embed_documents([text], output_dimensionality=output_dimensionality)
        return vectors[0]


embedding_model = LocalBGEEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    device=EMBEDDING_DEVICE,
)


# ===============================
# Reader functions
# ===============================
def read_txt(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(file_path: Path) -> str:
    text = ""

    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)

        for page in reader.pages:
            text += page.extract_text() or ""

    return text


def read_docx(file_path: Path) -> str:
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])


def read_json(file_path: Path) -> str:
    raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text

    return json.dumps(data, ensure_ascii=False, indent=2)


def get_transcript_path(file_path_or_name: str | Path, data_folder: str = "data") -> Path:
    safe_filename = Path(file_path_or_name).name
    return Path(data_folder) / "transcripts" / f"{safe_filename}.txt"


def save_audio_transcript(file_path: Path, transcript: str, data_folder: str = "data") -> Path:
    transcript_path = get_transcript_path(file_path.name, data_folder=data_folder)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(transcript, encoding="utf-8")
    return transcript_path


def transcribe_audio_with_faster_whisper(file_path: Path) -> str:
    """
    Transkripsi audio lokal menggunakan faster-whisper.
    Lebih cocok untuk ingest karena tidak tergantung kondisi server Gemini.
    """

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ValueError(
            "AUDIO_TRANSCRIBER=local membutuhkan package faster-whisper. "
            "Install dulu dengan: pip install faster-whisper"
        ) from exc

    write_log(f"[AUDIO] Transcribing audio locally: {file_path.name}")
    write_log(
        f"[AUDIO] Whisper model={WHISPER_MODEL_SIZE}, "
        f"device={WHISPER_DEVICE}, compute_type={WHISPER_COMPUTE_TYPE}"
    )

    model = WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )

    segments, info = model.transcribe(
        str(file_path),
        beam_size=5,
        vad_filter=True,
    )

    write_log(
        f"[AUDIO] Detected language: {info.language} "
        f"(probability={info.language_probability:.2f})"
    )

    transcript_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
    transcript = "\n".join(transcript_parts)
    save_audio_transcript(file_path, transcript)

    return transcript


def transcribe_audio_with_gemini(file_path: Path) -> str:
    """
    Mengubah file audio menjadi teks menggunakan Gemini.
    Audio tidak langsung masuk ke Qdrant.
    Audio -> transkrip teks -> chunk -> embedding -> Qdrant.
    """

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY belum diisi di file .env")

    write_log(f"[AUDIO] Transcribing audio: {file_path.name}")

    client = genai.Client(api_key=GEMINI_API_KEY)

    uploaded_file = client.files.upload(file=str(file_path))

    prompt = """
Transkripsikan isi audio berikut menjadi teks.

Aturan:
1. Gunakan bahasa asli dari audio.
2. Jangan membuat ringkasan.
3. Jangan menambahkan informasi di luar audio.
4. Jika ada bagian yang tidak jelas, tulis [tidak terdengar jelas].
5. Keluarkan hanya teks transkripsi.
"""

    max_retries = 5
    retry_delay_seconds = 45

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_AUDIO_MODEL,
                contents=[prompt, uploaded_file],
            )
            break
        except Exception as e:
            error_text = str(e)

            if is_retryable_external_error(error_text) and attempt < max_retries:
                write_log(
                    f"[AUDIO RETRY] Gemini sedang sibuk/error sementara. "
                    f"Percobaan {attempt}/{max_retries}. Tunggu {retry_delay_seconds} detik..."
                )
                time.sleep(retry_delay_seconds)
                continue

            raise e

    transcript = response.text or ""
    save_audio_transcript(file_path, transcript)

    # Hapus file dari Files API kalau memungkinkan.
    # Jika gagal, proses ingest tetap lanjut.
    try:
        client.files.delete(name=uploaded_file.name)
    except Exception:
        pass

    return transcript


def transcribe_audio(file_path: Path) -> str:
    if AUDIO_TRANSCRIBER in {"local", "faster-whisper", "whisper"}:
        return transcribe_audio_with_faster_whisper(file_path)

    if AUDIO_TRANSCRIBER == "gemini":
        return transcribe_audio_with_gemini(file_path)

    raise ValueError(
        "AUDIO_TRANSCRIBER tidak dikenal. "
        "Gunakan 'local' untuk faster-whisper atau 'gemini' untuk Gemini."
    )


def read_file(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return read_txt(file_path)

    if suffix == ".pdf":
        return read_pdf(file_path)

    if suffix == ".docx":
        return read_docx(file_path)

    if suffix == ".json":
        return read_json(file_path)

    if suffix in AUDIO_EXTENSIONS:
        return transcribe_audio(file_path)

    return ""


def iter_supported_files(folder: str):
    folder_path = Path(folder)

    if not folder_path.exists():
        write_log(f"[WARNING] Folder tidak ditemukan: {folder}")
        return

    for path in folder_path.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        yield path


# ===============================
# Qdrant helper
# ===============================
def is_file_already_uploaded(client, collection_name: str, filename: str) -> bool:
    """
    Cek apakah file sudah pernah diupload ke Qdrant berdasarkan metadata source.
    Penting: audio dicek sebelum ditranskrip supaya tidak boros quota Gemini.
    """

    try:
        res = client.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
            limit=1,
        )

        return len(res[0]) > 0

    except Exception:
        return False


def build_source_filter(filename: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(
                key="source",
                match=MatchValue(value=filename),
            )
        ]
    )


def count_document_chunks(client, collection_name: str, filename: str) -> int:
    scroll_filter = build_source_filter(filename)
    deleted_chunks = 0
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=1000,
            offset=next_offset,
            with_payload=False,
            with_vectors=False,
        )

        deleted_chunks += len(points)

        if next_offset is None:
            break

    return deleted_chunks


def delete_document_chunks(client, collection_name: str, filename: str) -> int:
    deleted_chunks = count_document_chunks(client, collection_name, filename)

    if deleted_chunks == 0:
        return 0

    client.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(filter=build_source_filter(filename)),
        wait=True,
    )

    return deleted_chunks


def delete_stale_document_chunks(
    client,
    collection_name: str,
    filename: str,
    keep_chunk_count: int,
) -> int:
    stale_ids = []
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=build_source_filter(filename),
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            chunk_index = payload.get("chunk")

            if isinstance(chunk_index, int) and chunk_index >= keep_chunk_count:
                stale_ids.append(point.id)

        if next_offset is None:
            break

    if not stale_ids:
        return 0

    client.delete(
        collection_name=collection_name,
        points_selector=PointIdsList(points=stale_ids),
        wait=True,
    )

    return len(stale_ids)


def get_embedding_dimension() -> int:
    """
    Dimensi model Gemini embedding yang dipakai.
    Jangan panggil embed_query hanya untuk cek dimensi, karena itu menghabiskan quota.
    """
    return EMBEDDING_DIMENSION


def is_retryable_external_error(error_text: str) -> bool:
    error_lower = error_text.lower()
    return (
        "429" in error_text
        or "quota" in error_lower
        or "resourceexhausted" in error_lower
        or "503" in error_text
        or "unavailable" in error_lower
        or "server disconnected" in error_lower
        or "timeout" in error_lower
        or "connection" in error_lower
        or "high demand" in error_lower
    )


def is_retryable_embedding_error(error_text: str) -> bool:
    return is_retryable_external_error(error_text)


def get_collection_vector_size(collection_info):
    """
    Membaca ukuran vector dari collection Qdrant.
    """
    vectors_config = collection_info.config.params.vectors

    if hasattr(vectors_config, "size"):
        return vectors_config.size

    if isinstance(vectors_config, dict):
        first_vector = next(iter(vectors_config.values()))
        return first_vector.size

    return None


def ensure_collection_exists(client, collection_name: str):
    """
    Membuat collection jika belum ada.
    Jika collection sudah ada, cek apakah dimensi vector cocok.
    """

    dim = get_embedding_dimension()

    if not client.collection_exists(collection_name=collection_name):
        write_log(f"[QDRANT] Creating new collection: {collection_name} with dim={dim}")

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=dim,
                distance=Distance.COSINE,
            ),
        )

        return

    collection_info = client.get_collection(collection_name=collection_name)
    existing_dim = get_collection_vector_size(collection_info)

    write_log(f"[QDRANT] Collection '{collection_name}' sudah ada")
    write_log(f"[QDRANT] Existing dim: {existing_dim}, Current embedding dim: {dim}")

    if existing_dim is not None and existing_dim != dim:
        points_count = collection_info.points_count or 0

        if points_count == 0:
            write_log(
                f"[QDRANT] Empty collection has wrong dim={existing_dim}. "
                f"Recreating with dim={dim}..."
            )
            client.delete_collection(collection_name=collection_name)
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                ),
            )
            return

        raise Exception(
            f"Dimensi collection tidak cocok. "
            f"Collection '{collection_name}' memiliki dim={existing_dim}, "
            f"sedangkan model embedding sekarang menghasilkan dim={dim}. "
            f"Gunakan collection baru atau reset Qdrant."
        )


# ===============================
# Main ingestion process
# ===============================

def embed_documents_safely(
    texts,
    retry_delay_seconds=65,
    max_retries=5,
    log_callback=None,
):
    """
    Membuat embedding untuk semua chunk dalam satu proses.
    Model local tetap boleh mengatur batch internal untuk menjaga RAM.
    """

    total = len(texts)

    def log(message: str):
        if log_callback:
            log_callback(message)
            return

        write_log(message)

    if total == 0:
        return []

    embedding_start_time = time.perf_counter()
    retry_count = 0

    log(f"[EMBEDDING] Membuat embedding untuk {total} chunks")

    while True:
        try:
            vectors = embedding_model.embed_documents(
                texts,
                output_dimensionality=EMBEDDING_DIMENSION,
            )

            if vectors is None:
                raise Exception("Embedding menghasilkan None.")

            log(
                f"[EMBEDDING] Selesai membuat {len(vectors)} embeddings "
                f"dalam {format_elapsed(time.perf_counter() - embedding_start_time)}"
            )
            return vectors

        except Exception as e:
            error_text = str(e)

            if is_retryable_embedding_error(error_text):
                retry_count += 1
                if retry_count > max_retries:
                    raise Exception(
                        "Embedding masih gagal setelah "
                        f"{max_retries} kali retry. "
                        f"Detail terakhir: {error_text}"
                    ) from e

                log(f"[RETRY] Embedding gagal sementara. Tunggu {retry_delay_seconds} detik...")
                time.sleep(retry_delay_seconds)
                continue

            raise e

def main(data_folder: str = "data"):
    total_start_time = time.perf_counter()
    write_log("[1] Connecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    ensure_collection_exists(client, COLLECTION)

    write_log("[2] Scanning files...")
    files = list(iter_supported_files(data_folder))

    write_log(f"[FILES] Found {len(files)} supported files")
    write_log(f"[FILES] Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )

    new_chunks = []

    write_log("[3] Checking and processing new files...")

    for file_path in files:
        file_start_time = time.perf_counter()
        filename = file_path.name
        suffix = file_path.suffix.lower()

        if is_file_already_uploaded(client, COLLECTION, filename):
            write_log(f"[SKIP] Sudah ada di Qdrant: {filename}")
            continue

        write_log(f"[NEW] Processing: {filename}")

        try:
            text = read_file(file_path)

            if not text or not text.strip():
                write_log(f"[WARNING] File kosong atau gagal diekstrak: {filename}")
                continue

            parts = splitter.split_text(text)

            for i, part in enumerate(parts):
                new_chunks.append(
                    Document(
                        page_content=part,
                        metadata={
                            "source": filename,
                            "chunk": i,
                            "file_type": suffix.replace(".", ""),
                            "has_transcript": suffix in AUDIO_EXTENSIONS,
                        },
                    )
                )

            write_log(
                f"[OK] {filename} -> {len(parts)} chunks "
                f"dalam {format_elapsed(time.perf_counter() - file_start_time)}"
            )

        except Exception as e:
            write_log(f"[ERROR] Gagal memproses {filename}: {e}")

    if not new_chunks:
        write_log(
            "[DONE] Tidak ada file baru untuk diupload. "
            f"Total waktu: {format_elapsed(time.perf_counter() - total_start_time)}"
        )
        return

    embedding_start_time = time.perf_counter()
    write_log(f"[4] Creating embeddings for {len(new_chunks)} chunks...")

    texts = [chunk.page_content for chunk in new_chunks]
    vectors = embed_documents_safely(texts)

    if not vectors:
        raise Exception("Embedding gagal: vectors kosong atau None.")

    if len(vectors) != len(new_chunks):
        raise Exception(
            f"Jumlah vector tidak sesuai. Chunks: {len(new_chunks)}, Vectors: {len(vectors)}"
        )

    write_log(
        f"[METRIC] Embedding time: {format_elapsed(time.perf_counter() - embedding_start_time)}"
    )

    upload_start_time = time.perf_counter()
    write_log("[5] Uploading vectors to Qdrant...")

    points = [
        PointStruct(
            id=make_point_id(chunk.metadata["source"], chunk.metadata["chunk"]),
            vector=vector,
            payload={
                "text": chunk.page_content,
                **chunk.metadata,
            },
        )
        for chunk, vector in zip(new_chunks, vectors)
    ]

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True,
    )

    write_log(f"[METRIC] Qdrant upload time: {format_elapsed(time.perf_counter() - upload_start_time)}")
    write_log("[DONE] Ingestion completed successfully.")
    write_log(f"[DONE] Total new chunks uploaded: {len(new_chunks)}")
    write_log(f"[DONE] Total ingestion time: {format_elapsed(time.perf_counter() - total_start_time)}")

def make_point_id(source: str, chunk_index: int) -> str:
    """
    Membuat ID stabil untuk setiap chunk.
    Jika file yang sama di-ingest ulang, chunk dengan ID sama akan ditimpa,
    bukan membuat data kacau/duplikat.
    """
    raw_id = f"{COLLECTION}:{source}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id))

def ingest_single_file(file_path: str | Path, log_callback=None, force_reingest: bool = False):
    """
    Ingest satu file dari web upload.
    Dipanggil oleh endpoint /ingest/upload di main.py.
    """

    logs = []
    total_start_time = time.perf_counter()

    def log(message: str):
        formatted_message = format_log_message(message)
        print(formatted_message)
        logs.append(formatted_message)

        if log_callback:
            log_callback(formatted_message)

    file_path = Path(file_path)
    filename = file_path.name
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        return {
            "status": "error",
            "file": filename,
            "chunks_uploaded": 0,
            "execution_time": round(time.perf_counter() - total_start_time, 3),
            "logs": [format_log_message(f"Format file tidak didukung: {suffix}")],
        }

    log(f"[START] Ingest file: {filename}")
    log("[1] Connecting to Qdrant...")
    qdrant_connect_start_time = time.perf_counter()
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    ensure_collection_exists(client, COLLECTION)
    log(
        f"[METRIC] Qdrant connect/check collection time: "
        f"{format_elapsed(time.perf_counter() - qdrant_connect_start_time)}"
    )

    log(f"[2] Checking file: {filename}")

    already_uploaded = is_file_already_uploaded(client, COLLECTION, filename)

    if already_uploaded and not force_reingest:
        log(f"[SKIP] File sudah pernah di-ingest: {filename}")
        total_time = time.perf_counter() - total_start_time
        log(f"[DONE] Total ingestion time: {format_elapsed(total_time)}")
        return {
            "status": "skipped",
            "file": filename,
            "chunks_uploaded": 0,
            "execution_time": round(total_time, 3),
            "logs": logs
        }

    try:
        log(f"[3] Reading file: {filename}")

        read_start_time = time.perf_counter()
        text = read_file(file_path)
        log(f"[METRIC] Read/extract time: {format_elapsed(time.perf_counter() - read_start_time)}")

        if not text or not text.strip():
            log("[ERROR] File kosong atau gagal diekstrak.")
            return {
                "status": "error",
                "file": filename,
                "chunks_uploaded": 0,
                "execution_time": round(time.perf_counter() - total_start_time, 3),
                "logs": logs
            }

        log("[4] Splitting text into chunks...")

        split_start_time = time.perf_counter()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000,
            chunk_overlap=200,
        )

        parts = splitter.split_text(text)
        log(f"[METRIC] Split time: {format_elapsed(time.perf_counter() - split_start_time)}")

        chunks = [
            Document(
                page_content=part,
                metadata={
                    "source": filename,
                    "chunk": i,
                    "file_type": suffix.replace(".", ""),
                    "has_transcript": suffix in AUDIO_EXTENSIONS,
                },
            )
            for i, part in enumerate(parts)
        ]

        log(f"[OK] Total chunks: {len(chunks)}")
        log("[5] Creating embeddings...")

        embedding_start_time = time.perf_counter()
        texts = [chunk.page_content for chunk in chunks]
        vectors = embed_documents_safely(texts, log_callback=log)
        embedding_time = time.perf_counter() - embedding_start_time
        log(f"[METRIC] Embedding time: {format_elapsed(embedding_time)}")

        if not vectors:
            raise Exception("Embedding gagal: vectors kosong atau None.")

        if len(vectors) != len(chunks):
            raise Exception(
                f"Jumlah vector tidak sesuai. Chunks: {len(chunks)}, Vectors: {len(vectors)}"
            )

        if already_uploaded and force_reingest:
            log("[RE-INGEST] Data baru siap. Chunk lama dengan ID yang sama akan ditimpa.")

        log("[6] Uploading vectors to Qdrant...")

        upload_start_time = time.perf_counter()
        points = [
            PointStruct(
                id=make_point_id(chunk.metadata["source"], chunk.metadata["chunk"]),
                vector=vector,
                payload={
                    "text": chunk.page_content,
                    **chunk.metadata,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True,
        )
        upload_time = time.perf_counter() - upload_start_time
        log(f"[METRIC] Qdrant upload time: {format_elapsed(upload_time)}")

        if already_uploaded and force_reingest:
            deleted_stale_chunks = delete_stale_document_chunks(
                client,
                COLLECTION,
                filename,
                keep_chunk_count=len(chunks),
            )
            log(f"[RE-INGEST] Chunk lama yang tidak terpakai dihapus: {deleted_stale_chunks}")

        log("[DONE] Ingestion completed successfully.")
        total_time = time.perf_counter() - total_start_time
        log(f"[DONE] Total ingestion time: {format_elapsed(total_time)}")

        return {
            "status": "success",
            "file": filename,
            "file_type": suffix.replace(".", ""),
            "chunks_uploaded": len(chunks),
            "transcript_available": get_transcript_path(filename).exists(),
            "execution_time": round(total_time, 3),
            "embedding_time": round(embedding_time, 3),
            "upload_time": round(upload_time, 3),
            "logs": logs
        }

    except Exception as e:
        log(f"[ERROR] {str(e)}")

        return {
            "status": "error",
            "file": filename,
            "chunks_uploaded": 0,
            "execution_time": round(time.perf_counter() - total_start_time, 3),
            "logs": logs
        }


def get_knowledge_base_summary():
    """
    Mengambil daftar dokumen yang sudah masuk Qdrant.
    Dikelompokkan berdasarkan metadata source.
    """

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    if not client.collection_exists(collection_name=COLLECTION):
        return {
            "collection": COLLECTION,
            "total_files": 0,
            "total_chunks": 0,
            "items": []
        }

    records = {}
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}

            source = payload.get("source", "Unknown Source")
            file_type = payload.get("file_type", "-")
            has_transcript = bool(payload.get("has_transcript", False))

            if source not in records:
                records[source] = {
                    "source": source,
                    "file_type": file_type,
                    "chunks": 0,
                    "has_transcript": has_transcript,
                    "transcript_available": get_transcript_path(source).exists(),
                }

            records[source]["chunks"] += 1
            records[source]["has_transcript"] = records[source]["has_transcript"] or has_transcript
            records[source]["transcript_available"] = get_transcript_path(source).exists()

        if next_offset is None:
            break

    items = list(records.values())

    return {
        "collection": COLLECTION,
        "total_files": len(items),
        "total_chunks": sum(item["chunks"] for item in items),
        "items": items
    }


def delete_document_from_knowledge_base(filename: str, data_folder: str = "data"):
    """
    Menghapus semua chunk milik satu dokumen dari Qdrant berdasarkan metadata source.
    File lokal di folder data juga dihapus jika ada.
    """

    safe_filename = Path(filename).name
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    if not client.collection_exists(collection_name=COLLECTION):
        return {
            "status": "error",
            "message": f"Collection tidak ditemukan: {COLLECTION}",
            "file": safe_filename,
            "deleted_chunks": 0,
            "local_file_deleted": False,
        }

    deleted_chunks = count_document_chunks(client, COLLECTION, safe_filename)

    if deleted_chunks == 0:
        return {
            "status": "not_found",
            "message": f"Dokumen tidak ditemukan di knowledge base: {safe_filename}",
            "file": safe_filename,
            "deleted_chunks": 0,
            "local_file_deleted": False,
        }

    delete_document_chunks(client, COLLECTION, safe_filename)

    local_file_deleted = False
    local_file = Path(data_folder) / safe_filename

    if local_file.exists() and local_file.is_file():
        local_file.unlink()
        local_file_deleted = True

    transcript_deleted = False
    transcript_path = get_transcript_path(safe_filename, data_folder=data_folder)

    if transcript_path.exists() and transcript_path.is_file():
        transcript_path.unlink()
        transcript_deleted = True

    return {
        "status": "success",
        "message": f"Dokumen berhasil dihapus: {safe_filename}",
        "file": safe_filename,
        "deleted_chunks": deleted_chunks,
        "local_file_deleted": local_file_deleted,
        "transcript_deleted": transcript_deleted,
    }

if __name__ == "__main__":
    main()
