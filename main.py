import os
import io
import csv
import json
import requests
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters

# =========================
# CARICA .env SICURO
# =========================

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# =========================
# VARIABILI
# =========================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")

DOCS_FOLDER = os.getenv("DOCS_FOLDER", "docs")
EMBEDDING_MODEL = "text-embedding-3-small"

INFLUXDB_URL = os.getenv("INFLUXDB_URL")
ORG = os.getenv("ORG")
BUCKET = os.getenv("BUCKET")
TOKEN = os.getenv("INFLUXDB_TOKEN")
DEVICE_ID = os.getenv("DEVICE_ID", "601497")

MEASUREMENTS = ["soilMoisture", "temperature", "illuminance"]

client = OpenAI(api_key=OPENAI_API_KEY)

# =========================
# RAG SENZA NUMPY (STABILE)
# =========================

DOCS_INDEX = []


def split_into_chunks(text: str, max_chars=1200, overlap=100):
    text = text.strip()
    if not text:
        return []
    out = []
    i = 0
    while i < len(text):
        out.append(text[i:i + max_chars])
        i += max_chars - overlap
    return out


def l2norm(vec):
    return sum(x * x for x in vec) ** 0.5


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a, b):
    denom = (l2norm(a) * l2norm(b)) or 1e-9
    return dot(a, b) / denom


def build_docs_index():
    """Indica i documenti e crea embedding in modo sicuro"""

    global DOCS_INDEX
    if DOCS_INDEX:
        print("[RAG] Già indicizzato.")
        return

    folder = Path(DOCS_FOLDER)
    if not folder.exists():
        print(f"[RAG] Nessuna cartella {DOCS_FOLDER}")
        return

    files = list(folder.rglob("*.txt")) + list(folder.rglob("*.md"))
    print(f"[RAG] Trovati {len(files)} file")

    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except:
            continue

        chunks = split_into_chunks(text)
        print(f"[RAG] {path.name}: {len(chunks)} chunk")

        for ch in chunks:
            if not ch.strip():
                continue

            emb = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=ch
            )

            vector = emb.data[0].embedding

            DOCS_INDEX.append({
                "text": ch,
                "embedding": vector,
                "source": str(path)
            })

    print(f"[RAG] Indicizzazione completata: {len(DOCS_INDEX)} embedding")


def search_relevant_chunks(query, top_k=3):
    if not DOCS_INDEX:
        return []

    emb = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    ).data[0].embedding

    scored = []
    for item in DOCS_INDEX:
        sim = cosine_similarity(emb, item["embedding"])
        scored.append((sim, item["text"]))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [t for s, t in scored[:top_k] if s > 0.20]


def build_rag_context(query):
    chunks = search_relevant_chunks(query)
    if not chunks:
        return ""
    return "\n---\n".join(chunks)


# =========================
# TOOL: SENSOR DATA
# =========================

def query_all(device_id):
    measurement_filter = " or ".join(
        [f'r._measurement == "{m}"' for m in MEASUREMENTS]
    )

    flux_query = f'''
    from(bucket: "{BUCKET}")
      |> range(start: -1d)
      |> filter(fn: (r) => {measurement_filter})
      |> filter(fn: (r) => r.deviceId == "{device_id}")
      |> last()
    '''

    response = requests.post(
        f"{INFLUXDB_URL}/api/v2/query",
        params={"org": ORG},
        headers={
            "Authorization": f"Token {TOKEN}",
            "Content-Type": "application/vnd.flux",
            "Accept": "application/csv",
        },
        data=flux_query
    )

    return response.text if response.status_code == 200 else None


def parse_response(csv_text):
    out = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        try:
            out[row["_measurement"]] = float(row["_value"])
        except:
            out[row["_measurement"]] = None
    return out


# =========================
# TELEGRAM BOT
# =========================

SYSTEM_PROMPT = (
    "Sei un Pothos parlante del progetto CNR. "
    "Parli solo in italiano, con tono gentile e breve. "
    "Usa dati dei sensori quando richiesti. "
    "Se l’utente chiede dettagli sul progetto, usa le info del RAG."
)

TOOLS = [
            {
                "type": "function",
                "function": {
                    "name": "get_sensor_data",
                    "description": "Recupera i valori e dati dei sensori della pianta",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "device_id": {
                                "type": "string",
                                "description": "ID del dispositivo (default 601497)"
                            }
                        },
                        "required": ["device_id"]
                    }
                }
            }
        ]


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text

    rag_context = build_rag_context(user_text)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if rag_context:
        messages.append({
            "role": "system",
            "content": "Informazioni dal progetto:\n" + rag_context
        })

    messages.append({"role": "user", "content": user_text})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )

    choice = response.choices[0]

    # Tool call
    if choice.finish_reason == "tool_calls":
        for tool_call in choice.message.tool_calls:
            if tool_call.function.name == "get_sensor_data":
                args = json.loads(tool_call.function.arguments)
                dev = args.get("device_id", DEVICE_ID)

                raw = query_all(dev)
                if raw:
                    parsed = parse_response(raw)
                    content = (
                        f"temperatura {parsed.get('temperature')}°C, "
                        f"umidità {parsed.get('soilMoisture')}%, "
                        f"luce {parsed.get('illuminance')} lux"
                    )
                else:
                    content = "Non riesco a leggere i sensori."

                followup = client.chat.completions.create(
                    model="gpt-4o",
                    messages=messages + [
                        choice.message,
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": content
                        }
                    ]
                )

                await update.message.reply_text(followup.choices[0].message.content)
                return

    # Risposta normale
    await update.message.reply_text(choice.message.content)


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    print("[RAG] Indicizzazione documenti...")
    build_docs_index()

    print("[BOT] Programma Avviato...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()
