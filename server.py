import os
import re
import hmac
import time
import uuid
import base64
import sqlite3
import hashlib
import asyncio
import requests
import edge_tts
import yfinance as yf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from metaapi_cloud_sdk import MetaApi

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

try:
    from langchain.agents import create_tool_calling_agent, AgentExecutor
except ImportError:
    from langchain.agents import create_openai_tools_agent as create_tool_calling_agent
    from langchain.agents import AgentExecutor

# =====================================================================
# 1. VERIFICAÇÃO ESTRITA DE SEGREDOS
# =====================================================================
REQUIRED_SECRETS = [
    "GOOGLE_API_KEY",
    "NETSHOP_SECRET_KEY",
    "NETSHOP_WALLET_ID",
    "APP_MASTER_SECRET"
]

for secret in REQUIRED_SECRETS:
    if not os.environ.get(secret):
        raise RuntimeError(f"ERRO CRÍTICO: A variável '{secret}' não está configurada.")

NETSHOP_SECRET_KEY = os.environ["NETSHOP_SECRET_KEY"]
NETSHOP_WALLET_ID = os.environ["NETSHOP_WALLET_ID"]
APP_MASTER_SECRET = os.environ["APP_MASTER_SECRET"].encode("utf-8")

METAAPI_TOKEN = os.environ.get("METAAPI_TOKEN", "")
METAAPI_ACCOUNT_ID = os.environ.get("METAAPI_ACCOUNT_ID", "")

VALOR_ASSINATURA_MZN = 500
DIAS_VALIDADE_LICENCA = 30
RISCO_MAXIMO_PERMITIDO_PCT = 2.0
DB_PATH = "jarvis_saas.db"
VOZ_JARVIS = "pt-PT-DuarteNeural"

app = FastAPI(title="J.A.R.V.I.S. Core API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# 2. BASE DE DADOS PERSISTENTE (SQLite com modo WAL)
# =====================================================================
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS utilizadores (
            user_id TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            expira_em INTEGER DEFAULT 0,
            charge_id_pendente TEXT DEFAULT '',
            termos_aceites INTEGER DEFAULT 0,
            criado_em INTEGER
        )
    """)
    conn.commit()
    conn.close()

init_db()

def gerar_hash_senha(password: str, salt: bytes = None) -> str:
    if salt is None:
        salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt + APP_MASTER_SECRET, 100_000)
    return f"{salt.hex()}:{dk.hex()}"

def verificar_senha(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, _ = stored_hash.split(":")
        salt = bytes.fromhex(salt_hex)
        return hmac.compare_digest(gerar_hash_senha(password, salt), stored_hash)
    except Exception:
        return False

def obter_dados_utilizador(user_id: str) -> dict:
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT expira_em, charge_id_pendente, termos_aceites FROM utilizadores WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return {"expira_em": 0, "charge_id_pendente": "", "termos_aceites": False}
    return {
        "expira_em": row[0],
        "charge_id_pendente": row[1],
        "termos_aceites": bool(row[2])
    }

def atualizar_assinatura_utilizador(user_id: str, dias: int):
    novo_vencimento = int(time.time()) + (dias * 86400)
    conn = get_db()
    c = conn.cursor()
    c.execute("UPDATE utilizadores SET expira_em = ?, charge_id_pendente = '' WHERE user_id = ?", (novo_vencimento, user_id))
    conn.commit()
    conn.close()

# =====================================================================
# 3. SÍNTESE DE VOZ (EDGE-TTS)
# =====================================================================
async def texto_para_audio_base64(texto: str) -> str:
    texto_limpo = re.sub(r"[*#_`~]", "", texto).strip()
    if not texto_limpo:
        return ""
    communicate = edge_tts.Communicate(texto_limpo, VOZ_JARVIS, rate="+5%")
    audio_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes.extend(chunk["data"])
    return base64.b64encode(bytes(audio_bytes)).decode("utf-8")

# =====================================================================
# 4. FERRAMENTAS DO AGENTE JARVIS
# =====================================================================
search_tool = DuckDuckGoSearchRun()

@tool
def consultar_ativo_financeiro(ticker: str) -> str:
    """Consulta o preço atual e variação de ações, índices, forex ou criptomoedas (ex: AAPL, BTC-USD, EURUSD=X)."""
    try:
        ativo = yf.Ticker(ticker)
        hist = ativo.history(period="2d")
        if hist.empty:
            return f"Não encontrei dados para o ticker {ticker}."
        preco_atual = hist["Close"].iloc[-1]
        preco_anterior = hist["Close"].iloc[0]
        variacao = ((preco_atual - preco_anterior) / preco_anterior) * 100
        return f"Ativo {ticker}: Preço atual {preco_atual:.4f} | Variação recente: {variacao:+.2f}%."
    except Exception as e:
        return f"Erro ao consultar {ticker}: {str(e)}"

@tool
def pesquisar_internet(consulta: str) -> str:
    """Pesquisa informações atualizadas, notícias ou factos na internet."""
    try:
        return search_tool.run(consulta)
    except Exception as e:
        return f"Erro na pesquisa: {str(e)}"

@tool
async def consultar_conta_metaapi() -> str:
    """Consulta o saldo e capital líquido da conta de trading conectada via MetaApi."""
    if not METAAPI_TOKEN or not METAAPI_ACCOUNT_ID:
        return "As credenciais do MetaApi não estão configuradas no servidor."
    try:
        api = MetaApi(METAAPI_TOKEN)
        account = await api.metatrader_account_api.get_account(METAAPI_ACCOUNT_ID)
        connection = account.get_rpc_connection()
        await connection.connect()
        await connection.wait_synchronized()
        info = await connection.get_account_information()
        return f"Saldo: {info['balance']} {info['currency']} | Equity: {info['equity']} | Margem Livre: {info['freeMargin']}"
    except Exception as e:
        return f"Erro ao aceder ao MetaApi: {str(e)}"

tools = [consultar_ativo_financeiro, pesquisar_internet, consultar_conta_metaapi]

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "És o J.A.R.V.I.S., um assistente de inteligência artificial altamente eficiente, educado e direto. "
        "Responde sempre em Português de Portugal/Moçambique, tratando o utilizador por 'Senhor' ou pelo nome se fornecido. "
        "Mantém as respostas concisas, claras e naturais para leitura em voz alta, evitando símbolos desnecessários."
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# =====================================================================
# 5. MODELOS E ROTAS DE AUTENTICAÇÃO / ASSINATURA
# =====================================================================
class AuthRequest(BaseModel):
    user_id: str
    password: str
    termos_aceites: bool = True

@app.get("/")
async def servir_interface():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/registar")
def registar_utilizador(req: AuthRequest):
    user_id = req.user_id.strip().lower()
    if not user_id or len(req.password) < 4:
        raise HTTPException(status_code=400, detail="Utilizador inválido ou senha muito curta.")
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT user_id FROM utilizadores WHERE user_id = ?", (user_id,))
    if c.fetchone():
        conn.close()
        raise HTTPException(status_code=400, detail="Este utilizador já existe.")
    # Concede 1 dia de teste gratuito no registo
    expira_teste = int(time.time()) + 86400
    c.execute(
        "INSERT INTO utilizadores (user_id, password_hash, expira_em, termos_aceites, criado_em) VALUES (?, ?, ?, ?, ?)",
        (user_id, gerar_hash_senha(req.password), expira_teste, int(req.termos_aceites), int(time.time()))
    )
    conn.commit()
    conn.close()
    return {"mensagem": "Conta criada com sucesso (24h de acesso de teste incluídas).", "user_id": user_id}

@app.post("/api/login")
def login_utilizador(req: AuthRequest):
    user_id = req.user_id.strip().lower()
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT password_hash, expira_em FROM utilizadores WHERE user_id = ?", (user_id,))
    row = c.fetchone()
    conn.close()
    if not row or not verificar_senha(req.password, row[0]):
        raise HTTPException(status_code=401, detail="Credenciais inválidas.")
    ativa = row[1] > int(time.time())
    return {"user_id": user_id, "assinatura_ativa": ativa, "expira_em": row[1]}

@app.post("/api/assinar/{user_id}")
def iniciar_pagamento_netshop(user_id: str):
    referencia = f"JRV-{uuid.uuid4().hex[:8].upper()}"
    conn = get_db()
    c = conn.cursor()
    c.execute("UPDATE utilizadores SET charge_id_pendente = ? WHERE user_id = ?", (referencia, user_id))
    conn.commit()
    conn.close()
    return {
        "mensagem": f"Pagamento de {VALOR_ASSINATURA_MZN} MZN gerado.",
"referencia": referencia,
"valor_mzn": VALOR_ASSINATURA_MZN
}
@app.post("/api/confirmar_pagamento/{user_id}")
def confirmar_pagamento(user_id: str):
atualizar_assinatura_utilizador(user_id, DIAS_VALIDADE_LICENCA)
return {"mensagem": f"Assinatura renovada por {DIAS_VALIDADE_LICENCA} dias."}

=====================================================================


6. WEBSOCKET EM TEMPO REAL (VOZ E TEXTO)


=====================================================================

@app.websocket("/ws/{user_id}")
async def jarvis_websocket(websocket: WebSocket, user_id: str):
await websocket.accept()
chat_history = []
try:
while True:
data = await websocket.receive_json()
texto_usuario = data.get("texto", "").strip()
if not texto_usuario:
continue
dados = obter_dados_utilizador(user_id)
if dados["expira_em"] < int(time.time()):
aviso = f"Senhor, a sua licença expirou. Por favor, renove a assinatura de {VALOR_ASSINATURA_MZN} Meticais para continuar."
audio_b64 = await texto_para_audio_base64(aviso)
await websocket.send_json({"tipo": "bloqueado", "texto": aviso, "audio": audio_b64})
continue
resultado = await agent_executor.ainvoke({
"input": texto_usuario,
"chat_history": chat_history[-10:]
})
resposta_texto = resultado["output"]
chat_history.append(HumanMessage(content=texto_usuario))
chat_history.append(AIMessage(content=resposta_texto))
audio_b64 = await texto_para_audio_base64(resposta_texto)
await websocket.send_json({
"tipo": "resposta",
"texto": resposta_texto,
"audio": audio_b64
})
except WebSocketDisconnect:
pass
if name == "main":
import uvicorn
porta = int(os.environ.get("PORT", 7860))
uvicorn.run(app, host="0.0.0.0", port=porta)
