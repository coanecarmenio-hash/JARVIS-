"""J.A.R.V.I.S. Core API.

Required environment variables:
  GOOGLE_API_KEY, APP_MASTER_SECRET (at least 32 characters), NETSHOP_SECRET_KEY
Optional:
  METAAPI_TOKEN, METAAPI_ACCOUNT_ID, DB_PATH, CORS_ORIGINS (comma-separated)

Payment callback signing convention: X-Netshop-Signature is the lowercase
hex HMAC-SHA256 of the exact raw HTTP request body using NETSHOP_SECRET_KEY.
Adapt this verifier to NetShop's official signature scheme before production.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from contextlib import closing
from typing import Any

import edge_tts
import yfinance as yf
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI
from metaapi_cloud_sdk import MetaApi
from pydantic import BaseModel, Field

try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:  # Compatibility with older LangChain releases.
    from langchain.agents import AgentExecutor, create_openai_tools_agent as create_tool_calling_agent


logger = logging.getLogger("jarvis")


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"A variável de ambiente obrigatória '{name}' não está configurada.")
    return value


GOOGLE_API_KEY = required_env("GOOGLE_API_KEY")
NETSHOP_SECRET_KEY = required_env("NETSHOP_SECRET_KEY").encode("utf-8")
APP_MASTER_SECRET = required_env("APP_MASTER_SECRET").encode("utf-8")
if len(APP_MASTER_SECRET) < 32:
    raise RuntimeError("APP_MASTER_SECRET deve ter pelo menos 32 caracteres.")

METAAPI_TOKEN = os.environ.get("METAAPI_TOKEN", "").strip()
METAAPI_ACCOUNT_ID = os.environ.get("METAAPI_ACCOUNT_ID", "").strip()
VALOR_ASSINATURA_MZN = 500
DIAS_VALIDADE_LICENCA = 30
DB_PATH = os.environ.get("DB_PATH", "jarvis_saas.db")
VOZ_JARVIS = "pt-PT-DuarteNeural"
TOKEN_TTL_SECONDS = 12 * 60 * 60
MAX_MESSAGE_LENGTH = 4000

app = FastAPI(title="J.A.R.V.I.S. Core API")
allowed_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Netshop-Signature"],
)


# ---------------------------------------------------------------------
# Base de dados
# ---------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    with closing(get_db()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS utilizadores (
                user_id TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                expira_em INTEGER NOT NULL DEFAULT 0,
                charge_id_pendente TEXT NOT NULL DEFAULT '',
                termos_aceites INTEGER NOT NULL DEFAULT 0,
                criado_em INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pagamentos (
                referencia TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                valor_mzn INTEGER NOT NULL,
                pago_em INTEGER NOT NULL,
                FOREIGN KEY(user_id) REFERENCES utilizadores(user_id)
            );
            """
        )
        conn.commit()


init_db()


def gerar_hash_senha(password: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt + APP_MASTER_SECRET, 310_000)
    return f"{salt.hex()}:{digest.hex()}"


def verificar_senha(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, _digest_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        return hmac.compare_digest(gerar_hash_senha(password, salt), stored_hash)
    except (ValueError, TypeError):
        return False


def criar_token(user_id: str) -> str:
    payload = {
        "sub": user_id,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
        "nonce": uuid.uuid4().hex,
    }
    encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).rstrip(b"=")
    signature = hmac.new(APP_MASTER_SECRET, encoded, hashlib.sha256).digest()
    return encoded.decode() + "." + base64.urlsafe_b64encode(signature).rstrip(b"=").decode()


def validar_token(token: str) -> str | None:
    try:
        encoded_part, signature_part = token.split(".", 1)
        encoded = encoded_part.encode("ascii")
        provided_sig = base64.urlsafe_b64decode(signature_part + "=" * (-len(signature_part) % 4))
        expected_sig = hmac.new(APP_MASTER_SECRET, encoded, hashlib.sha256).digest()
        if not hmac.compare_digest(provided_sig, expected_sig):
            return None
        payload_bytes = base64.urlsafe_b64decode(encoded_part + "=" * (-len(encoded_part) % 4))
        payload = json.loads(payload_bytes)
        if not isinstance(payload.get("sub"), str) or int(payload.get("exp", 0)) <= int(time.time()):
            return None
        return payload["sub"]
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def obter_utilizador_autenticado(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Autenticação necessária.")
    user_id = validar_token(authorization[7:].strip())
    if not user_id:
        raise HTTPException(status_code=401, detail="Token inválido ou expirado.")
    return user_id


def obter_dados_utilizador(user_id: str) -> dict[str, Any]:
    with closing(get_db()) as conn:
        row = conn.execute(
            "SELECT expira_em, charge_id_pendente, termos_aceites FROM utilizadores WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        return {"expira_em": 0, "charge_id_pendente": "", "termos_aceites": False}
    return {
        "expira_em": row["expira_em"],
        "charge_id_pendente": row["charge_id_pendente"],
        "termos_aceites": bool(row["termos_aceites"]),
    }


# ---------------------------------------------------------------------
# Voz e ferramentas do agente
# ---------------------------------------------------------------------
async def texto_para_audio_base64(texto: str) -> str:
    texto_limpo = re.sub(r"[*#_`~]", "", texto).strip()
    if not texto_limpo:
        return ""
    try:
        communicate = edge_tts.Communicate(texto_limpo, VOZ_JARVIS, rate="+5%")
        audio_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                audio_bytes.extend(chunk["data"])
        return base64.b64encode(audio_bytes).decode("ascii")
    except Exception:
        logger.exception("Falha na síntese de voz")
        return ""


search_tool = DuckDuckGoSearchRun()


@tool
def consultar_ativo_financeiro(ticker: str) -> str:
    """Consulta dados recentes de um ticker financeiro, por exemplo AAPL ou BTC-USD."""
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 24:
        return "Ticker inválido."
    try:
        hist = yf.Ticker(ticker).history(period="5d")
        closes = hist["Close"].dropna() if not hist.empty else []
        if len(closes) == 0:
            return f"Não encontrei dados para o ticker {ticker}."
        current = float(closes.iloc[-1])
        previous = float(closes.iloc[-2]) if len(closes) > 1 else current
        variation = ((current - previous) / previous * 100) if previous else 0.0
        return f"Ativo {ticker}: preço mais recente {current:.4f} | variação diária aproximada: {variation:+.2f}%."
    except Exception:
        logger.exception("Falha ao consultar ticker %s", ticker)
        return f"Não foi possível consultar o ticker {ticker} neste momento."


@tool
def pesquisar_internet(consulta: str) -> str:
    """Pesquisa informações recentes e notícias na internet."""
    try:
        return search_tool.run(consulta[:500])
    except Exception:
        logger.exception("Falha na pesquisa web")
        return "Não foi possível realizar a pesquisa neste momento."


@tool
async def consultar_conta_metaapi() -> str:
    """Consulta saldo e capital líquido da conta de trading MetaApi configurada."""
    if not METAAPI_TOKEN or not METAAPI_ACCOUNT_ID:
        return "As credenciais do MetaApi não estão configuradas no servidor."
    try:
        api = MetaApi(METAAPI_TOKEN)
        account = await api.metatrader_account_api.get_account(METAAPI_ACCOUNT_ID)
        connection = account.get_rpc_connection()
        await connection.connect()
        await connection.wait_synchronized()
        info = await connection.get_account_information()
        return (
            f"Saldo: {info.get('balance')} {info.get('currency')} | "
            f"Equity: {info.get('equity')} | Margem livre: {info.get('freeMargin')}"
        )
    except Exception:
        logger.exception("Falha ao consultar MetaApi")
        return "Não foi possível aceder à conta MetaApi neste momento."


tools = [consultar_ativo_financeiro, pesquisar_internet, consultar_conta_metaapi]
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4, google_api_key=GOOGLE_API_KEY)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "És o J.A.R.V.I.S., um assistente eficiente, educado e direto. "
            "Responde em Português de Portugal/Moçambique, tratando o utilizador por Senhor "
            "ou pelo nome se fornecido. Mantém as respostas concisas, claras e naturais para leitura em voz alta.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)


# ---------------------------------------------------------------------
# Autenticação, assinatura e pagamentos
# ---------------------------------------------------------------------
class AuthRequest(BaseModel):
    user_id: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=12, max_length=256)
    termos_aceites: bool = True


def normalizar_user_id(value: str) -> str:
    user_id = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", user_id):
        raise HTTPException(status_code=400, detail="Identificador inválido.")
    return user_id


@app.get("/")
async def servir_interface():
    try:
        with open("index.html", "r", encoding="utf-8") as file:
            return HTMLResponse(content=file.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="A interface index.html não foi encontrada.")


@app.post("/api/registar", status_code=201)
def registar_utilizador(req: AuthRequest):
    user_id = normalizar_user_id(req.user_id)
    if not req.termos_aceites:
        raise HTTPException(status_code=400, detail="É necessário aceitar os termos de utilização.")
    now = int(time.time())
    try:
        with closing(get_db()) as conn:
            conn.execute(
                "INSERT INTO utilizadores (user_id, password_hash, expira_em, termos_aceites, criado_em) "
                "VALUES (?, ?, ?, 1, ?)",
                (user_id, gerar_hash_senha(req.password), now + 86400, now),
            )
            conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Este utilizador já existe.")
    return {"mensagem": "Conta criada com sucesso (24 horas de acesso de teste incluídas).", "user_id": user_id}


@app.post("/api/login")
def login_utilizador(req: AuthRequest):
    user_id = normalizar_user_id(req.user_id)
    with closing(get_db()) as conn:
        row = conn.execute(
            "SELECT password_hash, expira_em FROM utilizadores WHERE user_id = ?", (user_id,)
        ).fetchone()
    if row is None or not verificar_senha(req.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciais inválidas.")
    return {
        "user_id": user_id,
        "assinatura_ativa": row["expira_em"] > int(time.time()),
        "expira_em": row["expira_em"],
        "access_token": criar_token(user_id),
        "token_type": "bearer",
        "expires_in": TOKEN_TTL_SECONDS,
    }


@app.post("/api/assinar/{user_id}")
def iniciar_pagamento_netshop(user_id: str, authenticated_user: str = Depends(obter_utilizador_autenticado)):
    user_id = normalizar_user_id(user_id)
    if authenticated_user != user_id:
        raise HTTPException(status_code=403, detail="Não pode iniciar pagamentos para outra conta.")
    referencia = f"JRV-{uuid.uuid4().hex[:12].upper()}"
    with closing(get_db()) as conn:
        cursor = conn.execute(
            "UPDATE utilizadores SET charge_id_pendente = ? WHERE user_id = ?",
            (referencia, user_id),
        )
        conn.commit()
    if cursor.rowcount != 1:
        raise HTTPException(status_code=404, detail="Utilizador não encontrado.")
    # Isto cria apenas uma referência; a chamada à API de pagamentos NetShop
    # depende da documentação/endpoints oficiais do fornecedor.
    return {
        "mensagem": "Referência criada; conclua o pagamento no canal NetShop configurado.",
        "referencia": referencia,
        "valor_mzn": VALOR_ASSINATURA_MZN,
    }


@app.post("/api/confirmar_pagamento/{user_id}")
async def confirmar_pagamento(user_id: str, request: Request, signature: str | None = Header(default=None, alias="X-Netshop-Signature")):
    """Webhook autenticado; nunca renova a licença apenas com um pedido público."""
    raw_body = await request.body()
    if not signature:
        raise HTTPException(status_code=401, detail="Assinatura do pagamento em falta.")
    supplied = signature.strip().removeprefix("sha256=").lower()
    expected = hmac.new(NETSHOP_SECRET_KEY, raw_body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Assinatura do pagamento inválida.")
    try:
        payload = json.loads(raw_body)
        referencia = str(payload["referencia"])
        valor = int(payload["valor_mzn"])
        payload_user = normalizar_user_id(str(payload["user_id"]))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Conteúdo do webhook inválido.")

    user_id = normalizar_user_id(user_id)
    if payload_user != user_id or valor != VALOR_ASSINATURA_MZN or not re.fullmatch(r"JRV-[A-F0-9]{12}", referencia):
        raise HTTPException(status_code=400, detail="Dados do pagamento não correspondem à assinatura esperada.")

    now = int(time.time())
    with closing(get_db()) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT user_id FROM pagamentos WHERE referencia = ?", (referencia,)).fetchone()
            if existing:
                if existing["user_id"] != user_id:
                    raise HTTPException(status_code=409, detail="Referência já utilizada.")
                conn.commit()
                return {"mensagem": "Pagamento já confirmado.", "referencia": referencia}
            row = conn.execute(
                "SELECT expira_em, charge_id_pendente FROM utilizadores WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Utilizador não encontrado.")
            if row["charge_id_pendente"] != referencia:
                raise HTTPException(status_code=409, detail="A referência não corresponde a um pagamento pendente.")
            novo_vencimento = max(int(row["expira_em"]), now) + DIAS_VALIDADE_LICENCA * 86400
            conn.execute(
                "UPDATE utilizadores SET expira_em = ?, charge_id_pendente = '' WHERE user_id = ?",
                (novo_vencimento, user_id),
            )
            conn.execute(
                "INSERT INTO pagamentos (referencia, user_id, valor_mzn, pago_em) VALUES (?, ?, ?, ?)",
                (referencia, user_id, valor, now),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return {"mensagem": f"Assinatura renovada por {DIAS_VALIDADE_LICENCA} dias.", "expira_em": novo_vencimento}


# ---------------------------------------------------------------------
# WebSocket autenticado (primeira mensagem: {"tipo":"auth","token":"..."})
# ---------------------------------------------------------------------
@app.websocket("/ws/{user_id}")
async def jarvis_websocket(websocket: WebSocket, user_id: str):
    await websocket.accept()
    try:
        user_id = normalizar_user_id(user_id)
        try:
            auth_message = await asyncio.wait_for(websocket.receive_json(), timeout=10)
        except (asyncio.TimeoutError, ValueError):
            await websocket.close(code=4401, reason="Autenticação necessária")
            return
        token_user = validar_token(str(auth_message.get("token", ""))) if isinstance(auth_message, dict) else None
        if auth_message.get("tipo") != "auth" or token_user != user_id:
            await websocket.close(code=4401, reason="Token inválido")
            return

        chat_history: list[Any] = []
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await websocket.send_json({"tipo": "erro", "texto": "Formato de mensagem inválido."})
                continue
            texto_usuario = str(data.get("texto", "")).strip()
            if not texto_usuario:
                continue
            if len(texto_usuario) > MAX_MESSAGE_LENGTH:
                await websocket.send_json({"tipo": "erro", "texto": "A mensagem excede o limite permitido."})
                continue

            dados = obter_dados_utilizador(user_id)
            if dados["expira_em"] <= int(time.time()):
                aviso = (
                    f"Senhor, a sua licença expirou. Por favor, renove a assinatura de "
                    f"{VALOR_ASSINATURA_MZN} Meticais para continuar."
                )
                await websocket.send_json(
                    {"tipo": "bloqueado", "texto": aviso, "audio": await texto_para_audio_base64(aviso)}
                )
                continue
            try:
                resultado = await agent_executor.ainvoke(
                    {"input": texto_usuario, "chat_history": chat_history[-10:]}
                )
                resposta_texto = str(resultado.get("output", "Não consegui gerar uma resposta."))
            except Exception:
                logger.exception("Falha ao executar agente")
                await websocket.send_json({"tipo": "erro", "texto": "O assistente não está disponível neste momento."})
                continue
            chat_history.extend([HumanMessage(content=texto_usuario), AIMessage(content=resposta_texto)])
            await websocket.send_json(
                {"tipo": "resposta", "texto": resposta_texto, "audio": await texto_para_audio_base64(resposta_texto)}
            )
    except WebSocketDisconnect:
        pass
    except HTTPException:
        await websocket.close(code=4401, reason="Identificador inválido")
    except Exception:
        logger.exception("Erro inesperado no WebSocket")
        try:
            await websocket.close(code=1011, reason="Erro interno")
        except RuntimeError:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
