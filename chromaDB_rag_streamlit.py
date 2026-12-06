"""ChromaDB + OpenAI API 기반 Streamlit RAG 서비스

실행: streamlit run chromaDB_rag_streamlit.py
필수 환경변수: OPENAI_API_KEY, 선택: OPENAI_BASE_URL
"""

import os

import chromadb
import streamlit as st
import torch
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoModel, AutoTokenizer

# -----------------------------------------------------------------------------
# 0) 기본 설정
# -----------------------------------------------------------------------------
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = "./mychroma"  # 프로젝트 폴더 안의 ChromaDB 데이터 폴더
COLLECTION_NAME = "HYWU-RuleDocuments"
TOP_K = 3
DEFAULT_LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "당신은 친절하고 정확하게 답변하는 AI 어시스턴트입니다."
)

st.set_page_config(page_title="한양여자대학교 학칙 RAG", page_icon="📚", layout="wide")

# 환경변수(.env) 또는 Streamlit Cloud의 Secrets에서 API 키 읽기
#API_KEY = os.environ.get("OPENAI_API_KEY")
#BASE_URL = os.environ.get("OPENAI_BASE_URL")

try:
    API_KEY = st.secrets["OPENAI_API_KEY"]
    BASE_URL = st.secrets["OPENAI_BASE_URL"]
except Exception:
    st.error("API 키 또는 Base URL이 설정되지 않았습니다.")
    st.stop()

if not API_KEY:
    st.error("OPENAI_API_KEY가 설정되지 않았습니다. .env 또는 Streamlit Secrets를 확인하세요.")
    st.stop()

# -----------------------------------------------------------------------------
# 1) 모델 / DB / API 클라이언트 로드
#    Streamlit이 재실행되어도 매번 다시 로드하지 않도록 cache_resource 사용
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중입니다. 처음에는 시간이 걸릴 수 있습니다...")
def load_embedding_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner="ChromaDB를 불러오는 중입니다...")
def load_collection(persist_dir: str, collection_name: str):
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(name=collection_name)
    return client, collection


@st.cache_resource
def get_openai_client(api_key: str, base_url: str):
    return OpenAI(api_key=api_key, base_url=base_url)


try:
    tokenizer, embed_model = load_embedding_model(EMBED_MODEL_NAME)
    chroma_client, collection = load_collection(PERSIST_DIR, COLLECTION_NAME)
    client = get_openai_client(API_KEY, BASE_URL)
except Exception as e:
    st.error(f"RAG 구성요소를 불러오지 못했습니다: {e}")
    st.info("mychroma 폴더와 컬렉션 이름, 패키지 설치 여부를 확인하세요.")
    st.stop()

# -----------------------------------------------------------------------------
# 2) RAG 검색 함수
# -----------------------------------------------------------------------------
def embed_text(text: str) -> list[float]:
    """질문을 기존 DB 구축 때 사용한 방식과 동일하게 임베딩합니다."""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vector = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vector.tolist()


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    total_count = collection.count()
    if total_count == 0:
        return []

    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=min(k, total_count),
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    for doc_id, document, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append(
            {
                "id": doc_id,
                "content": document or "",
                "metadata": metadata or {},
                "distance": distance,
            }
        )
    return docs


# -----------------------------------------------------------------------------
# 3) RAG 답변 생성
# -----------------------------------------------------------------------------
def rag_chain(question: str, history: list[dict], multi_turn: bool, model_name: str) -> tuple[str, list[dict]]:
    docs = retrieve(question)
    if not docs:
        return "검색된 참고 문서가 없습니다. ChromaDB 데이터가 있는지 확인해 주세요.", docs

    context = "\n\n".join(
        f"[참고 문서 {i + 1}]\n{doc['content']}" for i, doc in enumerate(docs)
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Multi turn 모드에서는 이전 질문과 답변도 함께 전달합니다.
    if multi_turn:
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in history
        )

    messages.append(
        {
            "role": "user",
            "content": (
                f"질문: {question}\n\n"
                f"아래 참고 문서를 바탕으로 답변해 주세요.\n\n"
                f"참고 문서:\n{context}"
            ),
        }
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0,
    )
    answer = response.choices[0].message.content or "답변을 생성하지 못했습니다."
    return answer, docs


# -----------------------------------------------------------------------------
# 4) Streamlit 채팅 UI
# -----------------------------------------------------------------------------
st.title("📚 한양여자대학교 학칙 RAG 서비스")
st.caption("ChromaDB에서 관련 학칙 문서를 검색하고, 검색 결과를 바탕으로 AI가 답변합니다.")

with st.sidebar:
    st.header("⚙️ 설정")
    multi_turn = st.radio(
        "대화 모드",
        ["Multi turn", "Single turn"],
        index=0,
        help="Multi turn은 이전 대화 맥락을 함께 전달하고, Single turn은 현재 질문만 전달합니다.",
    ) == "Multi turn"
    model_name = st.text_input("LLM 모델명", value=DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    st.caption(f"임베딩 모델: {EMBED_MODEL_NAME}")
    st.caption(f"검색 문서 수: {collection.count()}개")
    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 이전 대화 표시
for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item["role"] == "assistant" and item.get("sources"):
            with st.expander("🔎 참고한 학칙 문서 보기"):
                for index, source in enumerate(item["sources"], start=1):
                    st.markdown(f"**참고 문서 {index}**")
                    st.write(source["content"])
                    if source["metadata"]:
                        st.caption(f"메타데이터: {source['metadata']}")

user_input = st.chat_input("학칙에 관해 궁금한 내용을 질문하세요.")
if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # API로 보낼 이전 대화는 현재 질문을 추가하기 전의 기록만 사용
    previous_history = st.session_state.chat_history[:-1]
    with st.chat_message("assistant"):
        with st.spinner("관련 학칙을 검색하고 답변을 생성하고 있습니다..."):
            try:
                answer, sources = rag_chain(
                    user_input,
                    previous_history,
                    multi_turn,
                    model_name,
                )
                st.markdown(answer)
                if sources:
                    with st.expander("🔎 참고한 학칙 문서 보기"):
                        for index, source in enumerate(sources, start=1):
                            st.markdown(f"**참고 문서 {index}**")
                            st.write(source["content"])
                            if source["metadata"]:
                                st.caption(f"메타데이터: {source['metadata']}")
            except Exception as e:
                st.error(f"답변 생성 중 오류가 발생했습니다: {e}")
                st.stop()

    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
