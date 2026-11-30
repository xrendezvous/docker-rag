import json
from datetime import datetime, timezone
import streamlit as st
from rag import CHAT_MODEL, CORPUS, INDEX, ask, ollama

st.set_page_config(page_title="Docker RAG Assistant", page_icon="📚", layout="wide")
st.title("Docker RAG Assistant")
st.caption("Технічний помічник із пошуком у документації • навчальний прототип")

with st.sidebar:
    st.subheader("Налаштування")
    mode = st.radio("Режим", ["З RAG", "Без RAG", "Порівняти обидва"])
    top_k = st.slider("Кількість знайдених фрагментів", 1, 6, 4)
    chat_model = st.text_input("Модель Ollama", value=CHAT_MODEL).strip()

    st.caption("Для початку: qwen2.5:3b. Модель має бути завантажена в Ollama.")
    if st.button("Перевірити Ollama"):
        try:
            names = [m["name"] for m in ollama("/api/tags").get("models", [])]
            st.success("Ollama доступна")
            st.write(names or "Моделей поки немає.")
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.write("Індекс:", "готовий" if INDEX.exists() else "ще не створений")
    if CORPUS.exists():
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        st.write("Документів:", len(corpus["documents"]))

    st.caption("Кожне запитання обробляється незалежно; історія не передається моделі.")
    if st.button("Очистити історію"):
        st.session_state["history"] = []
        st.rerun()

if not INDEX.exists():
    st.info("Перед роботою з RAG виконайте дві команди в терміналі:")
    st.code("python prepare.py download\npython prepare.py index", language="bash")

with st.expander("Приклади запитань"):
    st.markdown(
        "- Як побачити зупинені контейнери?\n"
        "- Як переглянути останні 50 рядків журналу контейнера?\n"
        "- Чим відрізняються docker compose stop і docker compose down?\n"
        "- На якому порту доступний DockerLab_Test і яка адреса перевірки працездатності?")


def show_result(result):
    if "error" in result:
        st.error(result["error"])
        return

    st.markdown(result["answer"])
    st.caption(f"Загальний час: {result['total_seconds']:.3f} с · "
        f"Пошук: {result['retrieval_seconds']:.3f} с · Модель: {result['model']}")

    if result.get("model_seconds") is not None:
        st.caption(f"Запит до LLM: {result['model_seconds']:.3f} с "
            "(включає можливе завантаження моделі та обробку запиту)")

    if result.get("tokens_per_second") is not None:
        st.caption(f"Швидкість генерації: {result['tokens_per_second']:.2f} токенів/с · "
            f"Згенеровано токенів: {result['output_tokens']}")

    if result.get("generation_mode"):
        st.caption("Спосіб генерації: " + result["generation_mode"])

    for warning in result["warnings"]:
        st.warning(warning)

    if result["sources"]:
        with st.expander("Фрагменти, передані моделі"):
            st.caption("Cosine similarity — оцінка схожості, а не ймовірність правильності відповіді.")

            for number, hit in enumerate(result["sources"], 1):
                st.markdown(f"**[{number}] {hit['title']}**")
                if hit["source"].startswith("https://"):
                    st.link_button("Відкрити джерело", hit["source"])
                else:
                    st.caption("Локальний документ: " + hit["source"])
                st.caption(f"Фрагмент {hit['chunk_id']} · similarity {hit['score']:.3f} · "
                    f"Завантажено: {hit['fetched_at'][:10]}")

                st.text(hit["text"])


def show_entry(entry):
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        if len(entry["results"]) == 2:
            columns = st.columns(2)
            for column, result in zip(columns, entry["results"]):
                with column:
                    st.subheader("З RAG" if result["mode"] == "rag" else "Без RAG")
                    show_result(result)
        else:
            show_result(entry["results"][0])


st.session_state.setdefault("history", [])
for entry in st.session_state["history"]:
    show_entry(entry)

if question := st.chat_input("Надай своє питання", max_chars=1800):
    results = []
    selected_modes = [True, False] if mode == "Порівняти обидва" else [mode == "З RAG"]
    for enabled in selected_modes:
        label = "Пошук і генерація відповіді…" if enabled else "Генерація без документів…"
        with st.spinner(label):
            try:
                if not chat_model:
                    raise ValueError("Укажіть модель Ollama")
                results.append(ask(question, enabled, top_k, chat_model))
            except Exception as exc:
                results.append({"mode": "rag" if enabled else "baseline", "error": str(exc)})
    st.session_state["history"].append({
        "question": question, "created_at": datetime.now(timezone.utc).isoformat(), "results": results,
    })
    st.rerun()

if st.session_state["history"]:
    st.download_button(
        "Завантажити результати (JSON)",
        data=json.dumps(st.session_state["history"], ensure_ascii=False, indent=2),
        file_name="docker_rag_session.json", mime="application/json",
    )
