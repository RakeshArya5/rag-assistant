"""The chat screen. Start it with: streamlit run app.py"""

import os
from pathlib import Path

import streamlit as st

# Settings
MAX_CHARACTERS = 300  # in one question
MAX_QUESTIONS = 20  # in one visit
DATA_FOLDER = Path(__file__).parent / "data"
SAMPLE_QUESTIONS = [
    "Is knee replacement covered?",
    "How do I add my parents?",
    "Hospitals in Nagpur?",
]
ERROR_MESSAGE = "Sorry, something went wrong. Please try again in a minute."


def use_cloud_key():
    """On Streamlit Cloud, copy the key from st.secrets to where OpenAI looks."""
    try:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    except (FileNotFoundError, KeyError):
        pass  # No secrets on this computer: rag.py reads the key from .env


@st.cache_resource(show_spinner=False)
def load_rag():
    """Read the files and make the embeddings. Streamlit runs this only once."""
    use_cloud_key()
    import rag  # imported here because rag.py needs the key when it loads

    # Start clean if the index was built before (for example after "Clear cache")
    if rag.qdrant.collection_exists(rag.COLLECTION):
        rag.qdrant.delete_collection(rag.COLLECTION)
    rag.build_index()
    return rag


def get_answer(question):
    """Return the answer, or a friendly message if something fails."""
    try:
        return load_rag().answer(question)
    except Exception as error:
        # Only the kind of error goes to the terminal, never the key
        print(f"Error while answering: {type(error).__name__}")
        return ERROR_MESSAGE


def show_message(role, text):
    with st.chat_message(role):
        # Two spaces before a new line make it show as a new line.
        # The \$ stops Streamlit from reading dollar signs as maths.
        st.markdown(text.replace("$", "\\$").replace("\n", "  \n"))


# ---------- The page ----------

st.set_page_config(page_title="Policy Assistant")

# Dark text on the green buttons, so it is easy to read
st.html("<style>.stButton button p { color: #13263c; }</style>")

st.title("Policy Assistant")
st.caption("Sample policy for learning. Not real insurance advice.")
st.write("Ask a question about your health policy.")

with st.sidebar:
    st.header("Policy files")
    for path in sorted(DATA_FOLDER.iterdir()):
        if path.is_file():
            st.text(path.name)

# st.session_state keeps the chat while the page is open
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.question_count = 0

limit_reached = st.session_state.question_count >= MAX_QUESTIONS

# Sample question buttons
clicked = None
for column, sample in zip(st.columns(len(SAMPLE_QUESTIONS)), SAMPLE_QUESTIONS):
    if column.button(sample, type="primary", disabled=limit_reached, width="stretch"):
        clicked = sample

# Old questions and answers
for message in st.session_state.messages:
    show_message(message["role"], message["text"])

if limit_reached:
    st.info(f"You have asked {MAX_QUESTIONS} questions, the most for one visit. Thank you!")

typed = st.chat_input(
    "Type your question", max_chars=MAX_CHARACTERS, disabled=limit_reached
)

question = clicked or typed
if question and not limit_reached:
    st.session_state.question_count += 1
    st.session_state.messages.append({"role": "user", "text": question})
    show_message("user", question)

    with st.spinner("Reading the policy files..."):
        reply = get_answer(question)

    st.session_state.messages.append({"role": "assistant", "text": reply})
    st.rerun()  # draw the page again with the new answer
