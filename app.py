import streamlit as st
import fitz
import os
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

st.set_page_config(page_title="NEET Tamil AI", page_icon="📚")
st.title("📚 NEET Tamil AI Assistant")
st.subheader("Tamil Medium Students க்கான AI உதவியாளர்")

API_KEY = "AIzaSyDaKvStGGdLIvdepE_-LgwIfxyM3efN-4w"
genai.configure(api_key=API_KEY)
os.environ["GOOGLE_API_KEY"] = API_KEY

def read_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def add_to_database(text, filename):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    docs = [Document(page_content=chunk, metadata={"source": filename}) for chunk in chunks]
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    if os.path.exists("./neet_database"):
        db = Chroma(persist_directory="./neet_database", embedding_function=embeddings)
        db.add_documents(docs)
    else:
        db = Chroma.from_documents(docs, embeddings, persist_directory="./neet_database")
    return len(chunks)

def ask_with_database(question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma(persist_directory="./neet_database", embedding_function=embeddings)
    relevant_docs = db.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    prompt = (
        "You are an expert NEET exam tutor for Tamil medium students in India.\n"
        "Always respond in Tamil language.\n"
        "Use simple Tamil that Class 11 and 12 students can understand.\n"
        "When using scientific terms write them in English inside brackets.\n"
        "Be encouraging and supportive to students.\n\n"
        "Relevant content from your knowledge base:\n"
        + context +
        "\n\nIf the answer is not in the knowledge base answer from your general NEET knowledge.\n\n"
        "Student Question: " + question
    )
    response = model.invoke(prompt)
    return response.content

def ask_gemini(user_prompt):
    model = genai.GenerativeModel("gemini-2.5-flash")
    full_prompt = (
        "You are an expert NEET exam tutor for Tamil medium students in India.\n"
        "Always respond in Tamil language.\n"
        "Use simple Tamil that Class 11 and 12 students can understand.\n"
        "When using scientific terms write them in English inside brackets.\n"
        "Be encouraging and supportive to students.\n\n"
        + user_prompt
    )
    response = model.generate_content(full_prompt)
    return response.text

def database_exists():
    return os.path.exists("./neet_database")

tab1, tab2, tab3, tab4 = st.tabs([
    "📚 பாட தரவுதளம் (Add PDFs)",
    "💬 சந்தேக நிவாரணி (Chatbot)",
    "📝 கேள்வி உருவாக்கி (Q&A)",
    "🎯 தலைப்பு பயிற்சி (Practice)"
])

with tab1:
    st.header("📚 உங்கள் பாட புத்தகங்களை சேர்க்கவும்")
    st.write("ஒரு முறை PDF சேர்த்தால் AI எப்போதும் அதிலிருந்து பதில் சொல்லும்")
    if database_exists():
        st.success("✅ தரவுதளம் உள்ளது!")
    else:
        st.warning("⚠️ இன்னும் எந்த PDF சேர்க்கப்படவில்லை")
    uploaded_files = st.file_uploader(
        "PDF பாடங்களை பதிவேற்றவும்",
        type="pdf",
        accept_multiple_files=True
    )
    if uploaded_files:
        if st.button("📥 தரவுதளத்தில் சேர்", type="primary"):
            for uploaded_file in uploaded_files:
                with st.spinner(f"{uploaded_file.name} சேர்க்கப்படுகிறது..."):
                    text = read_pdf(uploaded_file)
                    chunks = add_to_database(text, uploaded_file.name)
                    st.success(f"✅ {uploaded_file.name} — {chunks} பகுதிகள் சேர்க்கப்பட்டன!")
            st.balloons()
            st.success("🎉 அனைத்து PDFகளும் சேர்க்கப்பட்டன!")
    st.info("💡 ஒரு முறை சேர்த்தால் மீண்டும் upload செய்ய தேவையில்லை!")

with tab2:
    st.header("💬 எந்த NEET கேள்வியும் கேளுங்கள்")
    if database_exists():
        st.success("✅ AI உங்கள் பாட புத்தகங்களிலிருந்து பதில் சொல்லும்")
    else:
        st.warning("⚠️ தரவுதளம் இல்லை — பொதுவான NEET அறிவிலிருந்து பதில் சொல்லும்")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    user_question = st.chat_input("உங்கள் NEET கேள்வியை தமிழில் கேளுங்கள்...")
    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.write(user_question)
        with st.chat_message("assistant"):
            with st.spinner("யோசிக்கிறேன்..."):
                if database_exists():
                    answer = ask_with_database(user_question)
                else:
                    answer = ask_gemini("Student Question: " + user_question)
                st.write(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

with tab3:
    st.header("📝 PDF பாடத்திலிருந்து கேள்விகள் உருவாக்கு")
    uploaded_file = st.file_uploader("PDF பதிவேற்றவும்", type="pdf", key="qa_pdf")
    if uploaded_file:
        lesson_text = read_pdf(uploaded_file)
        st.success("✅ PDF பதிவேற்றப்பட்டது!")
        col1, col2 = st.columns(2)
        with col1:
            num_questions = st.slider("கேள்விகள் எண்ணிக்கை", 5, 30, 10)
        with col2:
            difficulty = st.selectbox("கஷ்ட நிலை",
                                     ["எளிது (Easy)", "நடுத்தரம் (Medium)",
                                      "கஷ்டம் (Hard)", "கலவை (Mixed)"])
        if st.button("🚀 கேள்விகள் உருவாக்கு", type="primary"):
            with st.spinner("கேள்விகள் உருவாக்கப்படுகின்றன..."):
                q_prompt = (
                    "இந்த பாட உள்ளடக்கத்திலிருந்து " + str(num_questions) + " NEET கேள்விகளை தமிழில் உருவாக்கவும்.\n"
                    "கஷ்ட நிலை: " + difficulty + "\n\n"
                    "கேள்வி [number]: [Question in Tamil]\n"
                    "அ) [Option 1]\n"
                    "ஆ) [Option 2]\n"
                    "இ) [Option 3]\n"
                    "ஈ) [Option 4]\n"
                    "சரியான விடை: [Correct option]\n"
                    "விளக்கம்: [Explanation in Tamil]\n"
                    "---\n"
                    "Lesson: " + lesson_text[:6000]
                )
                questions = ask_gemini(q_prompt)
                st.markdown(questions)
                st.download_button(
                    label="📥 Download செய்யுங்கள்",
                    data=questions,
                    file_name="neet_questions.txt",
                    mime="text/plain"
                )
    else:
        st.info("👆 PDF பதிவேற்றவும்")

with tab4:
    st.header("🎯 தலைப்பு வாரியாக பயிற்சி")
    col1, col2 = st.columns(2)
    with col1:
        subject = st.selectbox("பாடம்",
                               ["Physics - இயற்பியல்",
                                "Chemistry - வேதியியல்",
                                "Botany - தாவரவியல்",
                                "Zoology - விலங்கியல்"])
    with col2:
        topic = st.text_input("தலைப்பு", placeholder="Example: Photosynthesis")
    col3, col4 = st.columns(2)
    with col3:
        num_q = st.slider("கேள்விகள்", 5, 20, 10)
    with col4:
        diff = st.selectbox("கஷ்டம்",
                            ["எளிது", "நடுத்தரம்", "கஷ்டம்", "கலவை"],
                            key="diff3")
    if st.button("🎯 கேள்விகள் தரவும்", type="primary"):
        if topic:
            with st.spinner("தயாராகின்றன..."):
                t_prompt = (
                    "Generate " + str(num_q) + " NEET MCQ questions in Tamil.\n"
                    "Subject: " + subject + "\n"
                    "Topic: " + topic + "\n"
                    "Difficulty: " + diff + "\n\n"
                    "கேள்வி [number]: [Tamil Question]\n"
                    "அ) [Option 1]\n"
                    "ஆ) [Option 2]\n"
                    "இ) [Option 3]\n"
                    "ஈ) [Option 4]\n"
                    "சரியான விடை: [Answer]\n"
                    "விளக்கம்: [Tamil Explanation]\n"
                    "---"
                )
                questions = ask_gemini(t_prompt)
                st.markdown(questions)
                st.download_button(
                    label="📥 Download",
                    data=questions,
                    file_name="neet_topic.txt",
                    mime="text/plain",
                    key="dl3"
                )
        else:
            st.warning("தலைப்பை உள்ளிடவும்!")
