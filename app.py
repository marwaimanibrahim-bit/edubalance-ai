import streamlit as st
import plotly.express as px
import pandas as pd
from datetime import date
from groq import Groq
import re
import time

try:
    import pypdf  # type: ignore
except ImportError:
    pypdf = None

# 1. Page Configuration
st.set_page_config(
    page_title="EduBalance AI",
    page_icon="🎓",
    layout="wide"
)

# 2. Initialize Groq Client
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing in Streamlit Secrets!")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)
MODEL_NAME = "openai/gpt-oss-120b"

# 3. Session State Initializations (Agentic Memory)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to **EduBalance AI**.\n\n"
                "I'm your advanced AI academic and wellness companion, designed to help you balance "
                "high academic performance with healthy mental well-being.\n\n"
                "How can I support your studies and stress balance today?"
            )
        }
    ]

if "mood_logs" not in st.session_state:
    st.session_state.mood_logs = []

if "latest_stress" not in st.session_state:
    st.session_state.latest_stress = None

if "latest_energy" not in st.session_state:
    st.session_state.latest_energy = None

if "study_plan_text" not in st.session_state:
    st.session_state.study_plan_text = ""

if "pomodoro_running" not in st.session_state:
    st.session_state.pomodoro_running = False

if "pomodoro_remaining" not in st.session_state:
    st.session_state.pomodoro_remaining = 25 * 60

if "pomodoro_mode" not in st.session_state:
    st.session_state.pomodoro_mode = "Focus"

if "pomodoro_sessions_done" not in st.session_state:
    st.session_state.pomodoro_sessions_done = 0


# 4. Helper Functions: Safety Escalation & Smart Document Retrieval
CRISIS_KEYWORDS = [
    "hopeless", "worthless", "give up", "can't go on", "cant go on",
    "burnout", "panic", "self harm", "hurt myself", "end it",
    "ناامید", "خسته شدم", "طاقت ندارم", "فشار روانی شدید", "بحران"
]


def detect_crisis_or_high_stress(text: str, stress_level: int | None) -> bool:
    lowered = text.lower() if text else ""
    keyword_hit = any(kw in lowered for kw in CRISIS_KEYWORDS)
    high_stress_hit = stress_level is not None and stress_level >= 8
    return keyword_hit or high_stress_hit


def render_escalation_banner():
    st.warning(
        "**🛡️ Safety & Human Escalation Notice:**\n\n"
        "High stress or distress signals were detected. While **EduBalance AI** is a helpful study and "
        "wellness companion, it is **not a licensed therapist or medical emergency service**.\n\n"
        "- **Immediate Grounding:** Try the **4-7-8 Breathing Exercise** in the sidebar.\n"
        "- **Human Support:** Please reach out to your university counseling center, a trusted mentor, "
        "or local mental health / emergency helpline if you feel overwhelmed."
    )


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start <len(cleaned):
        chunks.append(cleaned[start:start + chunk_size])
        start += step
    return chunks


def retrieve_relevant_chunks(text: str, query: str, top_k: int = 4) -> str:
    chunks = chunk_text(text)
    if not chunks:
        return ""
    query_terms = [w.lower() for w in re.findall(r"\w{3,}", query)]
    if not query_terms:
        return "\n\n---\n\n".join(chunks[:top_k])

    scored = []
    for idx, ch in enumerate(chunks):
        ch_lower = ch.lower()
        score = sum(ch_lower.count(term) for term in query_terms)
        scored.append((score, idx, ch))

    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    selected = [item[2] for item in scored[:top_k]]
    return "\n\n---\n\n".join(selected)


def get_agent_context_summary() -> str:
    parts = []
    if st.session_state.latest_energy is not None and st.session_state.latest_stress is not None:
        parts.append(
            f"Latest recorded student check-in: Energy={st.session_state.latest_energy}/10, "
            f"Stress={st.session_state.latest_stress}/10."
        )
        if st.session_state.latest_stress >= 7 or st.session_state.latest_energy <= 3:
            parts.append(
                "Agentic adaptation rule: Student currently shows elevated stress or low energy. "
                "Keep workload recommendations realistic, break tasks into smaller steps, and encourage recovery breaks."
            )
    return " ".join(parts)


# 5. Sidebar Controls & Navigation
with st.sidebar:
    st.title("🎓 EduBalance AI")
    st.markdown("✨ *Created by **Marwa Eman Ibrahim***")
    st.caption("Championship Edition - Autonomous Academic & Wellness Agent")

    st.markdown("---")
    st.subheader("👤 Student Profile")
    student_name = st.text_input("Student Name", "Marwa Eman Ibrahim")

    if st.session_state.latest_stress is not None and st.session_state.latest_energy is not None:
        st.caption(
            f"📌 Active State: Stress **{st.session_state.latest_stress}/10** | "
            f"Energy **{st.session_state.latest_energy}/10**"
        )

    st.markdown("---")
    st.header("📌 Navigation Menu")
    app_mode = st.radio(
        "Choose a feature:",
        [
            "💬 AI Companion Chat",
            "📊 Mood Analytics",
            "📅 Exam Planner & Export",
            "📄 Document Analyzer (RAG)",
            "📝 Smart Quiz Generator",
            "⏱️ Pomodoro Focus Timer"
        ]
    )

    st.markdown("---")
    st.subheader("⚙️ Chat Management")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! 👋 Welcome back to **EduBalance AI**.\n\n"
                    "Chat history has been cleared. How can I help you today?"
                )
            }
        ]
        st.rerun()

    st.markdown("---")
    st.header("🧰 Quick Calm Toolkit")
    if st.button("🫁 4-7-8 Breathing Exercise"):
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "**🫁 4-7-8 Breathing Exercise:**\n"
                "1. **Inhale** quietly through your nose for **4 seconds**.\n"
                "2. **Hold** your breath for **7 seconds**.\n"
                "3. **Exhale** completely through your mouth for **8 seconds**.\n"
                "Repeat 3–4 rounds to calm your nervous system."
            )
        })
        st.rerun()

    if st.button("💡 Quick Motivation"):
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "✨ *\"Success is the sum of small efforts, repeated day in and day out.\"* "
                "Steady progress beats last-minute panic every time!"
            )
        })
        st.rerun()


# ==========================================
# PAGE 1: AI Chat Companion
# ==========================================
if app_mode == "💬 AI Companion Chat":
    st.title("💬 AI Companion Chat")
    st.caption("Ask questions about your studies, stress relief, or time management.")

    if detect_crisis_or_high_stress("", st.session_state.latest_stress):
        render_escalation_banner()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask your assistant..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            if detect_crisis_or_high_stress(user_input, st.session_state.latest_stress):
                render_escalation_banner()

            try:
                context_note = get_agent_context_summary()
                system_instruction = (
                    f"You are EduBalance AI, an advanced academic and mental health support agent for students. "
                    f"The user's name is {student_name}. Keep responses empathetic, structured, actionable, and clear. "
                    f"Support multilingual queries (English, Pashto, Dari, Arabic). "
                    f"Never claim to replace professional therapy or emergency medical care. "
                    f"{context_note}"
                )

                api_messages = [{"role": "system", "content": system_instruction}] + [
                    {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
                ]

                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=api_messages,
                    temperature=0.7,
                )

                reply = response.choices[0].message.content
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})

            except Exception as e:
                st.error(f"Error connecting to AI: {e}")


# ==========================================
# PAGE 2: Mood & Stress Analytics
# ==========================================
elif app_mode == "📊 Mood Analytics":
    st.title("📊 Daily Mood & Stress Tracker")
    st.write("Track your energy and stress levels to visualize your well-being and adapt your study plan.")

    with st.form("mood_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            log_date = st.date_input("Date", date.today())
        with col2:
            energy_lvl = st.slider("Energy Level (1-10)", 1, 10, 7)
        with col3:
            stress_lvl = st.slider("Stress Level (1-10)", 1, 10, 4)

        submit_mood = st.form_submit_button("Log Today's Mood")

        if submit_mood:
            st.session_state.latest_energy = energy_lvl
            st.session_state.latest_stress = stress_lvl
            st.session_state.mood_logs.append({
                "Date": log_date.strftime("%Y-%m-%d"),
                "Energy": energy_lvl,
                "Stress": stress_lvl
            })
            st.success("Mood logged and synced with EduBalance AI!")

    if detect_crisis_or_high_stress("", st.session_state.latest_stress):
        render_escalation_banner()

    if st.session_state.mood_logs:
        df = pd.DataFrame(st.session_state.mood_logs)
        fig = px.line(
            df,
            x="Date",
            y=["Energy", "Stress"],
            markers=True,
            title="Energy vs Stress Levels Over Time",
            color_discrete_map={"Energy": "#2ECC71", "Stress": "#E74C3C"}
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No mood records yet. Log your first check-in above!")


# ==========================================
# PAGE 3: Exam Planner & Export
# ==========================================
elif app_mode == "📅 Exam Planner & Export":
    st.title("📅 Smart Exam Countdown & Study Planner")
    st.write("Plan your exams with stress-aware schedules and exportable study plans.")

    col_a, col_b = st.columns(2)
    with col_a:
        exam_name = st.text_input("Exam / Subject Name", "Computer Science")
    with col_b:
        exam_date = st.date_input("Exam Date", date.today())

    if st.button("Generate Study Schedule"):
        days_left = (exam_date - date.today()).days

        if days_left < 0:
            st.warning("Please select a future date!")
        else:
            st.metric(label="Days Remaining until Exam", value=f"{days_left} Days")

            with st.spinner("AI is generating a personalized, stress-aware study schedule..."):
                context_note = get_agent_context_summary()
                prompt = (
                    f"Create a structured day-by-day study and recovery schedule for '{exam_name}'. "
                    f"There are {days_left} days left until the exam. "
                    f"Include Pomodoro blocks, active recall/revision, and burnout-prevention breaks. "
                    f"{context_note}"
                )
                try:
                    plan_resp = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.7,
                    )
                    st.session_state.study_plan_text = plan_resp.choices[0].message.content
                except Exception as e:
                    st.error(f"Could not generate schedule: {e}")

    if st.session_state.study_plan_text:
        st.markdown("### 📋 Your AI Study Plan:")
        st.markdown(st.session_state.study_plan_text)

        st.download_button(
            label="📥 Download Study Plan as Text File",
            data=st.session_state.study_plan_text,
            file_name=f"{exam_name.replace(' ', '_')}_Study_Plan.txt",
            mime="text/plain"
        )


# ==========================================
# PAGE 4: Document Analyzer (RAG Feature)
# ==========================================
elif app_mode == "📄 Document Analyzer (RAG)":
    st.title("📄 Document & Study Material Analyzer")
    st.write("Upload your lecture notes (PDF or TXT) and ask targeted questions across your document.")

    uploaded_file = st.file_uploader("Upload a study document", type=["pdf", "txt"])

    extracted_text = ""
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            if pypdf is not None:
                reader = pypdf.PdfReader(uploaded_file)
                for page in reader.pages:
                    extracted_text += (page.extract_text() or "") + "\n"
            else:
                st.error("pypdf is not installed. Please install pypdf to analyze PDF files.")
        elif uploaded_file.type == "text/plain":
            extracted_text = str(uploaded_file.read(), "utf-8", errors="ignore")

        st.success(f"File uploaded successfully! ({len(extracted_text)} characters extracted)")

        doc_query = st.text_input("Ask a question about this document:")
        if st.button("Analyze Document"):
            if not doc_query.strip():
                st.warning("Please enter a question.")
            elif not extracted_text.strip():
                st.warning("No readable text found in the uploaded file.")
            else:
                with st.spinner("Retrieving relevant sections and analyzing document..."):
                    relevant_context = retrieve_relevant_chunks(extracted_text, doc_query, top_k=4)
                    prompt = (
                        f"Answer the student's question accurately using ONLY the provided study excerpts. "
                        f"If the answer is not in the excerpts, state clearly what is missing.\n\n"
                        f"Relevant Excerpts:\n{relevant_context}\n\n"
                        f"Question: {doc_query}"
                    )
                    try:
                        doc_resp = client.chat.completions.create(
                            model=MODEL_NAME,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.4,
                        )
                        st.markdown("### 🤖 Analysis Result:")
                        st.markdown(doc_resp.choices[0].message.content)
                    except Exception as e:
                        st.error(f"Error analyzing document: {e}")


# ==========================================
# PAGE 5: Smart Quiz Generator
# ==========================================
elif app_mode == "📝 Smart Quiz Generator":
    st.title("📝 Smart Quiz & Flashcard Generator")
    st.write("Generate custom practice quizzes instantly to test your knowledge.")

    quiz_topic = st.text_input("Enter subject or topic for the quiz", "Health Science & Nutrition")
    num_questions = st.slider("Number of Questions", 3, 10, 5)

    if st.button("Generate Quiz"):
        with st.spinner("Generating quiz questions..."):
            quiz_prompt = (
                f"Create {num_questions} multiple-choice quiz questions with answers and brief explanations "
                f"for the topic: '{quiz_topic}'. Format them clearly."
            )
            try:
                quiz_resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": quiz_prompt}],
                    temperature=0.7,
                )
                st.markdown("### 🧠 Your Custom Practice Quiz:")
                st.markdown(quiz_resp.choices[0].message.content)
            except Exception as e:
                st.error(f"Could not generate quiz: {e}")


# ==========================================
# PAGE 6: Pomodoro Focus Timer
# ==========================================
elif app_mode == "⏱️ Pomodoro Focus Timer":
    st.title("⏱️ Pomodoro Focus & Productivity Timer")
    st.write("Structure focused study sprints and recovery breaks to prevent mental fatigue.")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        focus_mins = st.number_input("Focus Duration (min)", min_value=5, max_value=90, value=25, step=5)
    with col_m2:
        break_mins = st.number_input("Break Duration (min)", min_value=1, max_value=30, value=5, step=1)
    with col_m3:
        st.metric("Completed Focus Sessions", st.session_state.pomodoro_sessions_done)

    mode_choice = st.radio("Session Mode", ["Focus", "Short Break"], horizontal=True)
    if mode_choice != st.session_state.pomodoro_mode and not st.session_state.pomodoro_running:
        st.session_state.pomodoro_mode = mode_choice
        st.session_state.pomodoro_remaining = (focus_mins if mode_choice == "Focus" else break_mins) * 60

    mins, secs = divmod(max(0, st.session_state.pomodoro_remaining), 60)
    st.markdown(f"## ⏳ {mins:02d}:{secs:02d} — *{st.session_state.pomodoro_mode}*")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("▶️ Start"):
            st.session_state.pomodoro_running = True
            st.rerun()
    with b2:
        if st.button("⏸️ Pause"):
            st.session_state.pomodoro_running = False
            st.rerun()
    with b3:
        if st.button("🔄 Reset"):
            st.session_state.pomodoro_running = False
            st.session_state.pomodoro_remaining = (
                focus_mins if st.session_state.pomodoro_mode == "Focus" else break_mins
            ) * 60
            st.rerun()

    if st.session_state.pomodoro_running:
        if st.session_state.pomodoro_remaining > 0:
            time.sleep(1)
            st.session_state.pomodoro_remaining -= 1
            st.rerun()
        else:
            st.session_state.pomodoro_running = False
            if st.session_state.pomodoro_mode == "Focus":
                st.session_state.pomodoro_sessions_done += 1
                st.session_state.pomodoro_mode = "Short Break"
                st.session_state.pomodoro_remaining = break_mins * 60
                st.success("Focus session completed! Time for a well-earned break.")
            else:
                st.session_state.pomodoro_mode = "Focus"
                st.session_state.pomodoro_remaining = focus_mins * 60
                st.info("Break finished! Ready for another focus block.")
            st.rerun()

    st.markdown("---")
    st.subheader("💡 Focus & Time Management Tips")
    st.markdown(
        "- **Set Clear Goals:** Define one concrete outcome before starting each focus block.\n"
        "- **Avoid Multitasking:** Single-tasking improves retention and lowers cognitive load.\n"
        "- **Protect Recovery:** Step away from screens during breaks to sustain energy."
    )