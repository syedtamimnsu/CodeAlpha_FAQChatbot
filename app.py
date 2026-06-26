"""
app.py
------
Gradio chat UI for the AI/ML FAQ Chatbot.

Run with:
    python app.py

The browser opens automatically at http://localhost:7860
"""

import gradio as gr
from matcher import FAQMatcher


# ------------------------------------------------------------------
# Initialise the matcher once at startup (loads FAQ + fits TF-IDF)
# ------------------------------------------------------------------

print("[App] Initialising FAQ matcher ...")
matcher = FAQMatcher(faq_path="faq_data.json")
print("[App] Ready.\n")


# ------------------------------------------------------------------
# Chat response function
# ------------------------------------------------------------------

def respond(message: str, history: list) -> tuple:
    answer, confidence = matcher.get_answer(message)

    if confidence > 0:
        confidence_pct = int(confidence * 100)
        if confidence_pct >= 70:
            badge_colour = "🟢"
        elif confidence_pct >= 40:
            badge_colour = "🟡"
        else:
            badge_colour = "🟠"
        bot_reply = f"{answer}\n\n{badge_colour} *Confidence: {confidence_pct}%*"
    else:
        bot_reply = f"{answer}\n\n⚪ *No confident match found*"

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": bot_reply})
    return "", history


# ------------------------------------------------------------------
# Suggested starter questions (shown as example buttons)
# ------------------------------------------------------------------

EXAMPLE_QUESTIONS = [
    "What is machine learning?",
    "How is deep learning different from ML?",
    "What is a transformer model?",
    "What Python libraries should I learn for AI?",
    "How do I start a career in AI?",
    "What is overfitting and how do you prevent it?",
    "What is TF-IDF?",
    "What is the difference between TensorFlow and PyTorch?",
]


# ------------------------------------------------------------------
# Build the Gradio interface
# ------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks UI."""

    with gr.Blocks(title="AI/ML FAQ Chatbot") as demo:

        # -------- Header --------
        gr.Markdown(
            "# 🤖 AI/ML FAQ Chatbot",
            elem_classes=["header-text"],
        )
        gr.Markdown(
            "Ask me anything about **Artificial Intelligence** and **Machine Learning** — "
            "topics include ML basics, deep learning, NLP, computer vision, "
            "Python libraries, and AI careers.",
            elem_classes=["sub-text"],
        )

        # -------- Chat area --------
        chatbot = gr.Chatbot(
            label="Conversation",
            elem_id="chatbox",
            show_label=False,
        )

        # -------- Input row --------
        with gr.Row():
            msg_box = gr.Textbox(
                placeholder="Type your AI/ML question here and press Enter…",
                show_label=False,
                scale=9,
                container=False,
                autofocus=True,
            )
            send_btn = gr.Button("Send ➤", scale=1, variant="primary")

        # -------- Example questions --------
        gr.Markdown("**💡 Try asking:**")
        with gr.Row(equal_height=True):
            for q in EXAMPLE_QUESTIONS[:4]:
                gr.Button(q, size="sm", elem_classes=["example-btn"]).click(
                    fn=lambda question=q: question,
                    outputs=msg_box,
                )
        with gr.Row(equal_height=True):
            for q in EXAMPLE_QUESTIONS[4:]:
                gr.Button(q, size="sm", elem_classes=["example-btn"]).click(
                    fn=lambda question=q: question,
                    outputs=msg_box,
                )

        # -------- Clear button --------
        clear_btn = gr.Button("🗑 Clear conversation", variant="secondary", size="sm")

        # -------- Footer --------
        gr.Markdown(
            "---\n"
            "🔵 ≥70% confidence &nbsp;|&nbsp; 🟡 40–70% &nbsp;|&nbsp; 🟠 <40% &nbsp;|&nbsp; ⚪ No match  \n"
            "*Powered by TF-IDF + Cosine Similarity · NLTK · scikit-learn · Gradio*",
            elem_classes=["sub-text"],
        )

        # -------- Event wiring --------
        # Submit on Enter in textbox
        msg_box.submit(
            fn=respond,
            inputs=[msg_box, chatbot],
            outputs=[msg_box, chatbot],
        )

        # Submit on Send button click
        send_btn.click(
            fn=respond,
            inputs=[msg_box, chatbot],
            outputs=[msg_box, chatbot],
        )

        # Clear chat
        clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, msg_box])

    return demo


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,    # auto-open browser tab
    )
