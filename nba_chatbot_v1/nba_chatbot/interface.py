import gradio as gr
import pandas as pd
from chat import nbachatbot
import os
from logger import logging
from exception import NbaException
import sys

bot = nbachatbot()

def build_result_dataframe(result):
    """
    Convert the 'result' (from exec_code) into a DataFrame.
    """

    # Everything else: treat as plain text
    return pd.DataFrame({"result": [str(result)]})


def build_docs_dataframe(docs, top_k=3):
    """
    Take the retrieved docs and build a small DataFrame with file paths and metadata.
    Only the top_k docs are shown.
    """
    rows = []
    for doc in docs[:top_k]:
        meta = doc.metadata or {}
        file_path = meta.get("file_path", "")
        file_name = os.path.basename(file_path) if file_path else ""
        description = meta.get("contents", "")

        # You can choose which metadata fields you want; here we keep everything
        # and also add a stringified version for easier viewing.
        rows.append(
            {
                "FILE_NAME": file_name
            }
        )

    if not rows:
        return pd.DataFrame(columns=["FILE_NAME"])

    return pd.DataFrame(rows)


def gradio_pipeline(question: str):
    """
    Function wired to Gradio.
    Takes a question, runs the pipeline, and returns:
    - answer (for the middle box)
    - result_df (DataFrame of exec_code output)
    - docs_df (DataFrame with 3 file paths + metadata)
    """
    try:
        answer, result, docs = bot.answer_question(question)
    except Exception as e:
        logging.error(f"Error in pipeline: {e}")
        raise NbaException(e,sys)

    result_df = build_result_dataframe(result)
    docs_df = build_docs_dataframe(docs, top_k=3)

    return answer, result_df, docs_df


with gr.Blocks() as demo:
    gr.Markdown("## NBA Stats Chatbot")

    # Top: input question
    question_box = gr.Textbox(
        label="Ask an NBA question",
        placeholder="e.g. Which player had the highest points per game last season?",
        lines=2
    )

    # Middle: natural language answer
    answer_box = gr.Markdown(label="Answer")

    # Bottom: two boxes
    result_df_box = gr.Dataframe(
        label="Code results (as table)",
        interactive=False
    )

    docs_df_box = gr.Dataframe(
        label="Top 3 retrieved files & metadata",
        interactive=False
    )

    ask_button = gr.Button("Ask")

    ask_button.click(
        fn=gradio_pipeline,
        inputs=question_box,
        outputs=[answer_box, result_df_box, docs_df_box]
    )

    # Also allow hitting Enter in the textbox
    question_box.submit(
        fn=gradio_pipeline,
        inputs=question_box,
        outputs=[answer_box, result_df_box, docs_df_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)