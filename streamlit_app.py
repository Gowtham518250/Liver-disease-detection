import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import streamlit as st

from schema import FEATURE_COLUMNS, GENDER_COLUMN


PROJECT_DIR = Path(__file__).parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "ilpd_classifier.joblib"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
URGENT_WARNING_SIGNS = [
    "Yellow skin or eyes",
    "New confusion",
    "Severe abdominal pain",
    "Vomiting blood or black stools",
    "Fainting",
]
LOCAL_GUIDANCE = {
    1: (
        'The model assigned these lab values to the source dataset\'s '
        '"liver patient" class. This is not a diagnosis. Ask a licensed '
        "healthcare professional to review your original lab report and symptoms."
    ),
    2: (
        'The model assigned these lab values to the source dataset\'s '
        '"not liver patient" class. This does not rule out liver disease or '
        "other health concerns. Follow up with a healthcare professional if "
        "you have symptoms or remain concerned."
    ),
}
GENERIC_GROQ_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You provide concise, general health education, not personal medical "
            "advice. You have no access to any person's symptoms, lab values, or "
            "screening result. Do not infer a diagnosis or recommend treatment. "
            "Encourage discussing actual test results with a licensed clinician. "
            "For emergency symptoms, advise contacting local emergency services."
        ),
    },
    {
        "role": "user",
        "content": (
            "Give general educational guidance about how people can discuss liver "
            "blood-test results with a clinician, what information to bring, and "
            "why an experimental machine-learning screening result is not a "
            "diagnosis. Do not refer to an individual or invent a result."
        ),
    },
]


class GuidanceError(RuntimeError):
    pass


@st.cache_resource(show_spinner="Loading the screening model…")
def load_model_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train the model first with "
            "train_model.py."
        )
    return joblib.load(MODEL_PATH)


def build_feature_row(values):
    if not isinstance(values, dict) or set(values) != set(FEATURE_COLUMNS):
        raise ValueError("Enter all required lab fields.")
    if values[GENDER_COLUMN] not in ("Female", "Male"):
        raise ValueError("Choose Female or Male for the dataset's gender field.")

    row = []
    for field in FEATURE_COLUMNS:
        value = values[field]
        if field == GENDER_COLUMN:
            row.append(value)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Enter a number for every lab field.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value < 0:
            raise ValueError("Lab values must be finite, non-negative numbers.")
        if field == "age" and not 1 <= numeric_value <= 120:
            raise ValueError("Age must be between 1 and 120.")
        row.append(numeric_value)

    return row


def predict_with_guidance(model, values):
    row = build_feature_row(values)
    predicted_class = int(model.predict([row])[0])
    if predicted_class not in LOCAL_GUIDANCE:
        raise ValueError(f"Unexpected model class: {predicted_class}")
    return predicted_class, LOCAL_GUIDANCE[predicted_class]


def get_generic_groq_guidance(api_key=None, model_name=None):
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise GuidanceError(
            "Groq is not configured. Set GROQ_API_KEY in the terminal and restart Streamlit."
        )

    model_name = model_name or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    body = json.dumps(
        {
            "model": model_name,
            "messages": GENERIC_GROQ_MESSAGES,
            "temperature": 0.2,
            "max_tokens": 400,
        }
    ).encode("utf-8")
    groq_request = Request(
        GROQ_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(groq_request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise GuidanceError(
            f"Groq returned HTTP {error.code}. Check the server key and model."
        ) from error
    except (URLError, TimeoutError) as error:
        raise GuidanceError("Could not reach Groq. Check the server connection.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GuidanceError("Groq returned an unreadable response.") from error

    try:
        text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise GuidanceError("Groq's response did not contain guidance text.") from error
    if not isinstance(text, str) or not text.strip():
        raise GuidanceError("Groq returned empty guidance.")

    return text.strip()


def render_styles():
    st.markdown(
        """
        <style>
          .block-container { max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }
          h1, h2, h3 { letter-spacing: -0.035em; }
          div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #e2eae5; border-radius: 16px;
            box-shadow: 0 10px 28px rgba(32, 63, 48, 0.04);
          }
          div[data-testid="stForm"] {
            border-color: #e2eae5; border-radius: 14px;
          }
          .eyebrow {
            color: #176b53; font-size: 0.72rem; font-weight: 700;
            letter-spacing: 0.14em; margin-bottom: 0.35rem;
          }
          .hero-copy { color: #64736d; font-size: 1.05rem; line-height: 1.65; }
          .privacy-pill {
            display: inline-block; padding: 0.35rem 0.7rem;
            border: 1px solid #dcebe1; border-radius: 999px;
            background: #f7fbf8; color: #176b53; font-size: 0.78rem;
          }
          .small-note { color: #64736d; font-size: 0.82rem; line-height: 1.55; }
          [data-testid="stAlert"] { border-radius: 10px; }
          footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    st.markdown(
        '<p class="eyebrow">INDIAN LIVER PATIENT DATASET · EDUCATIONAL TOOL</p>',
        unsafe_allow_html=True,
    )
    st.title("A clearer starting point for a conversation with your clinician.")
    st.markdown(
        '<p class="hero-copy">Enter lab results to see how this experimental model '
        "classifies them. It is not a diagnostic tool and cannot replace medical care.</p>",
        unsafe_allow_html=True,
    )
    st.warning(
        "**Know what this model can do.** It uses age, dataset gender and eight "
        "lab measurements—not symptoms. Its test-set accuracy was about 65%, so "
        "results can be wrong."
    )


def render_screening_form():
    with st.form("screening_form"):
        st.markdown("#### 01 / Your lab report")
        st.caption(
            "Use the dataset units: bilirubin mg/dL, enzymes U/L, proteins and "
            "albumin g/dL, ratio unitless. If your report uses different units, "
            "do not convert values for this demo."
        )

        left, right = st.columns(2)
        with left:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=None, step=1
            )
            total_bilirubin = st.number_input(
                "Total bilirubin (mg/dL)", min_value=0.0, value=None, step=0.1
            )
            alkaline_phosphotase = st.number_input(
                "Alkaline phosphatase (U/L)", min_value=0.0, value=None, step=1.0
            )
            aspartate_aminotransferase = st.number_input(
                "AST / aspartate aminotransferase (U/L)",
                min_value=0.0,
                value=None,
                step=1.0,
            )
            albumin_globulin_ratio = st.number_input(
                "Albumin / globulin ratio (unitless)",
                min_value=0.0,
                value=None,
                step=0.1,
            )
        with right:
            gender = st.selectbox(
                "Gender (as recorded in dataset)",
                ["Female", "Male"],
                index=None,
                placeholder="Select gender",
            )
            direct_bilirubin = st.number_input(
                "Direct bilirubin (mg/dL)", min_value=0.0, value=None, step=0.1
            )
            alamine_aminotransferase = st.number_input(
                "ALT / alanine aminotransferase (U/L)",
                min_value=0.0,
                value=None,
                step=1.0,
            )
            total_proteins = st.number_input(
                "Total proteins (g/dL)", min_value=0.0, value=None, step=0.1
            )
            albumin = st.number_input(
                "Albumin (g/dL)", min_value=0.0, value=None, step=0.1
            )

        st.text_area(
            "Optional symptom notes",
            placeholder="Notes for your clinician. Not used by the model or sent to Groq.",
            max_chars=1000,
        )
        st.caption(
            "Notes stay in this local Streamlit session only. They are not used "
            "by the model or sent to Groq."
        )
        urgent_signs = st.multiselect(
            "Urgent warning signs — select any that apply",
            URGENT_WARNING_SIGNS,
            help="This check is local and is not sent to AI.",
        )
        submitted = st.form_submit_button(
            "See model screening result", type="primary", use_container_width=True
        )

    values = {
        "age": age,
        "gender": gender,
        "total_bilirubin": total_bilirubin,
        "direct_bilirubin": direct_bilirubin,
        "alkaline_phosphotase": alkaline_phosphotase,
        "alamine_aminotransferase": alamine_aminotransferase,
        "aspartate_aminotransferase": aspartate_aminotransferase,
        "total_proteins": total_proteins,
        "albumin": albumin,
        "albumin_globulin_ratio": albumin_globulin_ratio,
    }

    if submitted:
        st.session_state.pop("screening_result", None)
        st.session_state.pop("screening_error", None)
        if urgent_signs:
            st.session_state["urgent_signs"] = urgent_signs
        else:
            st.session_state.pop("urgent_signs", None)
            try:
                predicted_class, guidance = predict_with_guidance(
                    st.session_state["model_bundle"]["model"], values
                )
                st.session_state["screening_result"] = {
                    "class": predicted_class,
                    "guidance": guidance,
                }
            except ValueError as error:
                st.session_state["screening_error"] = str(error)
            else:
                st.session_state.pop("screening_error", None)

    if st.session_state.get("urgent_signs"):
        st.error(
            "A selected warning sign needs urgent medical attention. This demo "
            "will not run a model prediction. Seek urgent care or contact local "
            "emergency services now."
        )
    if st.session_state.get("screening_error"):
        st.error(st.session_state.pop("screening_error"))

def render_result():
    st.markdown("#### 02 / Your result")
    result = st.session_state.get("screening_result")
    if not result:
        st.info("Complete the lab fields to run the local screening model.")
        return

    predicted_class = result["class"]
    label = (
        "Class 1 — labelled “liver patient” in the source dataset"
        if predicted_class == 1
        else "Class 2 — labelled “not liver patient” in the source dataset"
    )
    st.markdown("**MODEL CLASSIFICATION**")
    st.subheader(label)
    st.write(result["guidance"])
    st.warning(
        "This small, imbalanced model is not clinically validated. Never use "
        "this result to diagnose, rule out a condition, or change treatment."
    )
    st.caption("Model output is not a diagnosis. Please consult a licensed clinician.")


def render_generic_guidance():
    st.markdown("#### 03 / General education")
    st.write(
        "Groq can generate general educational guidance. To protect your "
        "privacy, it receives no symptoms, lab values, or model result."
    )
    configured = bool(os.environ.get("GROQ_API_KEY"))
    if not configured:
        st.caption(
            "To enable Groq, set GROQ_API_KEY in the terminal and restart Streamlit."
        )
    if st.button(
        "Ask Groq for general guidance",
        disabled=not configured,
        key="generic_guidance_button",
    ):
        try:
            st.session_state["generic_guidance"] = get_generic_groq_guidance()
            st.session_state.pop("generic_guidance_error", None)
        except GuidanceError as error:
            st.session_state.pop("generic_guidance", None)
            st.session_state["generic_guidance_error"] = str(error)

    if st.session_state.get("generic_guidance_error"):
        st.error(st.session_state.pop("generic_guidance_error"))
    if st.session_state.get("generic_guidance"):
        st.text(st.session_state["generic_guidance"])
    else:
        st.caption("This content is general education, not personalized medical advice.")


def main():
    st.set_page_config(
        page_title="ILPD Lab Screening",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render_styles()
    render_header()

    try:
        st.session_state["model_bundle"] = load_model_bundle()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    left, right = st.columns([1.35, 0.85], gap="large")
    with left:
        with st.container(border=True):
            render_screening_form()
    with right:
        with st.container(border=True):
            render_result()
        with st.container(border=True):
            st.markdown("**Your health data stays local**")
            st.caption(
                "Lab values are processed by this local app and are not saved to "
                "a database. No health inputs are sent to Groq."
            )

    with st.container(border=True):
        render_generic_guidance()

    st.caption(
        "Research demo only · A class 2 result does not rule out illness; a class "
        "1 result does not confirm it. For urgent symptoms, contact local emergency services."
    )


if __name__ == "__main__":
    main()
