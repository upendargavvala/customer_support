import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import re


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Customer Support Ticket Classifier",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "models/best_multi_head_attention.keras"
TOKENIZER_PATH = "models/multi_head_tokenizer.pkl"
LABEL_ENCODER_PATH = "models/multi_head_label_encoder.pkl"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    return model


# ============================================================
# LOAD TOKENIZER
# ============================================================

@st.cache_resource
def load_tokenizer():

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    return tokenizer


# ============================================================
# LOAD LABEL ENCODER
# ============================================================

@st.cache_resource
def load_label_encoder():

    with open(LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)

    return label_encoder


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def preprocess_text(text):

    text = text.lower()

    # Remove placeholders
    text = re.sub(
        r"\{\{.*?\}\}",
        " ",
        text
    )

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        " ",
        text
    )

    # Remove special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# INTENT → CATEGORY
# ============================================================

def get_category(intent):

    category_mapping = {

        "cancel_order": "Order Management",

        "track_order": "Order Management",

        "change_shipping_address":
            "Order Management",

        "refund": "Payments & Refunds",

        "payment": "Payments & Refunds",

        "activate_my_card": "Card Services",

        "cash_withdrawal": "Banking",

        "cash_withdrawal_charge":
            "Banking",

        "apple_pay_or_google_pay":
            "Digital Payments"
    }

    return category_mapping.get(
        intent,
        "Customer Support"
    )


# ============================================================
# INTENT → SUPPORT TEAM
# ============================================================

def get_support_team(intent):

    if (
        "order" in intent
        or "shipping" in intent
        or "track" in intent
    ):
        return "Order Support"

    elif (
        "refund" in intent
        or "payment" in intent
        or "cash" in intent
    ):
        return "Payments Support"

    elif "card" in intent:

        return "Card Support"

    elif "account" in intent:

        return "Account Support"

    else:

        return "General Customer Support"


# ============================================================
# SUGGESTED RESPONSE
# ============================================================

def get_response(intent):

    responses = {

        "cancel_order":
            "Your request is related to order cancellation. "
            "The Order Support team can assist you with cancelling "
            "your order.",

        "track_order":
            "Your query is related to order tracking. "
            "The Order Support team can help you check your "
            "delivery status.",

        "change_shipping_address":
            "Your request concerns changing the shipping address. "
            "The Order Support team can assist you.",

        "refund":
            "Your query has been identified as a refund request. "
            "The Payments Support team can assist you.",

        "activate_my_card":
            "Your query is related to card activation. "
            "The Card Support team can guide you."
    }

    return responses.get(
        intent,
        "Your query has been classified successfully. "
        "The appropriate support team can assist you further."
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_intent(
    text,
    model,
    tokenizer,
    label_encoder
):

    # Preprocess
    cleaned_text = preprocess_text(text)

    # Convert text → sequence
    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    # IMPORTANT:
    # Use the SAME max length used during training
    padded_sequence = tf.keras.preprocessing.sequence.pad_sequences(
        sequence,
        maxlen=50,
        padding="post",
        truncating="post"
    )

    # Prediction
    probabilities = model.predict(
        padded_sequence,
        verbose=0
    )

    predicted_index = np.argmax(
        probabilities[0]
    )

    confidence = probabilities[0][
        predicted_index
    ]

    # Convert class index → intent
    intent = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    return (
        intent,
        confidence,
        cleaned_text
    )


# ============================================================
# LOAD EVERYTHING
# ============================================================

try:

    model = load_model()

    tokenizer = load_tokenizer()

    label_encoder = load_label_encoder()

    model_loaded = True

except Exception as e:

    model_loaded = False

    st.error(
        f"Error loading model or preprocessing files: {e}"
    )


# ============================================================
# TITLE
# ============================================================

st.markdown(
    """
    <h1 style="text-align:center;">
    Intelligent Customer Support
    Ticket Classification & Routing
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style="text-align:center;">
    Multi-Head Attention Based NLP Intent Classification System
    </p>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Project Information")

    st.write(
        "**Model:** Multi-Head Attention"
    )

    st.write(
        "**Task:** Customer Intent Classification"
    )

    st.write(
        "**Number of Intents:** 27"
    )

# ============================================================
# CUSTOMER QUERY
# ============================================================

st.subheader(
    "Enter Customer Query"
)

query = st.text_area(
    "Customer Message",
    placeholder="Example: I want to cancel my order",
    height=150
)


# ============================================================
# CLASSIFY
# ============================================================

if st.button(
    "Classify Query",
    width="stretch"
):

    if not query.strip():

        st.warning(
            "Please enter a customer query."
        )

    elif not model_loaded:

        st.error(
            "Model could not be loaded."
        )

    else:

        with st.spinner(
            "Analyzing customer query..."
        ):

            intent, confidence, cleaned_text = (
                predict_intent(
                    query,
                    model,
                    tokenizer,
                    label_encoder
                )
            )

            category = get_category(
                intent
            )

            support_team = get_support_team(
                intent
            )

            response = get_response(
                intent
            )


        # ====================================================
        # RESULTS
        # ====================================================

        st.success(
            "Query classified successfully!"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Predicted Intent",
                intent
            )

        with col2:

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

        with col3:

            st.metric(
                "Category",
                category
            )


        st.divider()


        # ====================================================
        # ROUTING
        # ====================================================

        st.subheader(
            "Recommended Routing"
        )

        st.info(
            f"**Support Team:** {support_team}"
        )


        # ====================================================
        # RESPONSE
        # ====================================================

        st.subheader(
            "Suggested Response"
        )

        st.write(
            response
        )


        # ====================================================
        # PREPROCESSING
        # ====================================================

        with st.expander(
            "View Preprocessed Query"
        ):

            st.write(
                cleaned_text
            )


# ============================================================
# SAMPLE QUERIES
# ============================================================

st.divider()

st.subheader(
    "Try Sample Queries"
)

sample_queries = [
    "I want to cancel my order",
    "Where is my package?",
    "I need a refund for my purchase",
    "How can I change my delivery address?"
]

for sample in sample_queries:

    st.write(
        f"• {sample}"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Intelligent Customer Support Ticket Classification "
    "& Routing System | NLP + Multi-Head Attention"
)