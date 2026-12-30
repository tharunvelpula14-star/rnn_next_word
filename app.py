import streamlit as st
import torch
import torch.nn as nn
# ---------------------------------------
# Page Configuration
# ---------------------------------------
st.set_page_config(
    page_title="RNN Next Word Prediction",
    page_icon="🧠",
    layout="centered"
)
# ---------------------------------------
# Title
# ---------------------------------------
st.title("🧠 RNN Next Word Prediction")
st.write(
    "Enter a sentence and let the trained RNN "
    "predict the next words."
)
# ---------------------------------------
# Load Saved Model
# ---------------------------------------
checkpoint = torch.load(
    "rnn_model.pth",
    map_location=torch.device("cpu"),
    weights_only=False
)


# ---------------------------------------
# Get Model Information
# ---------------------------------------

vocab_size = checkpoint["vocab_size"]

embedding_dim = checkpoint["embedding_dim"]

hidden_dim = checkpoint["hidden_dim"]

sequence_length = checkpoint["sequence_length"]

word_to_index = checkpoint["word_to_index"]

index_to_word = checkpoint["index_to_word"]


# ---------------------------------------
# Recreate Layers
# ---------------------------------------

embedding = nn.Embedding(
    vocab_size,
    embedding_dim
)

rnn = nn.RNN(
    embedding_dim,
    hidden_dim,
    batch_first=True
)

fc = nn.Linear(
    hidden_dim,
    vocab_size
)


# ---------------------------------------
# Load Trained Weights
# ---------------------------------------

embedding.load_state_dict(
    checkpoint["embedding_state_dict"]
)

rnn.load_state_dict(
    checkpoint["rnn_state_dict"]
)

fc.load_state_dict(
    checkpoint["fc_state_dict"]
)


# ---------------------------------------
# Evaluation Mode
# ---------------------------------------

embedding.eval()

rnn.eval()

fc.eval()


# ---------------------------------------
# User Input
# ---------------------------------------

st.subheader("Enter your sentence")

sentence = st.text_input(
    "Input",
    value="Artificial intelligence"
)


# ---------------------------------------
# Number of Words
# ---------------------------------------

num_words = st.slider(
    "Number of words to generate",
    min_value=1,
    max_value=10,
    value=5
)


# ---------------------------------------
# Predict Button
# ---------------------------------------

if st.button("🚀 Generate Text"):

    result = sentence.lower()

    unknown_word = False


    # -----------------------------------
    # Generate Multiple Words
    # -----------------------------------

    for _ in range(num_words):

        input_words = result.split()

        sequence = input_words[
            -sequence_length:
        ]


        # Check vocabulary
        for word in sequence:

            if word not in word_to_index:

                st.error(
                    f"Word '{word}' is not present "
                    "in the training vocabulary."
                )

                unknown_word = True

                break


        if unknown_word:
            break


        # --------------------------------
        # Convert Words to Numbers
        # --------------------------------

        input_sequence = []

        for word in sequence:

            input_sequence.append(
                word_to_index[word]
            )


        # --------------------------------
        # Convert to Tensor
        # --------------------------------

        input_tensor = torch.tensor(
            [input_sequence],
            dtype=torch.long
        )


        # --------------------------------
        # Embedding
        # --------------------------------

        embedded = embedding(input_tensor)


        # --------------------------------
        # RNN
        # --------------------------------

        output, hidden = rnn(embedded)


        # --------------------------------
        # Last Time Step
        # --------------------------------

        output = output[:, -1, :]


        # --------------------------------
        # Fully Connected
        # --------------------------------

        output = fc(output)


        # --------------------------------
        # Predict Word
        # --------------------------------

        predicted_index = torch.argmax(
            output,
            dim=1
        ).item()


        predicted_word = index_to_word[
            predicted_index
        ]


        # --------------------------------
        # Add Word to Result
        # --------------------------------

        result = result + " " + predicted_word


    # -----------------------------------
    # Display Result
    # -----------------------------------

    if not unknown_word:

        st.success("Generated Text")

        st.write(
            result
        )