
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import re
import html
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------
# 1. Configuration de l'application
# --------------------------------

st.set_page_config(
    page_title="Autocomplétion de tweets",
    page_icon="💬",
    layout="centered"
)

MAX_INPUT_LEN = 27

# --------------------------------
# 2. Chargement du modèle
# --------------------------------

from huggingface_hub import hf_hub_download

@st.cache_resource
def charger_modele():

    chemin_modele = hf_hub_download(
        repo_id="aicha-max/autocompletion-tweets-lstm",
        filename="modele_autocompletion.keras",
        repo_type="model"
    )

    modele = tf.keras.models.load_model(chemin_modele)

    with open("tokenizer.pkl", "rb") as fichier:
        tokenizer = pickle.load(fichier)

    return modele, tokenizer

try:
    model, tokenizer = charger_modele()
except Exception as e:
    st.error(f"Erreur lors du chargement : {e}")
    st.stop()

# --------------------------------
# 3. Nettoyage du texte
# --------------------------------

def nettoyer_texte(texte):
    texte = html.unescape(texte)
    texte = texte.lower()
    texte = re.sub(r"https?://\S+|www\.\S+", " ", texte)
    texte = re.sub(r"@\w+", " ", texte)
    texte = re.sub(r"#", "", texte)
    texte = texte.replace("’", "'")
    texte = re.sub(r"[^\w\s']", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()

    return texte

# --------------------------------
# 4. Prédiction du prochain mot
# --------------------------------

def predire_prochains_mots(phrase, top_k=5):

    texte = nettoyer_texte(phrase)

    sequences = tokenizer.texts_to_sequences([texte])

    if not sequences or not sequences[0]:
        return []

    sequence = sequences[0]

    sequence_pad = pad_sequences(
        [sequence],
        maxlen=MAX_INPUT_LEN,
        padding="post",
        truncating="pre"
    )

    predictions = model.predict(
        sequence_pad,
        verbose=0
    )[0]

    meilleurs_indices = np.argsort(predictions)[-top_k:][::-1]

    resultats = []

    for indice in meilleurs_indices:
        mot = tokenizer.index_word.get(indice)

        if mot is not None:
            probabilite = float(predictions[indice]) * 100

            resultats.append((mot, probabilite))

    return resultats

# --------------------------------
# 5. Interface Streamlit
# --------------------------------

st.title("💬 Autocomplétion de tweets")

st.subheader("Prédiction du prochain mot avec LSTM")

st.write(
    "Saisissez une phrase et laissez le modèle "
    "proposer les mots les plus probables."
)

phrase = st.text_area(
    "Votre phrase :",
    placeholder="Exemple : aujourd'hui je vais au",
    height=120
)

if st.button("Prédire le prochain mot", type="primary"):

    if not phrase.strip():
        st.warning("Veuillez saisir une phrase.")

    else:
        resultats = predire_prochains_mots(phrase)

        if resultats:
            st.success("Voici les prochains mots proposés :")

            for i, (mot, probabilite) in enumerate(resultats, 1):
                st.write(
                    f"**{i}. {mot}** — {probabilite:.2f} %"
                )

        else:
            st.warning(
                "Aucun mot connu du vocabulaire n'a été trouvé. "
                "Essayez une autre phrase."
            )

st.divider()

st.caption(
    "Projet de Deep Learning — Prédiction du prochain mot "
    "à partir de tweets français avec un réseau LSTM."
)