import streamlit as st
import joblib
import re
import nltk
import numpy as np
from gensim.models import Word2Vec
import time
import pandas as pd

# ==========================================
# 🚑 CORREÇÕES DE COMPATIBILIDADE (Scikit-learn)
# ==========================================
import sklearn.utils.validation
import sklearn.ensemble

# Patch para compatibilidade com versões mais recentes do scikit-learn
if not hasattr(sklearn.utils.validation, '_is_pandas_df'):
    def _is_pandas_df(X):
        return isinstance(X, pd.DataFrame)
    sklearn.utils.validation._is_pandas_df = _is_pandas_df

original_adaboost_init = sklearn.ensemble.AdaBoostClassifier.__init__
def patched_adaboost_init(self, *args, **kwargs):
    kwargs.pop('algorithm', None)
    original_adaboost_init(self, *args, **kwargs)
sklearn.ensemble.AdaBoostClassifier.__init__ = patched_adaboost_init

# ==========================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================
st.set_page_config(
    page_title="MindCare - Apresentação TCC",
    page_icon="🧠",
    layout="centered", 
    initial_sidebar_state="expanded"
)

# ==========================================
# CSS PERSONALIZADO (LARGURA E ESTILO)
# ==========================================
st.markdown(
    """
    <style>
    /* Aumenta a largura do container principal */
    .block-container {
        max_width: 1000px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Melhoria visual para o dicionário JSON */
    .stJson {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# BARRA LATERAL
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; margin-bottom: 20px;">
            <img src="https://cdn-icons-png.flaticon.com/512/4712/4712035.png" style="width: 40px; height: 40px; margin-right: 15px;">
            <span style="font-size: 22px; font-weight: bold; color: #111b21;">Sobre o Projeto</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        """
        **Título:** Inteligência Artificial com Ênfase em PLN para Detectar Indícios de Depressão.
        
        **Autores:**
        * Bruno Klein Gomes
        * Gabriel Souza Morisco
        * Kauã Marcelino Duque
        * Luccas Delgado
        * Ricardo Mantia da C. Castellani
        """
    )
    st.warning(
        """
        ⚠️ **Aviso Importante**
        
        Este sistema é um protótipo acadêmico para validação de métricas de ML (MLP + Word2Vec).
        
        Conforme detalhado no **Capítulo 6.1 (Escopo Futuro)**, este modelo visa auxiliar na triagem e não substitui o diagnóstico clínico profissional (Gold Standard).
        """
    )
    
    st.caption("Faculdade Impacta Tecnologia - 2025")

# ==========================================
# CARREGAMENTO DOS MODELOS
# ==========================================
@st.cache_resource(show_spinner=False)
def load_models():
    try:
        resources = ["stopwords", "omw-1.4", "wordnet", "punkt", "punkt_tab"]
        for res in resources:
            try:
                if res in ['stopwords', 'wordnet', 'omw-1.4']:
                    nltk.data.find(f'corpora/{res}')
                else:
                    nltk.data.find(f'tokenizers/{res}')
            except LookupError:
                nltk.download(res, quiet=True)
        
        # Carregando modelos treinados
        mlp = joblib.load('models/MLP_Depression.joblib')
        tfidf_data = joblib.load('models/tfidf_weights.joblib')
        w2v = Word2Vec.load('models/w2v_depression_model.model')
        return mlp, tfidf_data, w2v
    except Exception as e:
        st.error(f"Erro ao carregar modelos: {e}")
        return None, None, None

mlp_model, tfidf_weights, w2v_model = load_models()

# ==========================================
# LÓGICA DE IA (PRE-PROCESSAMENTO)
# ==========================================
def clean(text):
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    
    list_pessoal_pronouns = ["i", 'me', 'my', 'myself']
    lemmatizer = WordNetLemmatizer()
    english_stopwords = set(stopwords.words('english'))
    custom_stopwords = english_stopwords - set(list_pessoal_pronouns)
    
    text_input = re.sub(r'https?://\S+|www\.\S+', '', text)
    text_input = re.sub(r'[^a-zA-Z\s]', '', text_input)
    tokens = nltk.word_tokenize(text_input.lower())
    
    lem_tokens = [lemmatizer.lemmatize(token, pos='v') for token in tokens if token not in custom_stopwords]
    return lem_tokens

def get_weighted_average_vector(tokens, w2v_model, idf_weights, vector_size=100):
    weighted_vector = np.zeros(vector_size)
    total_weight = 0.0
    
    if hasattr(w2v_model, 'wv'):
        w2v_vocab = w2v_model.wv.key_to_index
        w2v_vectors = w2v_model.wv
    else:
        w2v_vocab = w2v_model.key_to_index
        w2v_vectors = w2v_model

    for token in tokens:
        if token in w2v_vocab and token in idf_weights:
            weight = idf_weights[token]
            word_vector = w2v_vectors[token]
            weighted_vector += word_vector * weight
            total_weight += weight
            
    if total_weight > 0:
        return weighted_vector / total_weight
    else:
        return np.zeros(vector_size)

# ==========================================
# INTERFACE DE CHAT
# ==========================================

ICON_ROBOT = "https://cdn-icons-png.flaticon.com/512/4712/4712035.png"
ICON_USER = "https://cdn-icons-png.flaticon.com/512/9131/9131529.png"

# --- TÍTULOS ---
st.markdown("<h1>MindCare AI</h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 14px; color: gray;'>• Protótipo TCC Engenharia da Computação •</p>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant", 
        "content": "Hello! I am **MindCare AI**. 🧠\n\nI analyze texts in **English** using MLP and Word2Vec. How are you feeling today?",
        "debug_info": None
    })

# Renderiza Mensagens Anteriores
for message in st.session_state.messages:
    current_avatar = ICON_USER if message["role"] == "user" else ICON_ROBOT
    with st.chat_message(message["role"], avatar=current_avatar):
        st.markdown(message["content"])
        
        if message.get("debug_info"):
            with st.expander("📊 Technical Data (History)"):
                d = message["debug_info"]
                st.write("**Extracted Tokens:**")
                st.code(str(d['tokens']), language='python')
                
                # Contexto da Frase
                if 'phrase_context' in d:
                     st.write("**Global Phrase Context (Inference):**")
                     st.json(d['phrase_context'])

                st.write(f"**MLP Confidence:** `{d['prob']:.2%}`")
                st.progress(d['prob'])

# Input do Usuário
if prompt := st.chat_input("Type here..."):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=ICON_USER):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=ICON_ROBOT):
        with st.spinner("Processing NLP Pipeline..."):
            time.sleep(0.6)
            
            debug_data = None
            
            if mlp_model is None:
                response_text = "❌ Error: Models not loaded."
            else:
                tokens = clean(prompt)
                
                if not tokens:
                    response_text = "⚠️ Please write a complete sentence in English so I can analyze the tokens."
                else:
                    vector = get_weighted_average_vector(tokens, w2v_model, tfidf_weights)
                    vector_reshaped = vector.reshape(1, -1)
                    
                    prediction = mlp_model.predict(vector_reshaped)[0]
                    probability_array = mlp_model.predict_proba(vector_reshaped)[0]
                    prob_depressao = probability_array[1]
                    
                    # --- EXTRAÇÃO DE DADOS PARA DEBUG ---
                    phrase_context_inference = []
                    
                    if hasattr(w2v_model, 'wv'):
                        vectors_ref = w2v_model.wv
                    else:
                        vectors_ref = w2v_model
                    
                    # INFERÊNCIA DE CONTEXTO GLOBAL
                    # Usamos o vetor MÉDIO da frase (vector) e buscamos quem ele seria se fosse uma palavra
                    try:
                        # Se o vetor não for tudo zero (frase válida)
                        if np.any(vector):
                            similar_by_phrase = vectors_ref.similar_by_vector(vector, topn=3)
                            phrase_context_inference = [f"{w} ({s:.2f})" for w, s in similar_by_phrase]
                        else:
                             phrase_context_inference = ["Unknown Context (Vectors are zero)"]
                    except Exception as e:
                        phrase_context_inference = [f"Error inferring context: {str(e)}"]

                    debug_data = {
                        "tokens": tokens,
                        "prob": prob_depressao,
                        "pred": int(prediction),
                        "phrase_context": phrase_context_inference
                    }

                    if prediction == 1:
                        response_text = f"""
                        🔴 **Potential Indication Detected**
                        
                        The analysis suggests linguistic patterns often associated with depression.
                        
                        *Note: This is an automatic classification based on the MLP model.*
                        """
                    else:
                        response_text = f"""
                        🟢 **No Indication Detected**
                        
                        The text appears to be within healthy linguistic parameters.
                        """

        st.markdown(response_text)
        
        if debug_data:
            with st.expander("🔍 Analysis Details (TCC Demo)", expanded=True):
                st.caption("This section visualizes the NLP pipeline for the academic board.")
                
                c1, c2 = st.columns([2, 1])
                
                with c1:
                    st.markdown("**1. Preprocessed Tokens:**")
                    st.info(f"{debug_data['tokens']}")
                
                with c2:
                    st.markdown("**2. Model Decision:**")
                    if debug_data['pred'] == 1:
                        st.error(f"Class: Depressive\nProb: {debug_data['prob']:.1%}")
                    else:
                        st.success(f"Class: Healthy\nProb: {debug_data['prob']:.1%}")

                st.markdown("---")
                
                # --- CONTEXTO GLOBAL DA FRASE ---
                st.markdown("**3. Global Phrase Context Inference:**")
                st.caption("Conceitos matematicamente mais próximos do **Vetor Médio da Frase**:")
                st.write(debug_data['phrase_context'])
                
                st.markdown("---")
                st.markdown("**4. Confidence Vector (Probability):**")
                st.progress(debug_data['prob'])

        st.session_state.messages.append({
            "role": "assistant", 
            "content": response_text,
            "debug_info": debug_data
        })