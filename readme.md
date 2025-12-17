# 🧠 MindCare AI - Detecção de Indícios de Depressão via PLN

Este repositório contém o código-fonte do protótipo desenvolvido como Trabalho de Conclusão de Curso (TCC) para o curso de Engenharia da Computação da Faculdade Impacta Tecnologia (2025).

O projeto utiliza técnicas de Processamento de Linguagem Natural (PLN) e Aprendizado de Máquina para analisar textos em inglês e identificar padrões linguísticos associados à depressão.

## 👥 Integrantes do Grupo
* **Bruno Klein Gomes**
* **Gabriel Souza Morisco**
* **Kauã Marcelino Duque**
* **Luccas Delgado**
* **Ricardo Mantia da C. Castellani**

---

## ⚠️ Disclaimer (Aviso Importante)
> **Este sistema é um protótipo acadêmico para validação de métricas de ML (MLP + Word2Vec).**
>
> Conforme detalhado no **Capítulo 6.1 (Escopo Futuro)** da monografia, este modelo visa auxiliar na triagem e **não substitui o diagnóstico clínico profissional (Gold Standard)**. O uso desta ferramenta é estritamente educacional e de pesquisa.

---

## 🛠️ Tecnologias Utilizadas
O projeto foi desenvolvido em **Python** utilizando as seguintes bibliotecas principais:

* **Streamlit:** Interface web interativa.
* **Scikit-learn:** Implementação do modelo MLP (Multi-Layer Perceptron).
* **Gensim:** Implementação do modelo Word2Vec para vetorização de palavras e inferência de contexto.
* **NLTK:** Pré-processamento de texto (tokenização, remoção de stopwords, lemmatização).
* **Pandas & NumPy:** Manipulação de dados e operações vetoriais.