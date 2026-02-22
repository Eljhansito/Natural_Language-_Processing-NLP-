# Práctica Final NLP — Análisis de Sentimiento en Amazon Reviews

**Dataset:** Amazon Reviews (Home & Kitchen) — 50.000 reseñas
**Fecha:** Febrero 2026

---

## Descripción

Pipeline completo de NLP para clasificación binaria de sentimiento (positivo / negativo)
sobre reseñas del dominio *Home & Kitchen* de Amazon. Incluye EDA exhaustivo, preprocesado,
entrenamiento de múltiples modelos con validación cruzada, optimización de hiperparámetros
con GridSearchCV y visualización de resultados.

---

## Resultados

| Modelo | CV F1 Macro | Test F1 Macro | F1 Negativo | F1 Positivo |
|--------|:-----------:|:-------------:|:-----------:|:-----------:|
| Dummy (Baseline) | 0.4730 | 0.4731 | 0.0000 | 0.9461 |
| NaiveBayes + BoW | 0.7767 | 0.7799 | 0.6121 | 0.9478 |
| LogReg + BoW | 0.8004 | 0.8095 | 0.6626 | 0.9565 |
| LogReg + TF-IDF | 0.7933 | 0.8030 | 0.6580 | 0.9479 |
| LinearSVC + TF-IDF (GridSearch) | 0.8045 | 0.8082 | 0.6635 | 0.9529 |
| **LogReg + TF-IDF (GridSearch)** ✅ | **0.8099** | **0.8154** | **0.6758** | **0.9550** |

> Métrica principal: **F1 Macro** — el dataset presenta fuerte desbalanceo (~90% positivo / ~10% negativo).
> Accuracy sería engañosa (un modelo trivial alcanzaría ~90%).

**Modelo ganador:** LogReg + TF-IDF con C=5.0 (encontrado por GridSearchCV).

---

## Estructura del Proyecto

```
Proyecto/
├── Practica_Final_NLP.ipynb     # Notebook principal (ejecutado con outputs)
├── Datasets/
│   └── reviews_Home_and_Kitchen_5.json.gz
├── star_distribution.png        # Distribución de estrellas
├── ngram_frequencies.png        # Top unigrams, bigrams y trigrams
├── wordcloud.png                # Nube de palabras del corpus
├── word2vec_2d.png              # Embeddings Word2Vec proyectados con PCA
├── confusion_matrices.png       # Matrices de confusión — modelos base
├── roc_pr_curves.png            # Curvas ROC y Precision-Recall — base
├── feature_importance.png       # Coeficientes del modelo ganador
├── confusion_optimized.png      # Matrices de confusión — modelos optimizados
├── roc_pr_optimized.png         # Curvas ROC y Precision-Recall — optimizados
└── env/                         # Entorno virtual Python 3.12
```

---

## Contenido del Notebook

### Ejercicio 1 — EDA
- Exploración defensiva: tipos, nulos (327 en `reviewerName`), duplicados
- Distribución de estrellas: 66.5% de 5⭐, fuerte desbalanceo
- Cardinalidad del vocabulario: **78.633 palabras únicas**, 2.49M tokens
- N-gramas más frecuentes (unigrams, bigrams, trigrams)
- WordCloud generado desde frecuencias reales del corpus
- Word2Vec entrenado **exclusivamente en train** + visualización 2D con PCA

### Ejercicio 2 — Preprocesado
- Lowercase → eliminación de caracteres no alfabéticos → tokenización
- Eliminación de stopwords (NLTK)
- Lematización con `WordNetLemmatizer`
- 46.585 muestras tras descartar neutras (3⭐)

### Ejercicio 3 — Modelado
- Split **stratificado 80/20 antes de vectorizar** (sin data leakage)
- `sklearn.Pipeline` encapsula vectorizador + clasificador
- DummyClassifier como suelo de referencia
- NaiveBayes + BoW | LogReg + BoW | LogReg + TF-IDF
- Cross-validation estratificada 5-fold (`StratifiedKFold`)

### Ejercicio 4 — Métricas
- Tabla comparativa con F1 Macro, F1 por clase, gap overfitting
- Matrices de confusión para todos los modelos
- Curvas ROC y Precision-Recall
- Interpretabilidad: top 20 coeficientes positivos/negativos
- Análisis de errores: ejemplos de False Positives y False Negatives

### Ejercicio 5 — Clasificador Optimizado
- `GridSearchCV` sobre parámetro de regularización `C` (solo sobre train)
- **LogReg + TF-IDF**: C óptimo = 5.0 → CV F1 = 0.8099
- **LinearSVC + TF-IDF**: C óptimo = 0.5 → CV F1 = 0.8045
- SVC calibrado con `CalibratedClassifierCV` para curvas ROC/PR
- Tabla comparativa final: originales vs optimizados

---

## Garantías Anti-Data Leakage

- Split train/test **antes** de cualquier vectorización
- Vectorizadores dentro del `Pipeline` → `fit_transform` solo en train
- `GridSearchCV` ejecutado **exclusivamente sobre datos de entrenamiento**
- Word2Vec entrenado solo con `X_train`
- Test set usado **una única vez** en la evaluación final

---

## Cómo Ejecutar

```bash
# 1. Activar el entorno virtual
.\env\Scripts\Activate.ps1      # Windows PowerShell
source env/bin/activate          # Linux / macOS

# 2. Abrir el notebook
jupyter notebook Practica_Final_NLP.ipynb

# 3. Ejecutar todas las celdas
# Kernel → Restart & Run All
```

---

## Dependencias

| Librería | Versión |
|----------|---------|
| pandas | 3.0.0 |
| numpy | 2.4.2 |
| matplotlib | 3.10.8 |
| scikit-learn | 1.8.0 |
| nltk | 3.9.2 |
| wordcloud | 1.9.6 |
| gensim | 4.4.0 |

---
