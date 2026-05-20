#03_baselines.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import time
import warnings
warnings.filterwarnings('ignore')

# True para testar com uma amostra pequena, False para o dataset completo
USE_SAMPLE = False
SAMPLE_SIZE = 1000

print("\n" + "="*70)
print("🎯 BASELINES - SENTIMENT ANALYSIS IMDB")
print("="*70)
print(f"\n⚙️  Modo: {'SAMPLE (' + str(SAMPLE_SIZE) + ' reviews)' if USE_SAMPLE else 'DATASET COMPLETO'}")

print("\n" + "="*70)
print("📂 CARREGANDO DADOS")
print("="*70)

df_train = pd.read_csv('imdb_reviews_train_clean.csv')
print(f"\n✓ Train carregado: {df_train.shape[0]:,} reviews")

df_test = pd.read_csv('imdb_reviews_test_clean.csv')
print(f"✓ Test carregado: {df_test.shape[0]:,} reviews")

if USE_SAMPLE:
    df_train = df_train.sample(n=min(SAMPLE_SIZE, len(df_train)), random_state=123)
    df_test = df_test.sample(n=min(SAMPLE_SIZE//2, len(df_test)), random_state=123)
    print(f"\n⚠️  USANDO SAMPLE: Train={len(df_train)}, Test={len(df_test)}")

# pos=1, neg=0
label_map = {'pos': 1, 'neg': 0}
df_train['label_num'] = df_train['label'].map(label_map)
df_test['label_num'] = df_test['label'].map(label_map)

print(f"\n📊 Distribuição Train: {df_train['label'].value_counts().to_dict()}")
print(f"📊 Distribuição Test: {df_test['label'].value_counts().to_dict()}")


def calcular_metricas(y_true, y_pred, nome_modelo, tempo_execucao):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='binary')
    rec = recall_score(y_true, y_pred, average='binary')
    f1 = f1_score(y_true, y_pred, average='binary')
    cm = confusion_matrix(y_true, y_pred)

    return {
        'Modelo': nome_modelo,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'Tempo (s)': tempo_execucao,
        'Confusion Matrix': cm
    }

def imprimir_metricas(metricas):
    print(f"\n{'Métrica':<15} {'Valor':>10}")
    print("-" * 27)
    print(f"{'Accuracy':<15} {metricas['Accuracy']:>10.4f}")
    print(f"{'Precision':<15} {metricas['Precision']:>10.4f}")
    print(f"{'Recall':<15} {metricas['Recall']:>10.4f}")
    print(f"{'F1-Score':<15} {metricas['F1-Score']:>10.4f}")
    print(f"{'Tempo (s)':<15} {metricas['Tempo (s)']:>10.2f}")

    print(f"\n📊 Confusion Matrix:")
    cm = metricas['Confusion Matrix']
    print(f"              Pred NEG  Pred POS")
    print(f"True NEG      {cm[0][0]:>8}  {cm[0][1]:>8}")
    print(f"True POS      {cm[1][0]:>8}  {cm[1][1]:>8}")


print("\n" + "="*70)
print("🔹 BASELINE 1: VADER")
print("="*70)

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    print("\n⏳ Instalando/verificando VADER...")
    vader_analyzer = SentimentIntensityAnalyzer()

    def vader_predict(text):
        scores = vader_analyzer.polarity_scores(text)
        return 1 if scores['compound'] > 0 else 0

    print("✓ VADER carregado com sucesso!")
    print("\n⏳ Processando reviews...")

    start_time = time.time()
    vader_predictions = df_test['text'].apply(vader_predict)
    vader_time = time.time() - start_time

    vader_metrics = calcular_metricas(
        df_test['label_num'],
        vader_predictions,
        'VADER',
        vader_time
    )

    imprimir_metricas(vader_metrics)

except ImportError:
    print("\n❌ VADER não instalado!")
    print("💡 Instala com: pip install vaderSentiment")
    vader_metrics = None

print("\n" + "="*70)
print("🔹 BASELINE 2: TEXTBLOB")
print("="*70)

try:
    from textblob import TextBlob

    def textblob_predict(text):
        blob = TextBlob(text)
        return 1 if blob.sentiment.polarity > 0 else 0

    print("✓ TextBlob carregado com sucesso!")
    print("\n⏳ Processando reviews...")

    start_time = time.time()
    textblob_predictions = df_test['text'].apply(textblob_predict)
    textblob_time = time.time() - start_time

    textblob_metrics = calcular_metricas(
        df_test['label_num'],
        textblob_predictions,
        'TextBlob',
        textblob_time
    )

    imprimir_metricas(textblob_metrics)

except ImportError:
    print("\n❌ TextBlob não instalado!")
    print("💡 Instala com: pip install textblob")
    textblob_metrics = None

print("\n" + "="*70)
print("🔹 BASELINE 3: SPACY + SPACYTEXTBLOB")
print("="*70)

try:
    import spacy
    from spacytextblob.spacytextblob import SpacyTextBlob

    print("\n⏳ Carregando modelo spaCy...")

    try:
        nlp = spacy.load('en_core_web_sm')
    except OSError:
        print("⚠️  Modelo 'en_core_web_sm' não encontrado")
        print("💡 Baixa com: python -m spacy download en_core_web_sm")
        raise ImportError("spaCy model not found")

    nlp.add_pipe('spacytextblob')

    def spacy_predict(text):
        doc = nlp(text[:1000000])
        return 1 if doc._.blob.polarity > 0 else 0

    print("✓ spaCy carregado com sucesso!")
    print("\n⏳ Processando reviews (pode demorar mais)...")

    start_time = time.time()
    spacy_predictions = df_test['text'].apply(spacy_predict)
    spacy_time = time.time() - start_time

    spacy_metrics = calcular_metricas(
        df_test['label_num'],
        spacy_predictions,
        'spaCy+TextBlob',
        spacy_time
    )

    imprimir_metricas(spacy_metrics)

except (ImportError, OSError):
    print("\n❌ spaCy não configurado!")
    print("💡 Instala com:")
    print("   pip install spacy spacytextblob")
    print("   python -m spacy download en_core_web_sm")
    spacy_metrics = None

print("\n" + "="*70)
print("🔹 BASELINE 4: LOGISTIC REGRESSION + TF-IDF")
print("="*70)

print("\n⏳ Criando features TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# fit no train, transform em ambos (sem data leakage)
start_time = time.time()
X_train = vectorizer.fit_transform(df_train['text'])
X_test = vectorizer.transform(df_test['text'])
y_train = df_train['label_num']
y_test = df_test['label_num']

print(f"✓ Features TF-IDF criadas: {X_train.shape[1]:,} features")

print("\n⏳ Treinando Logistic Regression...")
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=123,
    n_jobs=-1
)
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)
lr_time = time.time() - start_time

lr_metrics = calcular_metricas(
    y_test,
    lr_predictions,
    'LogReg + TF-IDF',
    lr_time
)

print("✓ Modelo treinado!")
imprimir_metricas(lr_metrics)

print("\n" + "="*70)
print("📊 COMPARAÇÃO DE TODOS OS BASELINES")
print("="*70)

all_metrics = []
for m in [vader_metrics, textblob_metrics, spacy_metrics, lr_metrics]:
    if m is not None:
        all_metrics.append({
            'Modelo': m['Modelo'],
            'Accuracy': m['Accuracy'],
            'Precision': m['Precision'],
            'Recall': m['Recall'],
            'F1-Score': m['F1-Score'],
            'Tempo (s)': m['Tempo (s)']
        })

if all_metrics:
    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.sort_values('F1-Score', ascending=False)

    print("\n📈 TABELA DE RESULTADOS:")
    print(results_df.to_string(index=False))

    results_df.to_csv('03_baseline_results.csv', index=False)
    print(f"\n✓ Resultados salvos: 03_baseline_results.csv")

    best_model = results_df.iloc[0]['Modelo']
    best_f1 = results_df.iloc[0]['F1-Score']
    print(f"\n🏆 MELHOR BASELINE: {best_model} (F1-Score: {best_f1:.4f})")

print("\n" + "="*70)
print("📊 GERANDO VISUALIZAÇÕES")
print("="*70)

if all_metrics:
    fig = plt.figure(figsize=(16, 10))

    ax1 = plt.subplot(2, 3, 1)
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(results_df))
    width = 0.2

    for i, metric in enumerate(metrics_to_plot):
        ax1.bar(x + i*width, results_df[metric], width,
                label=metric, alpha=0.8)

    ax1.set_xlabel('Modelo')
    ax1.set_ylabel('Score')
    ax1.set_title('Comparação de Métricas', fontweight='bold')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(results_df['Modelo'], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, 1])

    ax2 = plt.subplot(2, 3, 2)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(results_df)))
    ax2.barh(results_df['Modelo'], results_df['F1-Score'], color=colors, alpha=0.8)
    ax2.set_xlabel('F1-Score')
    ax2.set_title('F1-Score por Modelo', fontweight='bold')
    ax2.set_xlim([0, 1])
    ax2.grid(axis='x', alpha=0.3)

    ax3 = plt.subplot(2, 3, 3)
    ax3.bar(results_df['Modelo'], results_df['Tempo (s)'],
            color='coral', alpha=0.8, edgecolor='black')
    ax3.set_ylabel('Tempo (segundos)')
    ax3.set_title('Tempo de Execução', fontweight='bold')
    ax3.set_xticklabels(results_df['Modelo'], rotation=45, ha='right')
    ax3.grid(axis='y', alpha=0.3)

    cm_positions = [(2, 3, 4), (2, 3, 5), (2, 3, 6)]
    for idx, m in enumerate([vader_metrics, textblob_metrics, spacy_metrics, lr_metrics]):
        if m is not None and idx < 3:
            ax = plt.subplot(*cm_positions[idx])
            cm = m['Confusion Matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['NEG', 'POS'],
                       yticklabels=['NEG', 'POS'],
                       ax=ax, cbar=False)
            ax.set_title(f'{m["Modelo"]}\nConfusion Matrix', fontweight='bold')
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')

    if lr_metrics is not None and len(all_metrics) >= 4:
        fig2, ax_extra = plt.subplots(1, 1, figsize=(6, 5))
        cm = lr_metrics['Confusion Matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                   xticklabels=['NEG', 'POS'],
                   yticklabels=['NEG', 'POS'],
                   ax=ax_extra, cbar=True)
        ax_extra.set_title(f'{lr_metrics["Modelo"]}\nConfusion Matrix',
                          fontweight='bold', fontsize=14)
        ax_extra.set_ylabel('True Label')
        ax_extra.set_xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('03_baseline_cm_logreg.png', dpi=300, bbox_inches='tight')
        print(f"✓ Confusion Matrix LR salva: 03_baseline_cm_logreg.png")
        plt.close()

    plt.tight_layout()
    plt.savefig('03_baseline_comparacao.png', dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico comparativo salvo: 03_baseline_comparacao.png")
    plt.close()

print("\n" + "="*70)
print("💾 SALVANDO PREDIÇÕES")
print("="*70)

predictions_df = df_test[['text', 'label', 'label_num']].copy()

if vader_metrics:
    predictions_df['vader_pred'] = vader_predictions
if textblob_metrics:
    predictions_df['textblob_pred'] = textblob_predictions
if spacy_metrics:
    predictions_df['spacy_pred'] = spacy_predictions
if lr_metrics:
    predictions_df['logreg_pred'] = lr_predictions

predictions_df.to_csv('03_baseline_predictions.csv', index=False)
print(f"✓ Predições salvas: 03_baseline_predictions.csv")

print("\n" + "="*70)
print("✅ ANÁLISE BASELINE CONCLUÍDA!")
print("="*70)

if all_metrics:
    print(f"""
📊 RESUMO:
   • Modelos testados: {len(all_metrics)}
   • Reviews testadas: {len(df_test):,}
   • Melhor modelo: {best_model} (F1={best_f1:.4f})

📁 OUTPUTS GERADOS:
   ✓ 03_baseline_results.csv - Tabela de métricas
   ✓ 03_baseline_predictions.csv - Predições de todos os modelos
   ✓ 03_baseline_comparacao.png - Gráficos comparativos
   ✓ 03_baseline_cm_logreg.png - CM Logistic Regression

🎯 PRÓXIMOS PASSOS:
   1. Análise de erros dos modelos
   2. Implementar léxicos (NRC EmoLex)
   3. Fine-tuning de modelos mais complexos
""")
else:
    print("\n⚠️  Nenhum modelo foi executado com sucesso!")
    print("💡 Verifica as dependências instaladas")

print("="*70)
