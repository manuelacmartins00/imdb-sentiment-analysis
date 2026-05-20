#04_lexicon_nrc.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
import re
import time
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("📚 TAREFA 2.3 - ANÁLISE COM LÉXICOS (NRC EmoLex)")
print("="*70)

print("\n" + "="*70)
print("📂 CARREGANDO DADOS")
print("="*70)

df_test = pd.read_csv('imdb_reviews_test_clean.csv')
print(f"\n✓ Test carregado: {df_test.shape[0]:,} reviews")

label_map = {'pos': 1, 'neg': 0}
df_test['label_num'] = df_test['label'].map(label_map)

print(f"📊 Distribuição: {df_test['label'].value_counts().to_dict()}")

print("\n" + "="*70)
print("📖 CARREGANDO NRC EMOLEX")
print("="*70)

try:
    nrc_path = 'NRC/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt'

    nrc_df = pd.read_csv(nrc_path, sep='\t', names=['word', 'emotion', 'association'])

    print(f"✓ Ficheiro encontrado em: {nrc_path}")
    print(f"✓ NRC EmoLex carregado: {len(nrc_df):,} entradas")

    nrc_sentiment = nrc_df[nrc_df['emotion'].isin(['positive', 'negative'])]

    positive_words = set(nrc_sentiment[
        (nrc_sentiment['emotion'] == 'positive') &
        (nrc_sentiment['association'] == 1)
    ]['word'].str.lower())

    negative_words = set(nrc_sentiment[
        (nrc_sentiment['emotion'] == 'negative') &
        (nrc_sentiment['association'] == 1)
    ]['word'].str.lower())

    print(f"✓ Palavras positivas: {len(positive_words):,}")
    print(f"✓ Palavras negativas: {len(negative_words):,}")

    HAS_NRC = True

except FileNotFoundError:
    print("\n❌ NRC EmoLex não encontrado!")
    print("💡 Download em: https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm")
    HAS_NRC = False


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

    cm = metricas['Confusion Matrix']
    print(f"\n📊 Confusion Matrix:")
    print(f"              Pred NEG  Pred POS")
    print(f"True NEG      {cm[0][0]:>8}  {cm[0][1]:>8}")
    print(f"True POS      {cm[1][0]:>8}  {cm[1][1]:>8}")


# marcadores de negação — lista fechada, inspirada em Das & Chen
NEGATION_WORDS = {
    'not', 'no', 'never', 'neither', 'nobody', 'nothing',
    'nowhere', 'none', "n't", 'cannot', 'cant', "won't",
    "wouldn't", "shouldn't", "couldn't", "doesn't", "don't",
    "didn't", "isn't", "aren't", "wasn't", "weren't", "hardly",
    "seldom", "rarely", "scarcely", "barely"
}

NEGATION_SCOPE = 4  # palavras afetadas após cada negação

def mark_negation(text):
    """
    Prefixo NEG_ nas palavras dentro do scope de negação.
    Exemplo: "not good movie" -> "not NEG_good NEG_movie"
    """
    words = text.lower().split()
    marked_words = []
    scope_remaining = 0

    for word in words:
        word_clean = re.sub(r'[^\w\s]', '', word)

        if word_clean in NEGATION_WORDS or word.endswith("n't"):
            scope_remaining = NEGATION_SCOPE
            marked_words.append(word_clean)
        elif scope_remaining > 0:
            marked_words.append(f"NEG_{word_clean}")
            scope_remaining -= 1
        else:
            marked_words.append(word_clean)

    return ' '.join(marked_words)

def count_negations(text):
    words = text.lower().split()
    count = 0
    for word in words:
        word_clean = re.sub(r'[^\w\s]', '', word)
        if word_clean in NEGATION_WORDS or word.endswith("n't"):
            count += 1
    return count


if HAS_NRC:
    print("\n" + "="*70)
    print("🔹 EXPERIMENTO 1: NRC EmoLex SEM Tratamento de Negação")
    print("="*70)

    def nrc_predict_simple(text):
        words = text.lower().split()
        pos_count = sum(1 for w in words if w in positive_words)
        neg_count = sum(1 for w in words if w in negative_words)
        # empates resolvidos como negativo (conservador)
        if pos_count > neg_count:
            return 1
        else:
            return 0

    print("\n⏳ Processando reviews...")
    start_time = time.time()
    nrc_simple_preds = df_test['text'].apply(nrc_predict_simple)
    nrc_simple_time = time.time() - start_time

    nrc_simple_metrics = calcular_metricas(
        df_test['label_num'],
        nrc_simple_preds,
        'NRC (sem negação)',
        nrc_simple_time
    )

    imprimir_metricas(nrc_simple_metrics)

    print("\n" + "="*70)
    print("🔹 EXPERIMENTO 2: NRC EmoLex COM Tratamento de Negação")
    print("="*70)

    print("\n⏳ Marcando negações...")
    df_test['text_negated'] = df_test['text'].apply(mark_negation)

    print("\n📝 Exemplos de negação marcada:")
    for i in range(min(3, len(df_test))):
        original = df_test.iloc[i]['text'][:100]
        negated = df_test.iloc[i]['text_negated'][:100]
        if 'NEG_' in negated:
            print(f"\nOriginal: {original}...")
            print(f"Negado:   {negated}...")

    def nrc_predict_negation(text_negated):
        words = text_negated.split()
        pos_count = 0
        neg_count = 0

        for word in words:
            if word.startswith('NEG_'):
                # inverte a polaridade da palavra negada
                word_clean = word.replace('NEG_', '')
                if word_clean in positive_words:
                    neg_count += 1
                elif word_clean in negative_words:
                    pos_count += 1
            else:
                if word in positive_words:
                    pos_count += 1
                elif word in negative_words:
                    neg_count += 1

        return 1 if pos_count > neg_count else 0

    print("\n⏳ Processando com negação...")
    start_time = time.time()
    nrc_negation_preds = df_test['text_negated'].apply(nrc_predict_negation)
    nrc_negation_time = time.time() - start_time

    nrc_negation_metrics = calcular_metricas(
        df_test['label_num'],
        nrc_negation_preds,
        'NRC (com negação)',
        nrc_negation_time
    )

    imprimir_metricas(nrc_negation_metrics)

    print("\n" + "="*70)
    print("🔹 EXPERIMENTO 3: NRC EmoLex WEIGHTED com Negação")
    print("="*70)
    print("(Usa ratio pos/neg em vez de apenas contagem)")

    def nrc_predict_weighted(text_negated):
        words = text_negated.split()
        pos_count = 0
        neg_count = 0

        for word in words:
            if word.startswith('NEG_'):
                word_clean = word.replace('NEG_', '')
                if word_clean in positive_words:
                    neg_count += 1
                elif word_clean in negative_words:
                    pos_count += 1
            else:
                if word in positive_words:
                    pos_count += 1
                elif word in negative_words:
                    neg_count += 1

        total = pos_count + neg_count
        if total == 0:
            return 0  # sem palavras com sentimento → negativo por omissão

        pos_ratio = pos_count / total
        return 1 if pos_ratio > 0.5 else 0

    print("\n⏳ Processando weighted...")
    start_time = time.time()
    nrc_weighted_preds = df_test['text_negated'].apply(nrc_predict_weighted)
    nrc_weighted_time = time.time() - start_time

    nrc_weighted_metrics = calcular_metricas(
        df_test['label_num'],
        nrc_weighted_preds,
        'NRC (weighted)',
        nrc_weighted_time
    )

    imprimir_metricas(nrc_weighted_metrics)

    print("\n" + "="*70)
    print("🔍 ANÁLISE DE NEGAÇÕES NO DATASET")
    print("="*70)

    df_test['negation_count'] = df_test['text'].apply(count_negations)

    print(f"\n📊 Estatísticas de negações:")
    print(f"   Média de negações por review: {df_test['negation_count'].mean():.2f}")
    print(f"   Reviews com negações: {(df_test['negation_count'] > 0).sum():,} ({(df_test['negation_count'] > 0).sum() / len(df_test) * 100:.1f}%)")
    print(f"   Máximo de negações em uma review: {df_test['negation_count'].max()}")

    print(f"\n📊 Negações por sentimento:")
    for label in ['pos', 'neg']:
        subset = df_test[df_test['label'] == label]
        avg_neg = subset['negation_count'].mean()
        print(f"   {label.upper()}: {avg_neg:.2f} negações em média")

    print("\n" + "="*70)
    print("📊 COMPARAÇÃO - IMPACTO DA NEGAÇÃO")
    print("="*70)

    all_metrics = [nrc_simple_metrics, nrc_negation_metrics, nrc_weighted_metrics]
    results_df = pd.DataFrame([{
        'Método': m['Modelo'],
        'Accuracy': m['Accuracy'],
        'Precision': m['Precision'],
        'Recall': m['Recall'],
        'F1-Score': m['F1-Score'],
        'Tempo (s)': m['Tempo (s)']
    } for m in all_metrics])

    results_df = results_df.sort_values('F1-Score', ascending=False)

    print("\n" + results_df.to_string(index=False))

    baseline_f1 = nrc_simple_metrics['F1-Score']
    negation_f1 = nrc_negation_metrics['F1-Score']
    weighted_f1 = nrc_weighted_metrics['F1-Score']

    improve_negation = ((negation_f1 - baseline_f1) / baseline_f1) * 100
    improve_weighted = ((weighted_f1 - baseline_f1) / baseline_f1) * 100

    print(f"\n📈 IMPACTO DA NEGAÇÃO:")
    print(f"   Sem negação:    F1 = {baseline_f1:.4f}")
    print(f"   Com negação:    F1 = {negation_f1:.4f} ({improve_negation:+.2f}%)")
    print(f"   Weighted:       F1 = {weighted_f1:.4f} ({improve_weighted:+.2f}%)")

    results_df.to_csv('04_lexicon_results.csv', index=False)
    print(f"\n✓ Resultados salvos: 04_lexicon_results.csv")

    predictions_df = df_test[['text', 'label', 'label_num']].copy()
    predictions_df['nrc_simple'] = nrc_simple_preds
    predictions_df['nrc_negation'] = nrc_negation_preds
    predictions_df['nrc_weighted'] = nrc_weighted_preds
    predictions_df['negation_count'] = df_test['negation_count']

    predictions_df.to_csv('04_lexicon_predictions.csv', index=False)
    print(f"✓ Predições salvas: 04_lexicon_predictions.csv")

    print("\n" + "="*70)
    print("📊 GERANDO VISUALIZAÇÕES")
    print("="*70)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(results_df))
    width = 0.2

    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i*width, results_df[metric], width,
               label=metric, alpha=0.8)

    ax.set_xlabel('Método')
    ax.set_ylabel('Score')
    ax.set_title('Comparação de Métricas - NRC EmoLex', fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df['Método'], rotation=15, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])

    ax = axes[0, 1]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    ax.barh(results_df['Método'], results_df['F1-Score'],
            color=colors, alpha=0.8, edgecolor='black')
    ax.set_xlabel('F1-Score')
    ax.set_title('F1-Score por Método', fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)

    ax = axes[1, 0]
    ax.hist(df_test['negation_count'], bins=20, color='skyblue',
            edgecolor='black', alpha=0.7)
    ax.set_xlabel('Número de Negações')
    ax.set_ylabel('Frequência')
    ax.set_title('Distribuição de Negações por Review', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1, 1]
    best_idx = results_df['F1-Score'].idxmax()
    best_metrics = all_metrics[best_idx]
    cm = best_metrics['Confusion Matrix']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['NEG', 'POS'],
                yticklabels=['NEG', 'POS'],
                ax=ax, cbar=True)
    ax.set_title(f'Confusion Matrix - {best_metrics["Modelo"]}',
                 fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig('04_lexicon_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Gráficos salvos: 04_lexicon_analysis.png")
    plt.close()

print("\n" + "="*70)
print("✅ ANÁLISE COM LÉXICOS CONCLUÍDA!")
print("="*70)

if HAS_NRC:
    best_model = results_df.iloc[0]['Método']
    best_f1 = results_df.iloc[0]['F1-Score']

    print(f"""
📊 RESUMO:
   • Métodos testados: 3 (NRC EmoLex)
   • Reviews testadas: {len(df_test):,}
   • Melhor método: {best_model} (F1={best_f1:.4f})
   • Impacto da negação: {improve_negation:+.2f}%

📁 OUTPUTS:
   ✓ 04_lexicon_results.csv - Tabela de métricas
   ✓ 04_lexicon_predictions.csv - Predições
   ✓ 04_lexicon_analysis.png - Gráficos

💡 INSIGHTS:
   • {(df_test['negation_count'] > 0).sum() / len(df_test) * 100:.1f}% das reviews contêm negações
   • Tratamento de negação {'melhorou' if improve_negation > 0 else 'piorou'} F1-Score em {abs(improve_negation):.2f}%
   • Reviews positivas têm em média {df_test[df_test['label']=='pos']['negation_count'].mean():.2f} negações
   • Reviews negativas têm em média {df_test[df_test['label']=='neg']['negation_count'].mean():.2f} negações
""")
else:
    print("""
⚠️  NRC EmoLex não está disponível!

💡 COMO OBTER:
   1. Visita: https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm
   2. Download: NRC-Emotion-Lexicon-Wordlevel-v0.92.txt
   3. Coloca no mesmo diretório deste script
   4. Executa novamente!
""")

print("="*70)
