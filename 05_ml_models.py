#05_ml_models.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import time
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("🤖 TAREFA 2.4 - MACHINE LEARNING")
print("="*70)

# True para testes rápidos
USE_SAMPLE = False
SAMPLE_SIZE = 5000

print(f"\n⚙️  Modo: {'SAMPLE (' + str(SAMPLE_SIZE) + ')' if USE_SAMPLE else 'DATASET COMPLETO'}")

print("\n" + "="*70)
print("📂 CARREGANDO DADOS")
print("="*70)

df_train = pd.read_csv('imdb_reviews_train_clean.csv')
df_test = pd.read_csv('imdb_reviews_test_clean.csv')

print(f"\n✓ Train: {df_train.shape[0]:,} reviews")
print(f"✓ Test: {df_test.shape[0]:,} reviews")

if USE_SAMPLE:
    df_train = df_train.sample(n=min(SAMPLE_SIZE, len(df_train)), random_state=123)
    df_test = df_test.sample(n=min(SAMPLE_SIZE//2, len(df_test)), random_state=123)
    print(f"\n⚠️  SAMPLE: Train={len(df_train)}, Test={len(df_test)}")

label_map = {'pos': 1, 'neg': 0}
y_train = df_train['label'].map(label_map)
y_test = df_test['label'].map(label_map)


def calcular_metricas(y_true, y_pred, nome_modelo, tempo_treino, tempo_pred):
    return {
        'Modelo': nome_modelo,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='binary'),
        'Recall': recall_score(y_true, y_pred, average='binary'),
        'F1-Score': f1_score(y_true, y_pred, average='binary'),
        'Tempo Treino (s)': tempo_treino,
        'Tempo Pred (s)': tempo_pred,
        'Confusion Matrix': confusion_matrix(y_true, y_pred)
    }

def treinar_avaliar(modelo, X_train, y_train, X_test, y_test, nome):
    print(f"\n⏳ Treinando {nome}...")

    start = time.time()
    modelo.fit(X_train, y_train)
    tempo_treino = time.time() - start

    start = time.time()
    y_pred = modelo.predict(X_test)
    tempo_pred = time.time() - start

    metricas = calcular_metricas(y_test, y_pred, nome, tempo_treino, tempo_pred)

    print(f"✓ {nome}:")
    print(f"   Accuracy: {metricas['Accuracy']:.4f} | F1-Score: {metricas['F1-Score']:.4f} | " +
          f"Tempo: {tempo_treino:.2f}s")

    return metricas, y_pred


print("\n" + "="*70)
print("🔧 FEATURE EXTRACTION")
print("="*70)

features_dict = {}
all_results = []

# --- BoW ---
print("\n📊 1. Bag-of-Words (BoW)")

print("   → Unigrams")
bow_uni = CountVectorizer(max_features=5000, ngram_range=(1, 1))
X_train_bow_uni = bow_uni.fit_transform(df_train['text'])
X_test_bow_uni = bow_uni.transform(df_test['text'])
features_dict['BoW (1-gram)'] = (X_train_bow_uni, X_test_bow_uni)
print(f"     Features: {X_train_bow_uni.shape[1]:,}")

print("   → Bigrams")
bow_bi = CountVectorizer(max_features=5000, ngram_range=(2, 2))
X_train_bow_bi = bow_bi.fit_transform(df_train['text'])
X_test_bow_bi = bow_bi.transform(df_test['text'])
features_dict['BoW (2-gram)'] = (X_train_bow_bi, X_test_bow_bi)
print(f"     Features: {X_train_bow_bi.shape[1]:,}")

print("   → Uni+Bigrams")
bow_12 = CountVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_bow_12 = bow_12.fit_transform(df_train['text'])
X_test_bow_12 = bow_12.transform(df_test['text'])
features_dict['BoW (1-2gram)'] = (X_train_bow_12, X_test_bow_12)
print(f"     Features: {X_train_bow_12.shape[1]:,}")

# --- TF-IDF ---
print("\n📊 2. TF-IDF")

print("   → Unigrams")
tfidf_uni = TfidfVectorizer(max_features=5000, ngram_range=(1, 1))
X_train_tfidf_uni = tfidf_uni.fit_transform(df_train['text'])
X_test_tfidf_uni = tfidf_uni.transform(df_test['text'])
features_dict['TF-IDF (1-gram)'] = (X_train_tfidf_uni, X_test_tfidf_uni)
print(f"     Features: {X_train_tfidf_uni.shape[1]:,}")

print("   → Bigrams")
tfidf_bi = TfidfVectorizer(max_features=5000, ngram_range=(2, 2))
X_train_tfidf_bi = tfidf_bi.fit_transform(df_train['text'])
X_test_tfidf_bi = tfidf_bi.transform(df_test['text'])
features_dict['TF-IDF (2-gram)'] = (X_train_tfidf_bi, X_test_tfidf_bi)
print(f"     Features: {X_train_tfidf_bi.shape[1]:,}")

print("   → Uni+Bigrams")
tfidf_12 = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf_12 = tfidf_12.fit_transform(df_train['text'])
X_test_tfidf_12 = tfidf_12.transform(df_test['text'])
features_dict['TF-IDF (1-2gram)'] = (X_train_tfidf_12, X_test_tfidf_12)
print(f"     Features: {X_train_tfidf_12.shape[1]:,}")

print("   → Trigrams (1-3)")
tfidf_123 = TfidfVectorizer(max_features=5000, ngram_range=(1, 3))
X_train_tfidf_123 = tfidf_123.fit_transform(df_train['text'])
X_test_tfidf_123 = tfidf_123.transform(df_test['text'])
features_dict['TF-IDF (1-3gram)'] = (X_train_tfidf_123, X_test_tfidf_123)
print(f"     Features: {X_train_tfidf_123.shape[1]:,}")

# --- Word2Vec ---
print("\n📊 3. Word2Vec")

try:
    from gensim.models import Word2Vec

    print("   ⏳ Treinando Word2Vec...")

    sentences = [text.lower().split() for text in df_train['text']]

    w2v_model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        epochs=10
    )

    print(f"     Vocabulário: {len(w2v_model.wv):,} palavras")

    def text_to_vec(text, model):
        """média dos word vectors do texto"""
        words = text.lower().split()
        word_vecs = [model.wv[word] for word in words if word in model.wv]
        if len(word_vecs) > 0:
            return np.mean(word_vecs, axis=0)
        else:
            return np.zeros(model.vector_size)

    print("   ⏳ Convertendo textos para vetores...")
    X_train_w2v = np.array([text_to_vec(text, w2v_model)
                            for text in df_train['text']])
    X_test_w2v = np.array([text_to_vec(text, w2v_model)
                           for text in df_test['text']])

    features_dict['Word2Vec'] = (X_train_w2v, X_test_w2v)
    print(f"     Features: {X_train_w2v.shape[1]}")

    HAS_W2V = True

except ImportError:
    print("   ❌ Gensim não instalado!")
    print("   💡 Instala com: pip install gensim")
    HAS_W2V = False

print(f"\n✓ Total de feature sets: {len(features_dict)}")

print("\n" + "="*70)
print("🤖 TREINANDO MODELOS")
print("="*70)

modelos = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=123, n_jobs=-1),
    'Naive Bayes': MultinomialNB(),
    'SVM (LinearSVC)': LinearSVC(max_iter=1000, random_state=123),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=123, n_jobs=-1)
}

for feature_name, (X_train_feat, X_test_feat) in features_dict.items():
    print(f"\n{'='*70}")
    print(f"📊 FEATURES: {feature_name}")
    print(f"{'='*70}")

    for model_name, modelo in modelos.items():
        # NB não aceita valores negativos, por isso não funciona com Word2Vec
        if model_name == 'Naive Bayes' and feature_name == 'Word2Vec':
            print(f"\n⚠️  Skipping {model_name} com {feature_name} (incompatível)")
            continue

        nome_completo = f"{model_name} + {feature_name}"

        metricas, y_pred = treinar_avaliar(
            modelo, X_train_feat, y_train, X_test_feat, y_test, nome_completo
        )

        all_results.append(metricas)

print("\n" + "="*70)
print("📊 COMPARAÇÃO DE RESULTADOS")
print("="*70)

results_df = pd.DataFrame([{
    'Modelo': r['Modelo'],
    'Accuracy': r['Accuracy'],
    'Precision': r['Precision'],
    'Recall': r['Recall'],
    'F1-Score': r['F1-Score'],
    'Tempo Treino (s)': r['Tempo Treino (s)'],
    'Tempo Pred (s)': r['Tempo Pred (s)']
} for r in all_results])

results_df = results_df.sort_values('F1-Score', ascending=False)

print("\n🏆 TOP 10 MODELOS:")
print(results_df.head(10).to_string(index=False))

results_df.to_csv('05_ml_results.csv', index=False)
print(f"\n✓ Resultados salvos: 05_ml_results.csv")

# guardar erros do melhor modelo em ficheiro txt
best_result = max(all_results, key=lambda r: r['F1-Score'])
best_model_name = best_result['Modelo']
best_feature = best_model_name.split(' + ')[1] if ' + ' in best_model_name else None

if best_feature and best_feature in [k for k in features_dict]:
    X_train_best, X_test_best = features_dict[best_feature]
    algo_name = best_model_name.split(' + ')[0]
    best_clf = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=123, n_jobs=-1),
        'Naive Bayes': MultinomialNB(),
        'SVM (LinearSVC)': LinearSVC(max_iter=1000, random_state=123),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=123, n_jobs=-1)
    }[algo_name]
    best_clf.fit(X_train_best, y_train)
    y_pred_best = best_clf.predict(X_test_best)

    errors = df_test.copy().reset_index(drop=True)
    errors['y_true'] = y_test.values
    errors['y_pred'] = y_pred_best
    errors['correct'] = errors['y_true'] == errors['y_pred']
    errors_df = errors[~errors['correct']][['text', 'label', 'y_pred']].copy()
    errors_df['pred_label'] = errors_df['y_pred'].map({1: 'pos', 0: 'neg'})

    with open('05_erros_melhor_modelo.txt', 'w', encoding='utf-8') as f:
        f.write(f"ERROS DO MELHOR MODELO: {best_model_name}\n")
        f.write(f"Total de erros: {len(errors_df)}\n")
        f.write("="*80 + "\n\n")
        for i, (_, row) in enumerate(errors_df.iterrows(), 1):
            f.write(f"[{i}] True: {row['label']}  |  Pred: {row['pred_label']}\n")
            f.write(f"{row['text'][:300]}\n")
            f.write("-"*80 + "\n")

    print(f"✓ Erros guardados: 05_erros_melhor_modelo.txt ({len(errors_df)} erros)")

best = results_df.iloc[0]
print(f"\n🥇 MELHOR MODELO:")
print(f"   {best['Modelo']}")
print(f"   F1-Score: {best['F1-Score']:.4f}")
print(f"   Accuracy: {best['Accuracy']:.4f}")
print(f"   Tempo Treino: {best['Tempo Treino (s)']:.2f}s")

print("\n" + "="*70)
print("📊 ANÁLISE POR ALGORITMO")
print("="*70)

results_df['Algoritmo'] = results_df['Modelo'].apply(lambda x: x.split(' + ')[0])
results_df['Features'] = results_df['Modelo'].apply(lambda x: x.split(' + ')[1] if ' + ' in x else 'N/A')

print("\n📈 F1-Score médio por algoritmo:")
algo_stats = results_df.groupby('Algoritmo')['F1-Score'].agg(['mean', 'std', 'max'])
algo_stats = algo_stats.sort_values('mean', ascending=False)
print(algo_stats)

print("\n📈 F1-Score médio por feature:")
feat_stats = results_df.groupby('Features')['F1-Score'].agg(['mean', 'std', 'max'])
feat_stats = feat_stats.sort_values('mean', ascending=False)
print(feat_stats)

print("\n" + "="*70)
print("📊 GERANDO VISUALIZAÇÕES")
print("="*70)

fig = plt.figure(figsize=(18, 12))

ax1 = plt.subplot(3, 3, 1)
top15 = results_df.head(15)
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top15)))
ax1.barh(range(len(top15)), top15['F1-Score'], color=colors, alpha=0.8)
ax1.set_yticks(range(len(top15)))
ax1.set_yticklabels([m[:40] + '...' if len(m) > 40 else m for m in top15['Modelo']],
                     fontsize=8)
ax1.set_xlabel('F1-Score')
ax1.set_title('Top 15 Modelos', fontweight='bold')
ax1.set_xlim([0, 1])
ax1.grid(axis='x', alpha=0.3)
ax1.invert_yaxis()

ax2 = plt.subplot(3, 3, 2)
top5 = results_df.head(5)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(top5))
width = 0.2

for i, metric in enumerate(metrics):
    ax2.bar(x + i*width, top5[metric], width, label=metric, alpha=0.8)

ax2.set_xlabel('Modelo')
ax2.set_ylabel('Score')
ax2.set_title('Top 5 - Comparação de Métricas', fontweight='bold')
ax2.set_xticks(x + width * 1.5)
ax2.set_xticklabels([f"#{i+1}" for i in range(len(top5))])
ax2.legend(fontsize=8)
ax2.grid(axis='y', alpha=0.3)
ax2.set_ylim([0, 1])

ax3 = plt.subplot(3, 3, 3)
algo_f1 = results_df.groupby('Algoritmo')['F1-Score'].mean().sort_values(ascending=False)
ax3.bar(range(len(algo_f1)), algo_f1.values,
        color='coral', alpha=0.8, edgecolor='black')
ax3.set_xticks(range(len(algo_f1)))
ax3.set_xticklabels(algo_f1.index, rotation=45, ha='right', fontsize=9)
ax3.set_ylabel('F1-Score Médio')
ax3.set_title('Desempenho por Algoritmo', fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
ax3.set_ylim([0, 1])

ax4 = plt.subplot(3, 3, 4)
feat_f1 = results_df.groupby('Features')['F1-Score'].mean().sort_values(ascending=False)
colors_feat = plt.cm.Set3(np.linspace(0, 1, len(feat_f1)))
ax4.barh(range(len(feat_f1)), feat_f1.values, color=colors_feat, alpha=0.8)
ax4.set_yticks(range(len(feat_f1)))
ax4.set_yticklabels(feat_f1.index, fontsize=9)
ax4.set_xlabel('F1-Score Médio')
ax4.set_title('Desempenho por Feature', fontweight='bold')
ax4.grid(axis='x', alpha=0.3)
ax4.set_xlim([0, 1])
ax4.invert_yaxis()

ax5 = plt.subplot(3, 3, 5)
scatter = ax5.scatter(results_df['Tempo Treino (s)'],
                     results_df['F1-Score'],
                     c=results_df['F1-Score'],
                     cmap='RdYlGn',
                     alpha=0.6,
                     s=100)
ax5.set_xlabel('Tempo de Treino (s)')
ax5.set_ylabel('F1-Score')
ax5.set_title('Trade-off: Tempo vs Performance', fontweight='bold')
ax5.grid(alpha=0.3)
plt.colorbar(scatter, ax=ax5, label='F1-Score')

ax6 = plt.subplot(3, 3, 6)
algo_data = [results_df[results_df['Algoritmo'] == algo]['F1-Score'].values
             for algo in results_df['Algoritmo'].unique()]
bp = ax6.boxplot(algo_data, labels=results_df['Algoritmo'].unique(),
                 patch_artist=True)
for patch, color in zip(bp['boxes'], plt.cm.Set2.colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax6.set_ylabel('F1-Score')
ax6.set_title('Distribuição F1-Score por Algoritmo', fontweight='bold')
ax6.grid(axis='y', alpha=0.3)
plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

ax7 = plt.subplot(3, 3, 7)
pivot = results_df.pivot_table(
    values='F1-Score',
    index='Algoritmo',
    columns='Features',
    aggfunc='mean'
)
sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGnBu', ax=ax7,
            cbar_kws={'label': 'F1-Score'})
ax7.set_title('Heatmap: Algoritmo × Features', fontweight='bold')
plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)
plt.setp(ax7.yaxis.get_majorticklabels(), fontsize=9)

ax8 = plt.subplot(3, 3, 8)
best_idx = results_df['F1-Score'].idxmax()
best_cm = all_results[best_idx]['Confusion Matrix']
sns.heatmap(best_cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['NEG', 'POS'],
            yticklabels=['NEG', 'POS'],
            ax=ax8, cbar=True)
ax8.set_title(f'CM: {all_results[best_idx]["Modelo"][:30]}...',
              fontweight='bold', fontsize=10)
ax8.set_ylabel('True Label')
ax8.set_xlabel('Predicted Label')

ax9 = plt.subplot(3, 3, 9)
tempo_total = results_df.groupby('Algoritmo').agg({
    'Tempo Treino (s)': 'sum',
    'Tempo Pred (s)': 'sum'
})
tempo_total.plot(kind='bar', stacked=True, ax=ax9,
                color=['#3498db', '#e74c3c'], alpha=0.8)
ax9.set_ylabel('Tempo Total (s)')
ax9.set_title('Tempo Total: Treino + Predição', fontweight='bold')
ax9.legend(['Treino', 'Predição'], fontsize=8)
ax9.grid(axis='y', alpha=0.3)
plt.setp(ax9.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('05_ml_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Visualizações salvas: 05_ml_comparison.png")
plt.close()

print("\n" + "="*70)
print("✅ MACHINE LEARNING CONCLUÍDO!")
print("="*70)

print(f"""
📊 RESUMO:
   • Total de experimentos: {len(results_df)}
   • Algoritmos testados: {len(results_df['Algoritmo'].unique())}
   • Feature sets testados: {len(results_df['Features'].unique())}
   • Reviews testadas: {len(df_test):,}

🏆 MELHOR MODELO:
   • {best['Modelo']}
   • F1-Score: {best['F1-Score']:.4f}
   • Accuracy: {best['Accuracy']:.4f}
   • Precision: {best['Precision']:.4f}
   • Recall: {best['Recall']:.4f}

📈 INSIGHTS:
   • Melhor algoritmo (média): {algo_stats.index[0]} (F1={algo_stats.iloc[0]['mean']:.4f})
   • Melhor feature (média): {feat_stats.index[0]} (F1={feat_stats.iloc[0]['mean']:.4f})
   • Fastest: {results_df.loc[results_df['Tempo Treino (s)'].idxmin(), 'Modelo']}

📁 OUTPUTS:
   ✓ 05_ml_results.csv - Resultados completos
   ✓ 05_ml_comparison.png - Visualizações
""")

print("="*70)
