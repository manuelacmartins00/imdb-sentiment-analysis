#01_exploracao_dados.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("\n" + "="*60)
print("📁 CARREGANDO DADOS...")
print("="*60)

df = pd.read_csv('imdb_reviews_train.csv')  # muda o caminho se precisar

print(f"\n✓ Dataset carregado com sucesso!")
print(f"  Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")

print("\n" + "="*60)
print("📊 INFORMAÇÃO GERAL")
print("="*60)

print("\n🔍 Primeiras 5 linhas:")
print(df.head())

print("\n📋 Informação das colunas:")
print(df.info())

print("\n📈 Estatísticas descritivas:")
print(df.describe())

print("\n🔎 Valores em falta:")
print(df.isnull().sum())

print("\n" + "="*60)
print("⚖️ DISTRIBUIÇÃO DE CLASSES")
print("="*60)

distribuicao = df['label'].value_counts()
print(f"\n{distribuicao}")

percentagens = df['label'].value_counts(normalize=True) * 100
print(f"\nPercentagens:")
for label, pct in percentagens.items():
    print(f"  {label}: {pct:.2f}%")

if abs(percentagens['pos'] - percentagens['neg']) < 5:
    print("\n✓ Dataset BALANCEADO")
else:
    print("\n⚠️ Dataset DESBALANCEADO")

plt.figure(figsize=(10, 6))
colors = ['#2ecc71', '#e74c3c']
distribuicao.plot(kind='bar', color=colors, edgecolor='black')
plt.title('Distribuição de Classes', fontsize=16, fontweight='bold')
plt.xlabel('Classe', fontsize=12)
plt.ylabel('Número de Reviews', fontsize=12)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('01_distribuicao_classes.png', dpi=300, bbox_inches='tight')
print("\n📊 Gráfico salvo: 01_distribuicao_classes.png")
plt.close()

print("\n" + "="*60)
print("📝 ANÁLISE DE COMPRIMENTO (TOKENS)")
print("="*60)

print("\n📊 Estatísticas de nr_tokens:")
print(df['nr_tokens'].describe())

print(f"\n📏 Tamanhos:")
print(f"  Mínimo: {df['nr_tokens'].min()} tokens")
print(f"  Máximo: {df['nr_tokens'].max()} tokens")
print(f"  Média: {df['nr_tokens'].mean():.2f} tokens")
print(f"  Mediana: {df['nr_tokens'].median():.0f} tokens")

print("\n📊 Tokens por classe:")
for label in ['pos', 'neg']:
    subset = df[df['label'] == label]['nr_tokens']
    print(f"  {label.upper()}:")
    print(f"    Média: {subset.mean():.2f}")
    print(f"    Mediana: {subset.median():.0f}")
    print(f"    Desvio padrão: {subset.std():.2f}")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].hist(df['nr_tokens'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Distribuição de Tokens (Geral)', fontweight='bold')
axes[0, 0].set_xlabel('Número de Tokens')
axes[0, 0].set_ylabel('Frequência')
axes[0, 0].grid(axis='y', alpha=0.3)

for label, color in [('pos', '#2ecc71'), ('neg', '#e74c3c')]:
    subset = df[df['label'] == label]['nr_tokens']
    axes[0, 1].hist(subset, bins=50, alpha=0.6, label=label, color=color, edgecolor='black')
axes[0, 1].set_title('Distribuição de Tokens por Classe', fontweight='bold')
axes[0, 1].set_xlabel('Número de Tokens')
axes[0, 1].set_ylabel('Frequência')
axes[0, 1].legend()
axes[0, 1].grid(axis='y', alpha=0.3)

df.boxplot(column='nr_tokens', by='label', ax=axes[1, 0],
           patch_artist=True, grid=False)
axes[1, 0].set_title('Boxplot de Tokens por Classe', fontweight='bold')
axes[1, 0].set_xlabel('Classe')
axes[1, 0].set_ylabel('Número de Tokens')
plt.sca(axes[1, 0])
plt.xticks([1, 2], ['neg', 'pos'])

parts = axes[1, 1].violinplot([df[df['label']=='neg']['nr_tokens'],
                                df[df['label']=='pos']['nr_tokens']],
                               positions=[1, 2], showmeans=True, showmedians=True)
axes[1, 1].set_title('Violin Plot de Tokens por Classe', fontweight='bold')
axes[1, 1].set_xlabel('Classe')
axes[1, 1].set_ylabel('Número de Tokens')
axes[1, 1].set_xticks([1, 2])
axes[1, 1].set_xticklabels(['neg', 'pos'])
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('02_analise_tokens.png', dpi=300, bbox_inches='tight')
print("\n📊 Gráfico salvo: 02_analise_tokens.png")
plt.close()

print("\n" + "="*60)
print("💬 ANÁLISE DE TEXTO")
print("="*60)

df['text_length'] = df['text'].str.len()
print(f"\n📏 Comprimento de caracteres:")
print(f"  Média: {df['text_length'].mean():.2f}")
print(f"  Mínimo: {df['text_length'].min()}")
print(f"  Máximo: {df['text_length'].max()}")

# sample de 1000 para não demorar muito
print("\n🔤 Analisando palavras mais comuns (sample)...")
sample_texts = df.sample(min(1000, len(df)), random_state=123)['text']
all_words = []
for text in sample_texts:
    words = re.findall(r'\b[a-z]+\b', text.lower())
    all_words.extend(words)

word_freq = Counter(all_words)
print("\n🔝 Top 20 palavras mais frequentes:")
for word, count in word_freq.most_common(20):
    print(f"  {word}: {count}")

print("\n" + "="*60)
print("📄 EXEMPLOS DE REVIEWS")
print("="*60)

print("\n✅ EXEMPLO POSITIVO:")
pos_sample = df[df['label']=='pos'].sample(1, random_state=123).iloc[0]
print(f"Tokens: {pos_sample['nr_tokens']}")
print(f"Texto: {pos_sample['text'][:300]}...")

print("\n❌ EXEMPLO NEGATIVO:")
neg_sample = df[df['label']=='neg'].sample(1, random_state=123).iloc[0]
print(f"Tokens: {neg_sample['nr_tokens']}")
print(f"Texto: {neg_sample['text'][:300]}...")

print("\n" + "="*60)
print("✅ VERIFICAÇÃO DE QUALIDADE")
print("="*60)

duplicados = df.duplicated(subset=['text']).sum()
print(f"\n🔄 Reviews duplicadas: {duplicados}")

reviews_curtas = (df['nr_tokens'] < 10).sum()
print(f"📏 Reviews com < 10 tokens: {reviews_curtas}")

reviews_longas = (df['nr_tokens'] > 500).sum()
print(f"📏 Reviews com > 500 tokens: {reviews_longas}")

print("\n" + "="*60)
print("📋 RESUMO FINAL")
print("="*60)

print(f"""
✓ Total de reviews: {len(df)}
✓ Classes: {df['label'].nunique()} (pos, neg)
✓ Balanceamento: {'OK' if abs(percentagens['pos'] - percentagens['neg']) < 5 else 'DESBALANCEADO'}
✓ Tokens médios: {df['nr_tokens'].mean():.0f}
✓ Dados em falta: {df.isnull().sum().sum()}
✓ Duplicados: {duplicados}

🎯 Próximo passo: Implementar baselines (TextBlob, VADER, etc.)
""")

print("\n" + "="*60)
print("✅ EXPLORAÇÃO COMPLETA!")
print("="*60)
