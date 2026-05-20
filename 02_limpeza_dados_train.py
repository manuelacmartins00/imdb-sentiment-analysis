#02_limpeza_dados_train.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

print("\n" + "="*70)
print("🧹 LIMPEZA E PRÉ-PROCESSAMENTO DOS DADOS")
print("="*70)

print("\n📁 Carregando dados originais...")
df = pd.read_csv('imdb_reviews_train.csv')
print(f"✓ Dataset original: {df.shape[0]} linhas x {df.shape[1]} colunas")

df_original = df.copy()

print("\n" + "="*70)
print("✂️ PASSO 1: TRUNCAR REVIEWS LONGAS")
print("="*70)

MAX_TOKENS = 512
longas_antes = (df['nr_tokens'] > MAX_TOKENS).sum()
print(f"\n📊 Reviews com > {MAX_TOKENS} tokens: {longas_antes}")

def truncar_texto(text, max_tokens=MAX_TOKENS):
    words = text.split()
    if len(words) > max_tokens:
        return ' '.join(words[:max_tokens])
    return text

if longas_antes > 0:
    print(f"⏳ Truncando...")
    df['text'] = df['text'].apply(lambda x: truncar_texto(x, MAX_TOKENS))
    df['nr_tokens'] = df['text'].apply(lambda x: len(x.split()))
    longas_depois = (df['nr_tokens'] > MAX_TOKENS).sum()
    print(f"✓ Reviews truncadas: {longas_antes}")
    print(f"✓ Reviews > {MAX_TOKENS} restantes: {longas_depois}")
else:
    print("✓ Nenhuma review para truncar")

print("\n" + "="*70)
print("🧼 PASSO 2: LIMPEZA DE TEXTO")
print("="*70)

def limpar_texto_basico(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # URLs
    text = re.sub(r'<.*?>', '', text)  # HTML
    text = re.sub(r'\s+', ' ', text)  # espaços
    return text.strip()

print(f"⏳ Limpando texto...")
df['text'] = df['text'].apply(limpar_texto_basico)
df['nr_tokens'] = df['text'].apply(lambda x: len(x.split()))

vazias = (df['text'].str.strip() == '').sum()
if vazias > 0:
    df = df[df['text'].str.strip() != ''].reset_index(drop=True)
    print(f"✓ Removidas {vazias} reviews vazias")

print(f"✓ Limpeza concluída")

print("\n" + "="*70)
print("🔄 PASSO 3: REMOVER DUPLICADOS (UMA ÚNICA VEZ)")
print("="*70)

duplicados_antes = df.duplicated(subset=['text']).sum()
print(f"\n📊 Duplicados encontrados: {duplicados_antes}")

if duplicados_antes > 0:
    dup_examples = df[df.duplicated(subset=['text'], keep=False)].head(2)
    if len(dup_examples) >= 2:
        print(f"\n📄 Exemplo de duplicado:")
        print(f"   Review 1: {dup_examples.iloc[0]['text'][:100]}...")
        print(f"   Review 2: {dup_examples.iloc[1]['text'][:100]}...")

    print(f"\n⏳ Removendo duplicados (mantendo primeira ocorrência)...")
    tamanho_antes = len(df)
    df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
    tamanho_depois = len(df)

    print(f"✓ Reviews removidas: {tamanho_antes - tamanho_depois}")
    print(f"✓ Dataset limpo: {tamanho_depois} linhas")

    # pode haver novos duplicados criados pela limpeza de texto
    duplicados_pos_limpeza = df.duplicated(subset=['text']).sum()
    if duplicados_pos_limpeza > 0:
        print(f"\n⚠️  {duplicados_pos_limpeza} novos duplicados criados pela limpeza de texto")
        df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
        print(f"✓ Removidos. Dataset: {len(df)} linhas")
else:
    print("✓ Nenhum duplicado encontrado")

duplicados_final = df.duplicated(subset=['text']).sum()
print(f"\n✅ Verificação final: {duplicados_final} duplicados")

print("\n" + "="*70)
print("📊 RESUMO DA LIMPEZA")
print("="*70)

print(f"\n{'MÉTRICA':<30} {'ANTES':>10} {'DEPOIS':>10}")
print(f"{'-'*50}")
print(f"{'Total de reviews':<30} {len(df_original):>10} {len(df):>10}")
print(f"{'Duplicados':<30} {df_original.duplicated(subset=['text']).sum():>10} {duplicados_final:>10}")
print(f"{'Reviews > 512 tokens':<30} {(df_original['nr_tokens'] > MAX_TOKENS).sum():>10} {(df['nr_tokens'] > MAX_TOKENS).sum():>10}")
print(f"{'Média de tokens':<30} {df_original['nr_tokens'].mean():>10.1f} {df['nr_tokens'].mean():>10.1f}")
print(f"{'Mediana de tokens':<30} {df_original['nr_tokens'].median():>10.1f} {df['nr_tokens'].median():>10.1f}")
print(f"{'Max tokens':<30} {df_original['nr_tokens'].max():>10} {df['nr_tokens'].max():>10}")

print(f"\n⚖️ Distribuição de classes:")
for label in ['pos', 'neg']:
    count = (df['label'] == label).sum()
    pct = count / len(df) * 100
    print(f"   {label.upper()}: {count:,} ({pct:.2f}%)")

pos_pct = (df['label'] == 'pos').sum() / len(df) * 100
neg_pct = (df['label'] == 'neg').sum() / len(df) * 100
balanceado = abs(pos_pct - neg_pct) < 5
print(f"   {'✓ BALANCEADO' if balanceado else '⚠️ DESBALANCEADO'}")

print("\n" + "="*70)
print("📊 GERANDO VISUALIZAÇÃO")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df_original['nr_tokens'], bins=50, alpha=0.7, color='#e74c3c',
             edgecolor='black', label='ANTES')
axes[0].hist(df['nr_tokens'], bins=50, alpha=0.7, color='#2ecc71',
             edgecolor='black', label='DEPOIS')
axes[0].axvline(MAX_TOKENS, color='red', linestyle='--', linewidth=2,
                label=f'Limite ({MAX_TOKENS})')
axes[0].set_title('Distribuição de Tokens', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Número de Tokens')
axes[0].set_ylabel('Frequência')
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

dist = df['label'].value_counts()
colors = ['#2ecc71', '#e74c3c']
dist.plot(kind='bar', ax=axes[1], color=colors, edgecolor='black')
axes[1].set_title('Distribuição de Classes (LIMPO)', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Classe')
axes[1].set_ylabel('Número de Reviews')
axes[1].set_xticklabels(['NEG', 'POS'], rotation=0)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('02_limpeza_comparacao.png', dpi=300, bbox_inches='tight')
print(f"✓ Gráfico salvo: 02_limpeza_comparacao.png")
plt.close()

print("\n" + "="*70)
print("💾 SALVANDO DATASET LIMPO")
print("="*70)

df.to_csv('imdb_reviews_train_clean.csv', index=False)
print(f"\n✓ Salvo: imdb_reviews_train_clean.csv")
print(f"  Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")

print("\n" + "="*70)
if duplicados_final == 0:
    print("✅ LIMPEZA CONCLUÍDA - DATASET 100% LIMPO!")
else:
    print(f"⚠️ ATENÇÃO: {duplicados_final} duplicados restantes!")
print("="*70)

print(f"""
📊 DATASET FINAL:
   • {len(df):,} reviews únicas
   • {duplicados_final} duplicados
   • Tokens médios: {df['nr_tokens'].mean():.0f}
   • Tokens máx: {df['nr_tokens'].max()}
   • Balanceado: {'Sim ✓' if balanceado else 'Não ⚠️'}

🎯 Próximo passo: Baselines!
""")
