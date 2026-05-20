#06_transformers.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import torch
from torch.utils.data import Dataset, DataLoader
import time
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("🤖 TAREFA 2.5 - TRANSFORMERS (BERT & DistilBERT)")
print("="*70)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️  Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# ATENÇÃO: transformers são pesados — ajusta conforme a GPU disponível
USE_SAMPLE = True
SAMPLE_SIZE = 3000
BATCH_SIZE = 4
MAX_LENGTH = 128
EPOCHS = 2
LEARNING_RATE = 2e-5

print(f"""
⚙️  CONFIGURAÇÃO:
   • Sample: {USE_SAMPLE}
   • Max Length: {MAX_LENGTH} tokens
   • Batch Size: {BATCH_SIZE}
   • Epochs: {EPOCHS}
   • Learning Rate: {LEARNING_RATE}
""")

print("\n" + "="*70)
print("📂 CARREGANDO DADOS")
print("="*70)

df_train = pd.read_csv('imdb_reviews_train_clean.csv')
df_test = pd.read_csv('imdb_reviews_test_clean.csv')

print(f"\n✓ Train original: {df_train.shape[0]:,} reviews")
print(f"✓ Test original: {df_test.shape[0]:,} reviews")

if USE_SAMPLE:
    df_train = df_train.sample(n=min(SAMPLE_SIZE, len(df_train)), random_state=123)
    df_test = df_test.sample(n=min(SAMPLE_SIZE//4, len(df_test)), random_state=123)
    print(f"\n⚠️  USANDO SAMPLE: Train={len(df_train)}, Test={len(df_test)}")

label_map = {'pos': 1, 'neg': 0}
df_train['label_num'] = df_train['label'].map(label_map)
df_test['label_num'] = df_test['label'].map(label_map)


class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def train_epoch(model, data_loader, optimizer, device):
    model.train()
    losses = []
    correct_predictions = 0

    for batch in data_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        logits = outputs.logits

        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)

        losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses)

def eval_model(model, data_loader, device):
    model.eval()
    predictions = []
    real_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            _, preds = torch.max(outputs.logits, dim=1)

            predictions.extend(preds.cpu().numpy())
            real_labels.extend(labels.cpu().numpy())

    return np.array(predictions), np.array(real_labels)

def calcular_metricas(y_true, y_pred, nome_modelo, tempo):
    return {
        'Modelo': nome_modelo,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='binary'),
        'Recall': recall_score(y_true, y_pred, average='binary'),
        'F1-Score': f1_score(y_true, y_pred, average='binary'),
        'Tempo (s)': tempo,
        'Confusion Matrix': confusion_matrix(y_true, y_pred)
    }


all_results = []

try:
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                             get_linear_schedule_with_warmup)
    from torch.optim import AdamW

    print("\n" + "="*70)
    print("🤖 MODELO 1: BERT-base-uncased")
    print("="*70)

    print("\n⏳ Carregando BERT...")
    bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        'bert-base-uncased',
        num_labels=2
    ).to(device)

    print("✓ BERT carregado!")
    print(f"   Parâmetros: {sum(p.numel() for p in bert_model.parameters()):,}")

    print("\n⏳ Preparando dados BERT...")
    train_dataset_bert = IMDBDataset(
        df_train['text'].values,
        df_train['label_num'].values,
        bert_tokenizer,
        MAX_LENGTH
    )

    test_dataset_bert = IMDBDataset(
        df_test['text'].values,
        df_test['label_num'].values,
        bert_tokenizer,
        MAX_LENGTH
    )

    train_loader_bert = DataLoader(train_dataset_bert, batch_size=BATCH_SIZE, shuffle=True)
    test_loader_bert = DataLoader(test_dataset_bert, batch_size=BATCH_SIZE)

    print(f"✓ Batches: Train={len(train_loader_bert)}, Test={len(test_loader_bert)}")

    optimizer_bert = AdamW(bert_model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader_bert) * EPOCHS
    scheduler_bert = get_linear_schedule_with_warmup(
        optimizer_bert,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    print(f"\n⏳ Treinando BERT ({EPOCHS} epochs)...")
    start_time = time.time()

    for epoch in range(EPOCHS):
        print(f"\n📊 Epoch {epoch + 1}/{EPOCHS}")
        train_acc, train_loss = train_epoch(bert_model, train_loader_bert, optimizer_bert, device)
        print(f"   Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        scheduler_bert.step()

    bert_train_time = time.time() - start_time
    print(f"\n✓ BERT treinado em {bert_train_time:.2f}s ({bert_train_time/60:.2f} min)")

    print("\n⏳ Avaliando BERT...")
    start_time = time.time()
    bert_preds, bert_labels = eval_model(bert_model, test_loader_bert, device)
    bert_eval_time = time.time() - start_time

    bert_metrics = calcular_metricas(
        bert_labels, bert_preds,
        'BERT-base-uncased',
        bert_train_time + bert_eval_time
    )

    print(f"\n{'='*50}")
    print("📊 RESULTADOS BERT:")
    print(f"{'='*50}")
    print(f"Accuracy:  {bert_metrics['Accuracy']:.4f}")
    print(f"Precision: {bert_metrics['Precision']:.4f}")
    print(f"Recall:    {bert_metrics['Recall']:.4f}")
    print(f"F1-Score:  {bert_metrics['F1-Score']:.4f}")

    all_results.append(bert_metrics)

    bert_model.save_pretrained('./bert_imdb_model')
    bert_tokenizer.save_pretrained('./bert_imdb_model')
    print("\n✓ Modelo BERT salvo em: ./bert_imdb_model/")

    HAS_BERT = True

except Exception as e:
    print(f"\n❌ Erro ao treinar BERT: {e}")
    print("💡 Certifica-te que tens: pip install transformers torch")
    HAS_BERT = False

try:
    print("\n" + "="*70)
    print("🤖 MODELO 2: DistilBERT-base-uncased")
    print("="*70)
    print("(Versão compactada do BERT - 40% menor, 60% mais rápido)")

    print("\n⏳ Carregando DistilBERT...")
    distilbert_tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    distilbert_model = AutoModelForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=2
    ).to(device)

    print("✓ DistilBERT carregado!")
    print(f"   Parâmetros: {sum(p.numel() for p in distilbert_model.parameters()):,}")

    print("\n⏳ Preparando dados DistilBERT...")
    train_dataset_distil = IMDBDataset(
        df_train['text'].values,
        df_train['label_num'].values,
        distilbert_tokenizer,
        MAX_LENGTH
    )

    test_dataset_distil = IMDBDataset(
        df_test['text'].values,
        df_test['label_num'].values,
        distilbert_tokenizer,
        MAX_LENGTH
    )

    train_loader_distil = DataLoader(train_dataset_distil, batch_size=BATCH_SIZE, shuffle=True)
    test_loader_distil = DataLoader(test_dataset_distil, batch_size=BATCH_SIZE)

    optimizer_distil = AdamW(distilbert_model.parameters(), lr=LEARNING_RATE)
    scheduler_distil = get_linear_schedule_with_warmup(
        optimizer_distil,
        num_warmup_steps=0,
        num_training_steps=len(train_loader_distil) * EPOCHS
    )

    print(f"\n⏳ Treinando DistilBERT ({EPOCHS} epochs)...")
    start_time = time.time()

    for epoch in range(EPOCHS):
        print(f"\n📊 Epoch {epoch + 1}/{EPOCHS}")
        train_acc, train_loss = train_epoch(distilbert_model, train_loader_distil,
                                           optimizer_distil, device)
        print(f"   Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        scheduler_distil.step()

    distil_train_time = time.time() - start_time
    print(f"\n✓ DistilBERT treinado em {distil_train_time:.2f}s ({distil_train_time/60:.2f} min)")

    print("\n⏳ Avaliando DistilBERT...")
    start_time = time.time()
    distil_preds, distil_labels = eval_model(distilbert_model, test_loader_distil, device)
    distil_eval_time = time.time() - start_time

    distil_metrics = calcular_metricas(
        distil_labels, distil_preds,
        'DistilBERT-base-uncased',
        distil_train_time + distil_eval_time
    )

    print(f"\n{'='*50}")
    print("📊 RESULTADOS DistilBERT:")
    print(f"{'='*50}")
    print(f"Accuracy:  {distil_metrics['Accuracy']:.4f}")
    print(f"Precision: {distil_metrics['Precision']:.4f}")
    print(f"Recall:    {distil_metrics['Recall']:.4f}")
    print(f"F1-Score:  {distil_metrics['F1-Score']:.4f}")

    all_results.append(distil_metrics)

    distilbert_model.save_pretrained('./distilbert_imdb_model')
    distilbert_tokenizer.save_pretrained('./distilbert_imdb_model')
    print("\n✓ Modelo DistilBERT salvo em: ./distilbert_imdb_model/")

    HAS_DISTILBERT = True

except Exception as e:
    print(f"\n❌ Erro ao treinar DistilBERT: {e}")
    HAS_DISTILBERT = False

if all_results:
    print("\n" + "="*70)
    print("📊 COMPARAÇÃO: BERT vs DistilBERT")
    print("="*70)

    results_df = pd.DataFrame([{
        'Modelo': r['Modelo'],
        'Accuracy': r['Accuracy'],
        'Precision': r['Precision'],
        'Recall': r['Recall'],
        'F1-Score': r['F1-Score'],
        'Tempo (s)': r['Tempo (s)']
    } for r in all_results])

    print("\n" + results_df.to_string(index=False))

    if len(all_results) == 2:
        speedup = bert_metrics['Tempo (s)'] / distil_metrics['Tempo (s)']
        f1_diff = distil_metrics['F1-Score'] - bert_metrics['F1-Score']

        print(f"\n⚡ SPEEDUP DistilBERT: {speedup:.2f}x mais rápido que BERT")
        print(f"📊 F1-Score: DistilBERT {'>' if f1_diff > 0 else '<'} BERT " +
              f"({abs(f1_diff):.4f} de diferença)")

    results_df.to_csv('06_transformer_results.csv', index=False)
    print(f"\n✓ Resultados salvos: 06_transformer_results.csv")

    print("\n" + "="*70)
    print("📊 GERANDO VISUALIZAÇÕES")
    print("="*70)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(results_df))
    width = 0.2

    for i, metric in enumerate(metrics):
        ax.bar(x + i*width, results_df[metric], width,
               label=metric, alpha=0.8)

    ax.set_ylabel('Score')
    ax.set_title('Comparação de Métricas', fontweight='bold', fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df['Modelo'])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])

    ax = axes[0, 1]
    colors = ['#3498db', '#e74c3c']
    ax.barh(results_df['Modelo'], results_df['F1-Score'],
            color=colors[:len(results_df)], alpha=0.8, edgecolor='black')
    ax.set_xlabel('F1-Score')
    ax.set_title('F1-Score Comparison', fontweight='bold', fontsize=14)
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)

    ax = axes[1, 0]
    ax.bar(results_df['Modelo'], results_df['Tempo (s)'],
           color='coral', alpha=0.8, edgecolor='black')
    ax.set_ylabel('Tempo Total (s)')
    ax.set_title('Tempo de Execução', fontweight='bold', fontsize=14)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1, 1]
    best_idx = results_df['F1-Score'].idxmax()
    best_cm = all_results[best_idx]['Confusion Matrix']

    sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['NEG', 'POS'],
                yticklabels=['NEG', 'POS'],
                ax=ax, cbar=True)
    ax.set_title(f'Confusion Matrix - {all_results[best_idx]["Modelo"]}',
                fontweight='bold', fontsize=12)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig('06_transformer_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Visualizações salvas: 06_transformer_comparison.png")
    plt.close()

print("\n" + "="*70)
print("✅ TRANSFORMERS CONCLUÍDO!")
print("="*70)

if all_results:
    best = results_df.iloc[results_df['F1-Score'].idxmax()]

    print(f"""
📊 RESUMO:
   • Modelos treinados: {len(results_df)}
   • Reviews testadas: {len(df_test):,}
   • Epochs: {EPOCHS}
   • Batch size: {BATCH_SIZE}
   • Max length: {MAX_LENGTH}

🏆 MELHOR MODELO:
   • {best['Modelo']}
   • F1-Score: {best['F1-Score']:.4f}
   • Accuracy: {best['Accuracy']:.4f}
   • Tempo: {best['Tempo (s)']:.2f}s ({best['Tempo (s)']/60:.2f} min)

📁 MODELOS SALVOS:
   ✓ ./bert_imdb_model/ - BERT fine-tuned
   ✓ ./distilbert_imdb_model/ - DistilBERT fine-tuned

📁 OUTPUTS:
   ✓ 06_transformer_results.csv - Métricas
   ✓ 06_transformer_comparison.png - Gráficos

💡 COMO USAR OS MODELOS:
   from transformers import AutoTokenizer, AutoModelForSequenceClassification

   tokenizer = AutoTokenizer.from_pretrained('./bert_imdb_model')
   model = AutoModelForSequenceClassification.from_pretrained('./bert_imdb_model')
""")
else:
    print("""
⚠️  Nenhum modelo foi treinado!

""")

print("="*70)
