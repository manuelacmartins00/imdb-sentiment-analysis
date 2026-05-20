#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAREFA 2.6 - OPENAI
Classificacao de sentimento usando a API da OpenAI (chat completions).

Modo devel: corre os 3 prompts no mesmo sample e imprime tabela comparativa.
Modo challenge: corre apenas PROMPT_VERSION e gera notebook-challenge.csv.
"""

import os
import time
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import warnings
warnings.filterwarnings('ignore')

try:
    from openai import OpenAI
except ImportError:
    print("Instala a lib: pip install openai")
    raise

print("\n[TAREFA 2.6] Classificacao de sentimento com modelo generativo")
print("-" * 70)

# ==========================================
# CONFIGURACAO
# ==========================================
OPENAI_API_KEY = os.environ.get(
    "OPENAI_API_KEY",
    "sk-.....",
)
OPENAI_MODEL   = "gpt-4o-mini"   # alternativa: "gpt-4o"
TEMPERATURE    = 0.0             # deterministico -> reproducivel

USE_DEVEL        = False          # True = devel (corre os 3 prompts), False = challenge
RATE_LIMIT_DELAY = 0             # segundos entre requests
REQUEST_TIMEOUT  = 60

# Em modo devel corre os 3; em modo challenge usa apenas este
PROMPT_VERSION   = 3             # 1 = role only | 2 = role+instr | 3 = role+instr+few-shot

client = OpenAI(api_key=OPENAI_API_KEY, timeout=REQUEST_TIMEOUT)

_modo = 'development (compara P1/P2/P3)' if USE_DEVEL else f'challenge (usa P{PROMPT_VERSION})'
print("\n[CONFIG]")
print(f"  model         = {OPENAI_MODEL}")
print(f"  temperature   = {TEMPERATURE}")
print(f"  mode          = {_modo}")
print(f"  rate_limit_s  = {RATE_LIMIT_DELAY}")
print(f"  timeout_s     = {REQUEST_TIMEOUT}")

# ==========================================
# CARREGAR DADOS
# ==========================================
print("\n[DATA]")
if USE_DEVEL:
    df = pd.read_csv('tm-data/data/pt-sentiment/notebooks-train.csv', sep='\t')
    n_pos = int((df['sentiment'] == 'pos').sum())
    n_neg = int((df['sentiment'] == 'neg').sum())
    print(f"  source        = notebooks-train.csv")
    print(f"  total         = {len(df)} (pos={n_pos}, neg={n_neg})")

    df_sample = df.sample(n=min(1500, len(df)), random_state=42).reset_index(drop=True)
    print(f"  sample_size   = {len(df_sample)} (random_state=42)")
    df_to_classify = df_sample
    has_labels = True
else:
    df = pd.read_csv('tm-data/data/pt-sentiment/notebooks-challenge.txt', sep='\t')
    print(f"  source        = notebooks-challenge.txt")
    print(f"  total         = {len(df)} (unlabelled)")
    df_to_classify = df.reset_index(drop=True)
    has_labels = False

# ==========================================
# PROMPTS (3 variantes, conforme relatorio)
# ==========================================
def build_prompt(review_text: str, version: int) -> str:
    if version == 1:
        return (
            f"Classifica o sentimento deste texto como 'pos' ou 'neg'.\n"
            f'Texto: "{review_text}"\n'
            f"Responde apenas com 'pos' ou 'neg'."
        )
    if version == 2:
        return (
            "És um especialista em análise de sentimento de reviews "
            "de produtos tecnológicos. O texto abaixo é uma review "
            "de um computador portátil escrita em Português.\n"
            "Classifica o sentimento geral como 'pos' (positivo) ou "
            "'neg' (negativo). Considera a opinião global do utilizador.\n"
            f'Review: "{review_text}"\n'
            "Responde apenas com 'pos' ou 'neg'."
        )
    if version == 3:
        return (
            "Classifica o sentimento de reviews de computadores "
            "portáteis como 'pos' ou 'neg'.\n"
            "Exemplos:\n"
            'Review: "O notebook é muito bom, o Windows 10 ferra um '
            'pouco com a velocidade, mas no geral estou satisfeito."\n'
            "Sentimento: pos\n"
            'Review: "Comprei para estudar, ainda não instalei um único '
            'programa e já está travando muito. Péssimo produto."\n'
            "Sentimento: neg\n"
            'Review: "Produto de ótima qualidade e durabilidade. '
            'Entrega rápida. Recomendo a todos!"\n'
            "Sentimento: pos\n"
            'Review: "Decepcionante. A bateria dura menos de 2 horas '
            'e o suporte técnico não resolve nada."\n'
            "Sentimento: neg\n"
            "Agora classifica:\n"
            f'Review: "{review_text}"\n'
            "Sentimento:"
        )
    raise ValueError(f"PROMPT_VERSION invalido: {version}")


# ==========================================
# CHAMADA AO OPENAI + PARSING
# ==========================================
def _call_openai(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=TEMPERATURE,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    return (resp.choices[0].message.content or "").strip()


def _parse_label(raw: str):
    if not raw:
        return None
    r = raw.lower()
    tem_pos = 'pos' in r
    tem_neg = 'neg' in r
    if tem_pos and not tem_neg:
        return 'pos'
    if tem_neg and not tem_pos:
        return 'neg'
    return None


def _prompt_forcado(review_text: str, resposta_anterior: str) -> str:
    return (
        "Estas a classificar o sentimento de uma review em Portugues.\n"
        f'Review: "{review_text}"\n'
        f'A tua resposta anterior foi: "{resposta_anterior}"\n'
        "Essa resposta nao era clara. Tens OBRIGATORIAMENTE de escolher "
        "uma das duas opcoes: pos ou neg.\n"
        "Nao expliques. Nao acrescentes texto. Responde apenas com a "
        "palavra pos ou a palavra neg.\n"
        "Resposta:"
    )


def classificar_openai(review_text, prompt_version, max_retries=3):
    """Devolve (label, resposta_raw)."""
    prompt = build_prompt(review_text, prompt_version)
    last_raw = ""

    # Fase 1: prompt principal com retries
    for attempt in range(max_retries):
        try:
            raw = _call_openai(prompt)
            last_raw = raw
            label = _parse_label(raw)
            if label is not None:
                return label, raw
            if attempt < max_retries - 1:
                time.sleep(1)
        except Exception as e:
            last_raw = f"[ERRO] {str(e)[:200]}"
            if attempt < max_retries - 1:
                tqdm.write(f"  [retry {attempt+1}/{max_retries}] {str(e)[:80]}")
                time.sleep(5)

    # Fase 2: prompt forcado
    try:
        raw_force = _call_openai(_prompt_forcado(review_text, last_raw))
        label = _parse_label(raw_force)
        if label is not None:
            return label, f"[FORCADO] {raw_force}"
        last_raw = raw_force
    except Exception as e:
        last_raw = f"[ERRO_FORCADO] {str(e)[:200]}"

    # Fase 3: fallback lexico
    tqdm.write(f"  [lexical-fallback] {review_text[:60]}...")
    palavras_pos = ['bom', 'ótimo', 'excelente', 'satisfeito', 'recomendo', 'gostei']
    palavras_neg = ['ruim', 'péssimo', 'defeito', 'problema', 'não funciona']
    tl = review_text.lower()
    score_pos = sum(1 for p in palavras_pos if p in tl)
    score_neg = sum(1 for p in palavras_neg if p in tl)
    label = 'pos' if score_pos >= score_neg else 'neg'
    return label, f"[FALLBACK_LEXICO] raw={last_raw!r}"


# ==========================================
# EXPERIMENTO (uma corrida com 1 prompt)
# ==========================================
def run_experiment(prompt_version: int, df_in: pd.DataFrame):
    """
    Classifica df_in com o prompt indicado.
    Devolve dict com predicoes, respostas raw, metricas e diagnosticos.
    """
    predictions = []
    raw_responses = []
    t0 = time.time()

    desc = f"P{prompt_version}"
    for _, row in tqdm(df_in.iterrows(), total=len(df_in), desc=desc):
        try:
            label, raw = classificar_openai(row['review_text'], prompt_version)
            predictions.append(label)
            raw_responses.append(raw)
        except Exception as e:
            predictions.append('pos')
            raw_responses.append(f"[ERRO_LOOP] {str(e)[:200]}")
        time.sleep(RATE_LIMIT_DELAY)

    elapsed = time.time() - t0
    n_forced  = sum(1 for r in raw_responses if isinstance(r, str) and r.startswith("[FORCADO]"))
    n_lexical = sum(1 for r in raw_responses if isinstance(r, str) and r.startswith("[FALLBACK_LEXICO]"))
    n_errors  = sum(1 for r in raw_responses if isinstance(r, str) and r.startswith("[ERRO"))

    out = {
        'prompt_version': prompt_version,
        'predictions': predictions,
        'raw_responses': raw_responses,
        'elapsed_s': elapsed,
        'n_forced': n_forced,
        'n_lexical': n_lexical,
        'n_errors': n_errors,
    }

    if 'sentiment' in df_in.columns:
        y_true = df_in['sentiment'].values
        y_pred = predictions
        y_true_bin = [1 if s == 'pos' else 0 for s in y_true]
        y_pred_bin = [1 if s == 'pos' else 0 for s in y_pred]
        out.update({
            'accuracy': accuracy_score(y_true_bin, y_pred_bin),
            'f1_pos':   f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0),
            'f1_neg':   f1_score(y_true_bin, y_pred_bin, pos_label=0, zero_division=0),
            'prec_pos': precision_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0),
            'rec_pos':  recall_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0),
            'prec_neg': precision_score(y_true_bin, y_pred_bin, pos_label=0, zero_division=0),
            'rec_neg':  recall_score(y_true_bin, y_pred_bin, pos_label=0, zero_division=0),
            'cm':       confusion_matrix(y_true, y_pred, labels=['neg', 'pos']),
            'report':   classification_report(y_true, y_pred, target_names=['neg', 'pos'], digits=4),
        })
        out['f1_macro'] = (out['f1_pos'] + out['f1_neg']) / 2

    return out


def print_eval(res):
    pv = res['prompt_version']
    print(f"\n[EVAL P{pv}]")
    print(f"  accuracy      = {res['accuracy']:.4f}")
    print(f"  f1_macro      = {res['f1_macro']:.4f}")
    print(f"  f1_pos        = {res['f1_pos']:.4f}  (P={res['prec_pos']:.4f}, R={res['rec_pos']:.4f})")
    print(f"  f1_neg        = {res['f1_neg']:.4f}  (P={res['prec_neg']:.4f}, R={res['rec_neg']:.4f})")
    print(f"  elapsed_s     = {res['elapsed_s']:.2f}")
    print(f"  forced/lex/err= {res['n_forced']}/{res['n_lexical']}/{res['n_errors']}")
    cm = res['cm']
    print(f"  confusion_matrix   pred_neg   pred_pos")
    print(f"       true_neg      {cm[0,0]:5d}      {cm[0,1]:5d}")
    print(f"       true_pos      {cm[1,0]:5d}      {cm[1,1]:5d}")


def print_comparison(results):
    """Tabela comparativa dos 3 prompts."""
    print("\n[COMPARISON] metricas por prompt")
    header = f"  {'prompt':<8}{'accuracy':>10}{'f1_macro':>11}{'f1_pos':>9}{'f1_neg':>9}{'forced':>8}{'lexfb':>7}{'err':>5}{'time_s':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in results:
        print(f"  P{r['prompt_version']:<7}"
              f"{r['accuracy']:>10.4f}"
              f"{r['f1_macro']:>11.4f}"
              f"{r['f1_pos']:>9.4f}"
              f"{r['f1_neg']:>9.4f}"
              f"{r['n_forced']:>8d}"
              f"{r['n_lexical']:>7d}"
              f"{r['n_errors']:>5d}"
              f"{r['elapsed_s']:>9.2f}")

    best = max(results, key=lambda r: r['f1_macro'])
    print(f"\n  best (f1_macro) = P{best['prompt_version']}  ({best['f1_macro']:.4f})")


# ==========================================
# EXECUCAO
# ==========================================
if USE_DEVEL:
    prompts_to_run = [1, 2, 3]
else:
    prompts_to_run = [PROMPT_VERSION]

print(f"\n[INFERENCE] n_reviews={len(df_to_classify)}  prompts={prompts_to_run}")

results = []
for pv in prompts_to_run:
    res = run_experiment(pv, df_to_classify)
    results.append(res)
    if has_labels:
        print_eval(res)

# ==========================================
# GUARDAR CSV UNICO (review + true + preds de todos os prompts)
# ==========================================
print("\n[OUTPUT]")

# Construir dataframe unificado
df_out = df_to_classify[['review_text']].copy()
if has_labels:
    df_out.insert(0, 'sentiment_true', df_to_classify['sentiment'].values)

for res in results:
    pv = res['prompt_version']
    df_out[f'pred_p{pv}']    = res['predictions']
    df_out[f'raw_p{pv}']     = res['raw_responses']

# Coluna util: quantos prompts concordam com a true label
if has_labels and len(results) > 1:
    def _agreements(row):
        preds = [row[f'pred_p{r["prompt_version"]}'] for r in results]
        return sum(1 for p in preds if p == row['sentiment_true'])
    df_out['n_correct'] = df_out.apply(_agreements, axis=1)

if USE_DEVEL:
    path = '07_openai_devel_results.csv'
    df_out.to_csv(path, index=False)
    print(f"  results_csv   = {path}  ({len(df_out)} rows, {len(df_out.columns)} cols)")
else:
    # submissao (formato Moodle) usa o PROMPT_VERSION selecionado
    sub_path = 'notebook-challenge.csv'
    df_sub = pd.DataFrame({
        'sentiment':   df_out[f'pred_p{PROMPT_VERSION}'].values,
        'review_text': df_out['review_text'].values,
    })
    df_sub.to_csv(sub_path, index=False)

    aud_path = '07_openai_challenge_audit.csv'
    df_out.to_csv(aud_path, index=False)

    print(f"  submission    = {sub_path}  (P{PROMPT_VERSION}, {len(df_sub)} rows, "
          f"pos={(df_sub['sentiment']=='pos').sum()}, "
          f"neg={(df_sub['sentiment']=='neg').sum()})")
    print(f"  audit_csv     = {aud_path}  ({len(df_out.columns)} cols)")

# ==========================================
# COMPARACAO (apenas devel, com labels)
# ==========================================
if USE_DEVEL and has_labels and len(results) > 1:
    print_comparison(results)

    # guarda comparacao como CSV (util para tabela no relatorio)
    comp_rows = [{
        'prompt': f"P{r['prompt_version']}",
        'accuracy': r['accuracy'],
        'f1_macro': r['f1_macro'],
        'f1_pos':   r['f1_pos'],
        'f1_neg':   r['f1_neg'],
        'precision_pos': r['prec_pos'],
        'recall_pos':    r['rec_pos'],
        'precision_neg': r['prec_neg'],
        'recall_neg':    r['rec_neg'],
        'forced_prompt': r['n_forced'],
        'lexical_fallback': r['n_lexical'],
        'api_errors': r['n_errors'],
        'elapsed_s': r['elapsed_s'],
    } for r in results]
    comp_df = pd.DataFrame(comp_rows)
    comp_path = '07_openai_devel_comparison.csv'
    comp_df.to_csv(comp_path, index=False)
    print(f"\n  comparison_csv = {comp_path}")

print("\n[DONE]")
print("-" * 70)
