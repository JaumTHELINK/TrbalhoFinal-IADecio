# Do NumPy ao Estado da Arte em Visão Computacional
## Classificação de Tecidos Histopatológicos com PathMNIST

**Disciplina:** Inteligência Artificial — SINF088  
**Instituição:** Centro Universitário Católica de Quixadá — UniCatólica  
**Professor:** Prof. Me. Décio Gonçalves de Aguiar Neto  
**Semestre:** 2026.1  

---

## Equipe

| Nome | GitHub |
|---|---|
| João Victor do Nascimento|  |2023010585
| Igor Holanda | — | 2023010176
| Kaike Ferreira | — | 2023010538
| Pedro Victor | — | 2023010115

---

## Relatório (Artigo Científico)

O relatório em formato PDF está disponível em: `artigo_AP2_unicatolica.pdf`

---

## Resultados Principais

| Etapa | Resultado |
|---|---|
| Gradient Checking (NumPy) | 1,81×10⁻¹⁰ ✅ (< 10⁻⁵) |
| Equivalência NumPy ↔ PyTorch | 0,00 p.p. ✅ (≤ 2 p.p.) |
| Melhor modelo (validação) | ResNet50 Fine-tuning — 99,86% |
| Acurácia final no teste | **94,46%** |

---

## Como Reproduzir

### Requisitos

```bash
pip install -r requirements.txt
```

### Ordem de execução

Os notebooks estão organizados por etapa:

```
etapa1_numpy_mlp.py         # MLP em NumPy + gradient checking
etapa2_pytorch.py           # Pipeline PyTorch + equivalência
etapa3_cnn_vit.py           # CNNs, ViT e Transfer Learning
etapa4_xai.py               # Feature Maps e Grad-CAM
etapa5_desafio_final.py     # Fine-tuning avançado + avaliação no teste
```

Execute cada arquivo em um Kaggle Notebook com GPU ativada, na ordem indicada.

### Seeds

Todas as seeds estão fixadas em `SEED = 42`:

```python
import numpy as np
import torch

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
```

---

## Hardware Utilizado

| Recurso | Especificação |
|---|---|
| Plataforma | Kaggle Notebooks |
| GPU | NVIDIA Tesla T4 |
| VRAM | 16 GB |
| RAM | ~30 GB |
| Sistema | Ubuntu 24 (container Kaggle) |

---

## Dataset

**PathMNIST 224×224** — coleção MedMNIST v2

```python
from medmnist import PathMNIST

train_set = PathMNIST(split="train", size=224, download=True)
val_set   = PathMNIST(split="val",   size=224, download=True)
test_set  = PathMNIST(split="test",  size=224, download=True)
```

- 9 classes de tecidos histopatológicos de câncer colorretal
- ~107.180 imagens RGB (89.996 treino / 10.004 validação / 7.180 teste)
- Divisão oficial respeitada — conjunto de teste usado **uma única vez**

---

## Estrutura do Repositório

```
trabalho-final-ia/
├── README.md
├── requirements.txt
├── artigo_AP2_unicatolica.pdf
│
├── etapa1_numpy_mlp.py
├── etapa2_pytorch.py
├── etapa3_cnn_vit.py
├── etapa4_xai.py
├── etapa5_desafio_final.py
│
├── resultados_etapa3.json          # métricas de todos os modelos
│
├── checkpoints/
│   ├── melhor_modelo_etapa3.pth    # ResNet50 FT (99,86% val)
│   └── modelo_etapa5_final.pth     # modelo final (94,46% teste)
│
└── figuras/
    ├── feature_maps_layer1.png
    ├── feature_maps_layer3.png
    ├── gradcam_acertos.png
    ├── gradcam_erros.png
    ├── gradcam_atencao_errada.png
    ├── barras_etapa3.png
    ├── curvas_etapa5.png
    └── matriz_confusao_9x9.png
```

---

## Declaração de Uso de IA Generativa

Conforme exigido pelo enunciado (Seção 9 — Política de Uso de IA Generativa), declaramos o uso das seguintes ferramentas de IA:

| Ferramenta | Etapa | Finalidade |
|---|---|---|
| Gemini (Google) | 1, 2, 3, 4, 5 | Auxílio na estruturação e depuração do código Python/PyTorch |
| Claude (Anthropic) | Relatório | Revisão gramatical do texto redigido pela equipe |

**Declaramos que:**
- Todo o código foi compreendido, testado e modificado pela equipe
- O texto do relatório foi redigido pelos integrantes da equipe
- Qualquer trecho de código gerado por IA foi revisado e validado experimentalmente
- A equipe está preparada para explicar e modificar qualquer parte do código na apresentação oral

---

## Referência do Dataset

YANG, J. et al. **MedMNIST v2 — A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification**. *Scientific Data*, v. 10, n. 1, 2023.
