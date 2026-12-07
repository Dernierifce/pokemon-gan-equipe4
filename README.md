# Pokécreator — Equipe 4

Dernier Bruno Teixeira — Modelos Generativos Profundos 2026 (PPGCC/IFCE).

**Pokécreator** é uma GAN condicional (cGAN), treinada do zero (sem redes pré-treinadas), que gera sprites inéditos de Pokémon
condicionados a **tipos** (18, multi-hot) e **atributos** da PokeAPI (6 stats, altura e peso).
Enunciado: `docs/Enunciado_Projeto.pdf`.

> **No GitHub está só o código:** `src/`, `tests/`, `notebooks/` (gerados, sem saídas),
> `build_notebook.py` e `requirements.txt`. O relatório, a apresentação, os notebooks executados
> e a pasta de entrega (`docs/`, `ENTREGA_Equipe4_Pokemon_GAN/`) ficam fora do repositório; os
> sprites são baixados da PokeAPI pelo próprio notebook.

## Estado atual (07/12/2026) — projeto concluído

- **Modelo final: D colorido 96×96 nativo, checkpoint EMA da época 800, seeds 44, 42 e 43.**
  Rodada oficial: `Resultados Pokemons/Equipe4_Pokemon_GAN_20261205_1126_rgb96_final`
  (D, D_ac e D_ac_cut × 3 seeds, A100). Decisão congelada em `decision_before_test.json` antes do teste.
- **Validação** (147 Pokémon reservados × 4 amostras): diversidade D 3,11 ± 0,13 (D_ac 2,87, D_ac_cut 2,77;
  reais 4,75); diferença de F1 de tipos (pedidos − embaralhados) ≈ 0,13 nas três: o classificador
  auxiliar e o cutout não melhoraram o tipo e deixaram a diversidade instável.
- **Teste** (159 Pokémon de famílias nunca vistas): D 3,09 ± 0,10 de diversidade (reais 4,53),
  diferença de F1 0,117 ± 0,004, 70% das amostras mais perto do treino que o real (poucos moldes, não cópia).
- **Avaliação humana às cegas** (um avaliador, 24 imagens por origem): geradas 2,2–3,0; reais 5,0.
- **O tipo age sobretudo na paleta**, pouco na forma. Ablações de 03–04/12 (tons de cinza com
  D/D_ac/D_ac_cut; lineart só água; silhueta e cinza com todos os tipos) foram piores: sem cor o tipo
  perde efeito; com um tipo só e traço fino o gerador colapsa.
- **Relatório:** `docs/relatorio/relatorio.pdf` (39 páginas, IFCETeX2). **Apresentação:** `docs/apresentacao/` (5 slides, no modelo de tópicos pedido pelo professor em 07/12: capa, modelo, treinamento, melhores e piores exemplos, principais achados).
- **Código:** <https://github.com/Dernierifce/pokemon-gan-equipe4>.
- **O que se entrega está todo em `ENTREGA_Equipe4_Pokemon_GAN/`**: relatório, os dois notebooks **executados** do Colab (treino e teste final, sem erros), apresentação `.pptx` e galeria do modelo final.
- **Entrega: 08/12/2026.**

## Estrutura

```text
Projeto_Pokemon/
├── ENTREGA_Equipe4_Pokemon_GAN/         ★ O QUE SE ENTREGA (ver LEIA.md dentro)
│   ├── 1_Relatorio/                     relatório em PDF
│   ├── 2_Notebooks_Colab/               notebooks executados no Colab (treino e teste final)
│   ├── 3_Apresentacao/                  slides .pptx
│   └── 4_Galeria_modelo_final/          galeria, memorização, painel do teste, métricas
├── notebooks/                           gerados por build_notebook.py (sem saídas)
│   ├── Equipe4_Pokemon_GAN.ipynb             canônico (todas as etapas desligadas)
│   ├── Equipe4_Pokemon_GAN_final_rgb96.ipynb rodada final colorida (D × D_ac × D_ac_cut, 3 seeds)
│   ├── Equipe4_Pokemon_GAN_teste_final_rgb96.ipynb  avaliação cega, decisão e teste final (sem treino)
│   └── ablacoes/                        cinza 96 (3 seeds) e testes curtos: lineart só água, silhueta, cinza
├── build_notebook.py                    gera todos os notebooks a partir de src/
├── requirements.txt
├── src/                                 código (embutido no notebook)
│   ├── pokemon_native96.py              dataset 96×96 da PokeAPI (rgb, gray, silhouette, outline, lineart; filtro ONLY_TYPE), partição oficial
│   ├── pokemon_gan.py                   condições, coleta 64, avaliação (galeria, vizinhos)
│   ├── pokemon_gan_v2.py                arquitetura e treino (CBN, EMA, cutout, A/B/C/D/D_ac/D_ac_cut/E)
│   ├── pokemon_evaluation.py            referências reais, CNN de tipos, diagnóstico de z
│   ├── pokemon_gallery.py               galeria padronizada, reservados, avaliação às cegas, varredura de checkpoints
│   └── pokemon_silhouette.py            variantes P&B em 64 (histórico)
├── tests/                               testes sintéticos (sem GPU, sem rede)
├── docs/
│   ├── relatorio/                       fonte LaTeX do relatório (modelo IFCETeX2) e o PDF compilado
│   ├── apresentacao/                    fonte da apresentação (fonte/gerar_pptx.js, imagens/) e o .pptx
│   ├── CHECKLIST_ENTREGA.md             o que foi pedido × o que está feito
│   ├── Enunciado_Projeto.pdf
│   └── Manual_de_Normalização_...pdf    manual do IFCE usado no relatório
└── arquivo/                             NÃO SE ENTREGA: material antigo, só para consulta
    ├── historico/                       notebook recebido (23/11), auditoria, áudio do professor
    └── backups/                         cópias de código e da apresentação de 14 slides
```

**Regra:** edite só `src/` e `build_notebook.py`, depois rode `python build_notebook.py` (grava em `notebooks/`).
Os notebooks são gerados; editá-los à mão faz o teste de sincronia falhar.

## Como executar (Colab)

1. Abra o notebook no Colab com GPU. A primeira célula instala dependências, monta o Drive
   (`USE_DRIVE=True`) e cria a pasta da execução (veja abaixo).
2. Execute em ordem. Treinos, avaliação, teste e exportação são ligados por flags, todas `False`
   no canônico; a cópia do piloto já vem com as flags certas.
3. Etapas do modelo principal (`DATASET="rgb96"`):

| Etapa | Flags | Rótulo da pasta (`RUN_LABEL`) |
|---|---|---|
| Treino D, D_ac e D_ac_cut, 800 épocas, seeds 44/42/43 | `RUN_96` (`MODELS_96`, `EPOCHS_96`, `SEEDS`) | `rgb96_final` |
| Diagnóstico de z e validação | `RUN_LATENT_DIAGNOSTIC`, `RUN_VALIDATION` (`CONFIGURATIONS=["D","D_ac","D_ac_cut"]`) | mesma pasta |
| Varredura de checkpoints (época escolhida pela validação) | `RUN_CHECKPOINT_SWEEP` | mesma pasta |
| Galeria padronizada (18 tipos + combinações frequentes, raras, ausentes) | `RUN_STANDARD_GALLERY` | mesma pasta |
| Condições de pokémon de validação (real × geradas, memorização) | `RUN_HELDOUT_CONDITIONS` | mesma pasta |
| Avaliação humana às cegas (folhas; depois resumo) | `RUN_BLIND_SHEET`; depois `RUN_BLIND_SUMMARY` | mesma pasta |
| Teste final | `FINAL_TEST`, `DECISION` preenchida | mesma pasta (`RUN_FOLDER`) |
| Exportação (ZIP) | `EXPORT` | mesma pasta |

A cópia `final_rgb96` já vem com as seis primeiras linhas ligadas; a `teste_final_rgb96` liga o resumo da avaliação cega e o teste (para se as planilhas `avaliacao_<nome>.csv` não existirem). Para ver o piloto (época 100),
troque `SELECTED_CHECKPOINT` para `checkpoint_0100.pt` na mesma pasta: as saídas têm nome por checkpoint.

Seções antigas (A/B/C, D1→D2→D, E_tipos, D_ac em 64, variantes P&B) continuam no notebook com
`DATASET="rgb"` ou P&B; os resultados delas estão no capítulo 6 do relatório.

## Pastas de resultados

Cada execução cria uma pasta nova em `MyDrive/Resultados Pokemons/`:

`Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_<RUN_LABEL>` (horário de Brasília)

com os módulos `.py` usados, `data/` (baixado da PokeAPI), `outputs_v2_ema_<dataset>/` e
`run_info.json`. `RUN_FOLDER=None` cria pasta nova; para retomar depois de queda da sessão,
cole em `RUN_FOLDER` o nome impresso pela primeira célula. O índice está em
`Resultados Pokemons/INDICE.md`.

| Pasta | Nome antigo | Conteúdo |
|---|---|---|
| `..._20261123_1218_rgb64_ABC_seed42` | `_1` | A, B, C (800) e B_shift2 (100), seed42 |
| `..._20261130_0854_rgb64_piloto_D_E_seed44` | `_2` | B, D1, D2, D, E_tipos (100) |
| `..._20261130_1044_rgb64_piloto_D_E_seed44` | `_3` | repetição da anterior |
| `..._20261130_1353_rgb64_completo_seed44` | `_4` | **referência 64**: A/B/C/D 800, ablações 100, avaliação 100 e 800 |
| `..._20261201_1637_rgb64_so_dados` | `_5` | só dados |
| `..._20261202_1132_silhouette_water_seed44` | `_6` | variante P&B só água (64) |
| `..._20261202_1851_rgb96_final` | | 1ª rodada colorida 96: D, D_ac × 3 seeds |
| `..._20261203_1734_gray96_final` | | ablação em cinza: D, D_ac, D_ac_cut × 3 seeds |
| `..._20261204_1110_lineart96_water_teste` | | ablação: lineart só água (colapsou) |
| `..._20261204_1317_silhouette96_todos_teste` | | ablação: silhueta, todos os tipos |
| `..._20261204_1550_gray96_todos_teste` | | ablação: cinza, todos os tipos (repetição) |
| **`..._20261205_1126_rgb96_final`** | | **rodada final oficial**: D, D_ac, D_ac_cut × 3 seeds, avaliação cega, teste |

## Pipeline

- **Dados** (`src/pokemon_native96.py`): espécies 1–1025, `GET https://pokeapi.co/api/v2/pokemon/{id}/`,
  `/pokemon-species/{id}/` e o PNG `sprites.front_default`. Transparência sobre branco, figura
  centralizada em 96×96 com deslocamento inteiro, sem reescala. Partição por família evolutiva,
  fixa: 719 treino / 147 validação / 159 teste (`PARTITION_V2`); o teste só é aberto no fim.
- **Condição**: 18 tipos multi-hot + log1p e padronização (só no treino) de 6 stats, altura e peso → vetor de 26.
- **Gerador**: z de 96 dimensões + condição → linear para 6×6×384 → três blocos (ampliação 2×, conv 3×3, BatchNorm condicional) até 48×48 → ampliação 2× e conv 3×3 → 96×96 RGB (tanh). EMA dos pesos. 2.611.779 parâmetros.
- **Discriminador**: quatro convs 4×4 de passo 2 com SpectralNorm (96→6), soma espacial, projeção da condição, hinge loss. 1.561.681 parâmetros.
- **D** (configuração principal): pooling por soma, projeção sem divisão por √dim, deslocamento ≤4 px
  com espelhamento, ruído σ=0,1 nos atributos durante o treino. **D_ac** = D + cabeça auxiliar de
  18 tipos treinada só com reais (AC-GAN).
- **Treino**: Adam 2e-4 (β 0,5/0,999), lote 32, largura 48, 800 épocas, seeds 44, 42 e 43.
- **Avaliação** (validação): galerias por condição (comum, rara, combinação ausente, HP/speed
  baixo e alto), diversidade grossa (8×8), vizinhos mais próximos no treino (memorização),
  CNN de tipos treinada do zero (pedido correto × embaralhado), diagnóstico de z.

## Checklist da entrega

Item por item do enunciado (requisitos, critérios de avaliação, entregáveis, restrições):
`docs/CHECKLIST_ENTREGA.md` (fora do repositório).

## Desenvolvimento local

```bash
pip install -r requirements.txt           # dependências (a antiga .testdeps local foi removida)
python -m unittest discover -s tests      # 33 testes sintéticos, CPU, sem rede
python build_notebook.py                  # regenera os notebooks a partir de src/
python src/pokemon_native96.py collect --root data   # baixa o dataset 96 localmente (opcional)
cd docs/relatorio && tectonic relatorio.tex   # PDF (Tectonic 0.17 em %LOCALAPPDATA%\Programs\tectonic; ou pdflatex+bibtex)
NODE_PATH=<pasta>/node_modules node docs/apresentacao/fonte/gerar_pptx.js   # .pptx (npm install pptxgenjs jszip)
```

Depois de recompilar, copie o PDF e o `.pptx` para `ENTREGA_Equipe4_Pokemon_GAN/` (as cópias não se atualizam sozinhas).
O gerador da apresentação lê as imagens de `docs/apresentacao/imagens/` (recortes da galeria do modelo final e
da avaliação às cegas, com as notas em `cegas_D.json`).

Os testes cobrem A/B/C/D/D_ac/E, 64 e 96, máscara de atributos, retomada, avaliação, classificador
sem acesso ao teste, sincronia do notebook e a partição oficial. Não medem qualidade de imagem.
Sprites e personagens pertencem aos respectivos titulares; uso acadêmico.
