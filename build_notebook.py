"""Gera o notebook legível e autossuficiente, preservando a auditoria recebida."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"            # canônico e cópias da rodada final
ABL = NB / "ablacoes"              # cópias das ablações (cinza, lineart, silhueta)
ABL.mkdir(parents=True, exist_ok=True)
cells = []


def md(text):
    cells.append(dict(cell_type="markdown", metadata={}, source=text.splitlines(True)))


def code(text):
    cells.append(
        dict(
            cell_type="code",
            metadata={},
            execution_count=None,
            outputs=[],
            source=text.splitlines(True),
        )
    )


def module_cell(name):
    source = (ROOT / "src" / name).read_text(encoding="utf8")
    literal = "'''" + source.replace("\\", "\\\\").replace("'''", "\\'\\'\\'") + "'''"
    return (
        "from pathlib import Path\n\nPath("
        + repr(name)
        + ").write_text("
        + literal
        + ", encoding='utf8')\nprint('Gravado: "
        + name
        + "')\n"
    )


md(
    """# Equipe 4 — Pokémon GAN: A/B/C/D e experimento E somente tipos
Dernier Bruno Teixeira.
Notebook único em ordem: ambiente → implementação → dados → treino controlado → avaliação → decisão → teste.
Servidor externo com GPU ou Colab. Nenhuma rede pré-treinada. CBN, EMA, largura 48,
recorte alfa e deslocamento são o pipeline efetivamente usado, não uma arquitetura hipotética.
As saídas históricas estão preservadas em arquivo/historico/ (notebook_recebido_auditoria.ipynb e analise_B_100/).
Este notebook limpo não inventa resultados nem executa treinos longos automaticamente.
FINAL_TEST permanece False; selecione flags conscientemente após inspecionar validação.
Novas seções: uso do ruído z e comparação B×E_tipos em orçamento pareado, sem retreinar B800.
Dataset principal desde 03/12/2026: sprites 96×96 nativos baixados da PokeAPI, sem
redimensionar, em preto e branco por tons de cinza (DATASET="gray96"). As versões coloridas
("rgb96", "rgb" em 64) e as variantes P&B binárias continuam disponíveis. Cada execução grava numa pasta nova `Resultados Pokemons/Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_<rótulo>`."""
)

code("""import os, sys, subprocess, json, platform
from pathlib import Path

try:
    from google.colab import drive

    IN_COLAB = True
except ImportError:
    IN_COLAB = False
INSTALL_DEPENDENCIES = IN_COLAB
if INSTALL_DEPENDENCIES:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "torch>=2.5,<3",
            "numpy>=1.26,<3",
            "pandas>=2.2,<3",
            "Pillow>=10,<13",
            "requests>=2.32,<3",
            "matplotlib>=3.9,<4",
            "scikit-learn>=1.5,<2",
            "tqdm>=4.66,<5",
        ]
    )
USE_DRIVE = False
RESULTS_FOLDER = "Resultados Pokemons"  # pasta (em MyDrive no Colab) que guarda todas as execuções
RUN_LABEL = "gray96"  # descrição curta que vai no nome da pasta: dataset e etapa, ex. gray96_final
RUN_FOLDER = None  # None = pasta NOVA com data e hora; para retomar, cole aqui o nome impresso abaixo
# Padrão de nome: Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_<RUN_LABEL> (horário de Brasília). Cada pasta
# é autossuficiente: módulos .py, data/ (baixado da PokeAPI), outputs_v2_ema_<dataset>/ e run_info.json.
START_DIR = globals().get("START_DIR", Path.cwd())
if USE_DRIVE:
    assert IN_COLAB, "No servidor use disco local."
    drive.mount("/content/drive")
    results = Path("/content/drive/MyDrive") / RESULTS_FOLDER
else:
    results = START_DIR / RESULTS_FOLDER
if RUN_FOLDER is None and globals().get("RUN_DIR"):
    work = RUN_DIR  # célula executada de novo na mesma sessão: continua na mesma pasta
elif RUN_FOLDER is None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo("America/Sao_Paulo"))
    work = results / f"Equipe4_Pokemon_GAN_{now:%Y%m%d_%H%M}_{RUN_LABEL}"
    if work.exists():  # duas execuções no mesmo minuto: acrescenta os segundos
        work = results / f"Equipe4_Pokemon_GAN_{now:%Y%m%d_%H%M%S}_{RUN_LABEL}"
    work.mkdir(parents=True, exist_ok=False)  # nunca grava por engano numa pasta antiga
else:
    work = results / RUN_FOLDER
    assert work.is_dir(), f"Pasta para retomar não encontrada: {work}"
RUN_DIR = work
os.chdir(RUN_DIR)
print("Pasta desta execução:", RUN_DIR)
print(f"Se a sessão cair, para retomar daqui use RUN_FOLDER = {RUN_DIR.name!r}")
print("Execuções salvas:", sorted(p.name for p in Path(".").glob("outputs_v2_ema*/*_v2_seed*")))
""")

md("""## Implementação autossuficiente
As seis células seguintes materializam exatamente os módulos de src/ versionados com o notebook.
pokemon_gan.py fornece coleta/condições/avaliação (seu treino legado não é usado).
pokemon_gan_v2.py implementa o treino CBN/EMA real e A/B/C/D. pokemon_evaluation.py
implementa referências reais e uma CNN pequena de tipos treinada do zero.
pokemon_silhouette.py gera as variantes extras do dataset (preto e branco e base por tipo).
pokemon_native96.py baixa o dataset principal 96×96 direto da PokeAPI, sem reescala.
pokemon_gallery.py: galeria padronizada, condições de pokémon reservados e avaliação humana às cegas.
O código abaixo está exposto com quebras de linha e indentação. Cada célula grava um módulo local; não inicia treinamento.
""")

code(module_cell("pokemon_gan.py"))

code(module_cell("pokemon_gan_v2.py"))

code(module_cell("pokemon_evaluation.py"))

code(module_cell("pokemon_silhouette.py"))

code(module_cell("pokemon_native96.py"))

code(module_cell("pokemon_gallery.py"))

md("""## Configuração e escolha do dataset
`DATASET="gray96"` é o **modelo principal** (desde 03/12/2026): sprites de todos os tipos em
96×96 **nativo**, em preto e branco por **tons de cinza** (luminância 0,299R+0,587G+0,114B, três
canais iguais). Cada pixel do sprite original vira um pixel da imagem: não há reescala (o
pipeline 64 esticava ou encolhia 85% das figuras por fatores não inteiros) e o tamanho relativo
entre espécies é preservado. A rede é a mesma; o gerador só começa em 6×6 em vez de 4×4.

Por que cinza: na execução colorida em 96 (`rgb96`, 02–03/12), cada valor de z definia uma
silhueta e o tipo pedido só a **recoloria** (fogo laranja, planta verde). Sem cor, o tipo
precisa agir na forma e no sombreado; D_ac (classificador auxiliar de tipos) força isso.
`DATASET="rgb96"` continua disponível para comparação.

`DATASET="rgb"` é o pipeline 64 anterior (recorte, maior lado 56, centralizado em 64×64), mantido
para comparação com os resultados de 30/11 e 01/12. As demais escolhas são
**experimentos extras**, com saídas em pasta própria (`outputs_v2_ema_<variante>/`), sem
misturar checkpoints, classificador ou comparações com o modelo principal:

- `DATASET="silhouette"`, `"outline"` ou `"lineart"`: preto e branco gerado do cache da PokeAPI
  já baixado (silhueta cheia, só a borda, ou borda + traços escuros do desenho). Três canais
  iguais; arquitetura inalterada. Sem cor, a evidência de condicionamento precisa vir da forma,
  que é bem mais difícil de ver: trate como etapa para aprender silhueta, não como substituta.
- `ONLY_TYPE="water"` (por exemplo): só sprites com esse tipo. O tipo escolhido fica constante
  na condição; o que ainda varia é o tipo secundário e os atributos. Confira as contagens antes:
  fogo tem só 47 imagens de treino (24 famílias); água, o maior tipo, tem 118.

A partição treino/validação/teste é sempre a de `manifest_v2.json` (719/147/159), embutida em
`pokemon_native96.PARTITION_V2`: nenhum sprite do teste protegido entra no treino, em nenhuma resolução.
""")

code("""import importlib
import torch, numpy as np, pandas as pd
from PIL import Image
from IPython.display import display
import pokemon_gan as pg
import pokemon_gan_v2 as v2
import pokemon_evaluation as ev
import pokemon_silhouette as sil
import pokemon_native96 as n96
import pokemon_gallery as gal

importlib.reload(pg)
importlib.reload(v2)
importlib.reload(ev)
importlib.reload(sil)
importlib.reload(n96)
importlib.reload(gal)
DATASET = "gray96"  # principal: 96x96 nativo em tons de cinza; "rgb96" = colorido; "rgb" = 64 antigo; P&B binário 64: "silhouette", "outline", "lineart"
ONLY_TYPE = None  # principal; extra (só rgb e P&B 64): um tipo, ex. "water" (confira as contagens antes)
NATIVE96 = {"rgb96": "rgb", "gray96": "gray"}  # DATASET -> modo de pokemon_native96
if DATASET in NATIVE96:
    assert ONLY_TYPE is None, "Datasets 96 ainda não têm base por tipo; use DATASET='rgb' ou P&B."
    DATASET_TAG = n96.mode_info(NATIVE96[DATASET])[0]
else:
    DATASET_TAG = sil.dataset_tag(DATASET, ONLY_TYPE)  # "" = RGB 64 com todos os tipos
BASE_OUT = Path("outputs_v2_ema" + (f"_{DATASET_TAG}" if DATASET_TAG else ""))
print("Dataset:", DATASET_TAG or "RGB 64 (pipeline anterior)", "| saídas em", BASE_OUT)
pg.OUT = BASE_OUT
BASE_OUT.mkdir(exist_ok=True)
WIDTH = 48
BATCH = 32
LR_G = LR_D = 0.0002
EMA_DECAY = 0.999
PILOT_EPOCHS = 100
FINAL_EPOCHS = 800
SEEDS = [42, 43, 44]  # se não houver orçamento, use [42] e reporte a limitação
SAMPLE_EVERY = 10
CHECKPOINT_EVERY = 50
TRAIN_ARGS = dict(
    width=WIDTH,
    batch=BATCH,
    lr_g=LR_G,
    lr_d=LR_D,
    ema_decay=EMA_DECAY,
    sample_every=SAMPLE_EVERY,
    checkpoint_every=CHECKPOINT_EVERY,
)
print(
    platform.python_version(),
    torch.__version__,
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
)
(BASE_OUT / "environment.txt").write_text(
    subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode(),
    encoding="utf8",
)
if not Path("run_info.json").exists():  # registro da execução, gravado uma vez por pasta
    Path("run_info.json").write_text(
        json.dumps(
            dict(
                run_folder=Path.cwd().name,
                label=RUN_LABEL,
                dataset=DATASET,
                only_type=ONLY_TYPE,
                outputs=str(BASE_OUT),
                seeds=SEEDS,
                pilot_epochs=PILOT_EPOCHS,
                final_epochs=FINAL_EPOCHS,
                python=platform.python_version(),
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf8",
    )
display(pd.DataFrame(v2.CONFIGS).T)
RUN_SMOKE = False
if RUN_SMOKE:
    torch.set_num_threads(2)
    v2.smoke_test(width=8)  # apenas execução; não mede qualidade real
""")

md("""## Dados, grupos e condição
`gray96` (principal) e `rgb96`: para cada espécie 1–1025, `GET https://pokeapi.co/api/v2/pokemon/{id}/`,
`/pokemon-species/{id}/` e o PNG de `sprites.front_default`; transparência sobre fundo branco,
figura centralizada em 96×96 com deslocamento inteiro, sem reescala; em `gray96`, convertida para
tons de cinza. Respostas ficam em `data/cache/`
desta pasta; a primeira execução leva alguns minutos.
`rgb` (64, anterior): recorte alfa, maior lado 56, centralização RGB branco 64×64, nearest-neighbor.
Tipos multi-hot e log1p/padronização de stats, altura (dm) e peso (hg); normalização só no treino.
Famílias e duplicatas processadas não podem atravessar partições. O snapshot recebido
registrou 719 treino / 147 validação / 159 teste; confirme no manifesto carregado.
Não use imagens/estatísticas de teste para decidir arquitetura ou épocas.

**Tipo como índice.** O tipo entra como vetor multi-hot de 18 posições, seguido de uma camada
linear (fc/CBN em G, embed em D). Multiplicar o multi-hot por uma matriz equivale a somar as
linhas de uma tabela `nn.Embedding(18, d)` nos índices dos tipos presentes: na prática, já é uma
representação aprendida por índice de tipo (o teste `test_multi_hot_linear_equals_type_embeddings`
confere essa igualdade). Trocar por `nn.Embedding` mudaria só a escrita, com ganho esperado pequeno,
e quebraria a compatibilidade com os checkpoints já treinados; por isso a arquitetura fica igual.

Nas variantes extras, a tabela de contagem por tipo abaixo mostra quantas imagens existiriam
em cada base por tipo, e o plano de avaliação passa a usar só pedidos que contêm `ONLY_TYPE`.""")

code("""if DATASET in NATIVE96:
    MANIFEST_PATH = n96.manifest_path(pg.ROOT, NATIVE96[DATASET])
    already = MANIFEST_PATH.exists()
    df, norm = n96.load_or_collect(pg.ROOT, mode=NATIVE96[DATASET])  # baixa da PokeAPI só na primeira vez
    if already:
        n96.report(df)
    display(Image.open(pg.ROOT / f"preview_{DATASET_TAG}.png"))
    display(sil.type_counts(df))
elif not DATASET_TAG:
    MANIFEST_PATH = pg.ROOT / "manifest_v2.json"
    if MANIFEST_PATH.exists():
        df = pd.read_json(MANIFEST_PATH)
    else:
        df = pg.collect(limit=1025)
    n96.check_partition(df)  # coleta nova precisa reproduzir a partição oficial
    norm = pg.prepare(df)
    display(sil.type_counts(df))  # base por tipo: imagens por partição antes de decidir
else:
    MANIFEST_PATH = sil.manifest_path(pg.ROOT, DATASET, ONLY_TYPE)
    assert (pg.ROOT / "manifest_v2.json").exists(), "Variantes partem do manifest_v2.json original."
    if DATASET != "rgb" and not sil.manifest_path(pg.ROOT, DATASET, ONLY_TYPE).exists():
        sil.build(pg.ROOT, DATASET, ONLY_TYPE)  # usa data/cache; só baixa sprites ausentes
    df, norm = sil.load(pg.ROOT, DATASET, ONLY_TYPE)
    if ONLY_TYPE:
        display(sil.type_summary(df, ONLY_TYPE))  # o que ainda varia com um único tipo
    if DATASET != "rgb":
        display(Image.open(df.iloc[0].path).resize((128, 128), Image.Resampling.NEAREST))
EVALUATION_CASES = sil.evaluation_cases(df, norm, ONLY_TYPE)
display(df.groupby("split").agg(imagens=("id", "size"), familias=("family", "nunique")))
display(
    df[df.split == "train"]
    .types.map(lambda t: "+".join(t))
    .value_counts()
    .to_frame("frequencia")
)
display(
    pd.DataFrame(
        [
            dict(caso=l, tipos="+".join(t), **dict(zip(pg.ATTRS, a)))
            for l, t, a in EVALUATION_CASES
        ]
    )
)
""")

md(
    """## A/B/C preservadas e desenho de D
A: BCE, concatenação e BatchNorm comum. B: hinge + projeção + CBN. C: B + mismatch 0,5.
A/B/C mantêm pooling médio, projeção dividida por sqrt(dim) e deslocamento 8.
D parte de B (sem mismatch): pooling por soma e projeção sem divisão, deslocamento 4,
ruído gaussiano sigma=0,1 nos atributos padronizados, exclusivamente durante treino.
Tipos não recebem ruído; G e D recebem a mesma condição perturbada. EMA e largura 48 ficam iguais.
D1 muda apenas o discriminador; D2 adiciona deslocamento 4; D acrescenta jitter.
D1s mantém sqrt(dim); D3k usa tipos + HP/ataque/altura/peso (sem jitter); D_shift2 compara
com D reduzindo somente deslocamento 4→2. Nunca altere v2.augment por monkey patch.
D combina intervenções: use os passos intermediários para atribuir efeitos.
Ruído/máscara enfraquecem a identificação pela condição, mas não garantem diversidade."""
)

code("""def run_training(name, seed, epochs):
    assert torch.cuda.is_available(), "Treino real exige GPU; smoke test separado."
    folder = BASE_OUT / f"{name}_v2_seed{seed}"
    model, folder = v2.train(
        df,
        norm,
        name=name,
        seed=seed,
        epochs=epochs,
        resume=(folder / "last.pt").exists(),
        **TRAIN_ARGS,
    )
    del model
    torch.cuda.empty_cache()
    display(v2.training_diagnostics(folder))
    return folder


RUN_ABC = False  # novos treinos ou continuação, mesmo orçamento nas três configurações
if RUN_ABC:
    for seed in SEEDS:
        for name in ["A", "B", "C"]:
            run_training(name, seed, FINAL_EPOCHS)
# epochs é o TOTAL; a retomada v2 não restaura RNG e não equivale numericamente a execução contínua.
""")

md(
    """## D, etapa 1: alterar o discriminador antes do aumento
Novo diretório D1; não retome pesos de B como se fosse o mesmo experimento.
Compare em orçamento pareado com B: d_loss <1,5, d_real, d_fake e seu gap, junto das imagens.
Hinge não tem máximo 2 e o limiar 1,5 não é critério universal de sucesso.
C tem uma parcela adicional de mismatch: compare também d_adv_loss nas novas execuções."""
)

code("""RUN_D1 = False
if RUN_D1:
    folder = run_training("D1", SEEDS[0], PILOT_EPOCHS)
    display(Image.open(folder / f"samples_{PILOT_EPOCHS:04d}.png"))
# Apenas registre diagnóstico; não reduza aumento nesta etapa.
""")

md(
    """## D, etapa 2: só depois inspecionar deslocamento 4
Marque INSPECTED_D1 após inspecionar curvas/grades de D1. D2 começa do zero em outra pasta.
Compare D1 e D2 com mesma semente, épocas e demais parâmetros. Espelhamento p=0,5 continua."""
)

code("""INSPECTED_D1 = False
RUN_D2 = False
if RUN_D2:
    assert INSPECTED_D1 and (BASE_OUT / f"D1_v2_seed{SEEDS[0]}/last.pt").exists()
    folder = run_training("D2", SEEDS[0], PILOT_EPOCHS)
    display(Image.open(folder / f"samples_{PILOT_EPOCHS:04d}.png"))
""")

md("""## D, etapa 3: jitter pequeno e alternativas separadas
D adiciona sigma 0,1 aos atributos padronizados de D2. Não perturbe atributos na geração.
D3k é alternativa de redução de atributos, não cumula jitter. A máscara é aplicada em G/D
no treino e na geração; uma intervenção em speed removido deve ter efeito zero por construção.
D_shift2 e D1s são opcionais, com diretórios próprios, sem alterar A/B/C.""")

code("""INSPECTED_D2 = False
RUN_D = False
if RUN_D:
    assert INSPECTED_D2 and (BASE_OUT / f"D2_v2_seed{SEEDS[0]}/last.pt").exists()
    folder = run_training("D", SEEDS[0], PILOT_EPOCHS)
    display(Image.open(folder / f"samples_{PILOT_EPOCHS:04d}.png"))
RUN_OPTIONAL_VARIANTS = False
OPTIONAL_VARIANTS = ["D3k", "D_shift2"]
if RUN_OPTIONAL_VARIANTS:
    assert INSPECTED_D2
    for name in OPTIONAL_VARIANTS:
        run_training(name, SEEDS[0], PILOT_EPOCHS)
RUN_D_FULL = False
if RUN_D_FULL:
    assert INSPECTED_D2 and (BASE_OUT / f"D_v2_seed{SEEDS[0]}/last.pt").exists()
    for seed in SEEDS:
        run_training("D", seed, FINAL_EPOCHS)
""")

md("""## D_ac — classificador auxiliar de tipos (AC-GAN), para reforçar o condicionamento
Motivação: nas avaliações de 800 épocas o tipo pedido muda sobretudo a cor, pouco a forma.
D_ac é D com UMA mudança (`aux_types=1.0`): o discriminador ganha uma segunda saída com
18 logits que classifica os tipos da imagem.
- D aprende essa classificação só com sprites **reais** (perda BCE multi-rótulo).
  Classificar falsas no D, como no AC-GAN original, tende a reduzir a diversidade.
- G recebe uma perda extra quando a imagem gerada não é classificada com os tipos pedidos.
- A saída adversarial, a projeção e todo o resto de D ficam iguais; D, A, B e C e seus checkpoints não mudam.

Piloto: 100 épocas, mesma seed de D, comparado com `D/checkpoint_0100.pt`. O controle D100
precisa existir; não compare D_ac100 com D800.
Critério: na validação, a diferença de F1 entre pedidos corretos e embaralhados do
classificador **independente** (não a cabeça auxiliar do próprio D, que seria circular)
deve aumentar sem derrubar a diversidade (`vary_z_fixed_c`, diversidade grossa).
Risco conhecido: AC-GAN pode gerar imagens "fáceis de classificar" e pouco variadas.
Se a diversidade cair muito, registre como resultado negativo; não aumente o peso às cegas.
`history.csv` ganha `d_aux_loss` e `g_aux_loss`.""")

code("""RUN_D_AC = False  # piloto de 100 épocas
if RUN_D_AC:
    control = BASE_OUT / f"D_v2_seed{SEEDS[0]}/checkpoint_{PILOT_EPOCHS:04d}.pt"
    assert control.exists(), f"Falta o controle D na época {PILOT_EPOCHS}: {control}"
    folder = run_training("D_ac", SEEDS[0], PILOT_EPOCHS)
    display(Image.open(folder / f"samples_{PILOT_EPOCHS:04d}.png"))
    display(pd.read_csv(folder / "history.csv")[["epoch", "d_aux_loss", "g_aux_loss"]].tail())
INSPECTED_D_AC = False  # marque após validar D_ac100 contra D100
RUN_D_AC_FULL = False
if RUN_D_AC_FULL:
    assert INSPECTED_D_AC and (BASE_OUT / f"D_ac_v2_seed{SEEDS[0]}/last.pt").exists()
    for seed in SEEDS:
        run_training("D_ac", seed, FINAL_EPOCHS)
""")

md("""## Modelo principal 96×96: D × D_ac × D_ac_cut
Com `DATASET="gray96"` (ou `"rgb96"`), os passos D1→D2→D já foram decididos em 64 e não se
repetem. Treina do zero, na MESMA pasta, para cada seed de `SEEDS`:
- **D** (melhor em 64);
- **D_ac** = D + classificador auxiliar de tipos (em rgb96: +0,02 na diferença de F1, mesma diversidade);
- **D_ac_cut** = D_ac + cutout 0,3 (um quadrado de ~29 px apagado em reais e falsas antes de D).
  Em rgb96 a separação d_real − d_fake cresceu da época 60 até a 800: D decorava os 719 sprites.
Mesma largura, lote, EMA e deslocamento em todos. Checkpoints a cada
50 épocas: o `checkpoint_0100.pt` serve de piloto e o `checkpoint_0800.pt` de modelo final.
Diferenças esperadas em relação a 64, por construção:
- o gerador começa em 6×6; o discriminador termina em 6×6 (36 posições em vez de 16). Com
  `pool="sum"` (D), a soma cresce cerca de 2,25×: observe `d_loss`/`gap` nas curvas;
- `max_shift` continua em pixels (4 em D): proporcionalmente, o aumento fica menor que em 64;
- diversidade grossa é sempre medida em 8×8, comparável com 64; RMSE é por pixel.
Critério (validação): diversidade (`vary_z_fixed_c`, diversidade grossa) **e** diferença de F1
entre pedidos corretos e embaralhados do classificador independente. Se D_ac ganhar F1 mas
colapsar a diversidade, registre como resultado negativo.

Ordem: seed por seed (a primeira de `SEEDS` completa todos os modelos antes da próxima), para que um
resultado comparável exista cedo mesmo se a sessão cair.""")

code("""RUN_96 = False
MODELS_96 = ["D", "D_ac", "D_ac_cut"]  # cada um muda UMA coisa em relação ao anterior
EPOCHS_96 = FINAL_EPOCHS  # total; 100 basta para um piloto rápido
if RUN_96:
    assert DATASET in NATIVE96, "Esta seção exige DATASET='gray96' ou 'rgb96'."
    for seed in SEEDS:
        for name in MODELS_96:
            folder = run_training(name, seed, EPOCHS_96)
            display(Image.open(folder / f"samples_{EPOCHS_96:04d}.png"))
""")

md("""## Experimento E — somente tipos, com controle B
E_tipos é B com attr_keep=[]: mesmos parâmetros e arquitetura física, oito atributos
zerados em G/D no treino e na geração. Tipos multi-hot permanecem ativos. Não há jitter.
Não é D com vários ajustes: compare B×E no MESMO checkpoint100/mesma seed (44 nesta revisão), largura48,
batch32, EMA, learning rates e deslocamento8. B800 não precisa ser treinada novamente.
A tabela de multiplicidade usa só treino e mostra quantos exemplos compartilham c.
E começa do zero em outra pasta. RUN_TYPES_ONLY_PILOT=False evita gasto automático.
Nenhum embedding extra é acrescentado: as projeções aprendidas já existem.""")

code("""TYPES_BASE = "B"
TYPES_VARIANT = "E_tipos"
TYPES_SEED = 44
TYPES_EPOCHS = 100
RUN_TYPES_ONLY_PILOT = False

display(
    pd.DataFrame(
        [
            dict(config="B: tipos + atributos", **ev.condition_multiplicity(df)),
            dict(
                config="E: somente tipos",
                **ev.condition_multiplicity(df, active_attrs=[]),
            ),
        ]
    )
)
assert v2.CONFIGS[TYPES_VARIANT] == {**v2.CONFIGS[TYPES_BASE], "attr_keep": []}


def types_baseline_checkpoint():
    path = (
        BASE_OUT
        / f"{TYPES_BASE}_v2_seed{TYPES_SEED}"
        / f"checkpoint_{TYPES_EPOCHS:04d}.pt"
    )
    assert (
        path.exists()
    ), f"Falta o controle B na época {TYPES_EPOCHS}: {path}. Não use B800 para comparar com E100."
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["epoch"] == TYPES_EPOCHS and ck["seed"] == TYPES_SEED
    assert ck["config"] == v2.CONFIGS[TYPES_BASE], "O controle deve ser a B original."
    signature = ck["signature"]
    import hashlib

    expected_hash = hashlib.sha256(
        df.sort_values("id").to_json(orient="records").encode()
    ).hexdigest()
    assert (
        signature["data_hash"] == expected_hash and ck["norm"] == norm
    ), "Use o mesmo snapshot e normalização do controle."
    for key in ["width", "batch", "lr_g", "lr_d", "ema_decay"]:
        assert (
            signature[key] == TRAIN_ARGS[key]
        ), f"Hiperparâmetro diferente do controle: {key}"
    return path


if RUN_TYPES_ONLY_PILOT:
    control = types_baseline_checkpoint()
    print("Controle existente, sem retreino:", control)
    folder = run_training(TYPES_VARIANT, TYPES_SEED, TYPES_EPOCHS)
    display(Image.open(folder / f"samples_{TYPES_EPOCHS:04d}.png"))
""")

md(
    """## Diagnóstico de z — sem treinar a GAN
Esta etapa carrega EMA em eval; não atualiza pesos ou buffers e não usa o teste.
1. same_z_same_c: entradas repetidas devem repetir a imagem.
2. vary_z_fixed_c: mesma condição, variando apenas z; avaliar variação estrutural, não ruído.
3. vary_types_fixed_z: mesmo z/atributos, mudando tipos; efeito não comprova semântica.
4. vary_attrs_fixed_z: muda atributos numéricos; em E o efeito deve ser zero pela máscara.
A condição fixa vem de um exemplo de TREINO com os tipos escolhidos: é um diagnóstico,
não prova de generalização. O mesmo exemplo e os mesmos z são usados nos modelos.
Pode rodar primeiro só B100: modelos ausentes são avisados e não são inventados.
Pastas existentes são preservadas; a proveniência precisa coincidir para reutilização."""
)

code("""RUN_LATENT_DIAGNOSTIC = False
LATENT_MODELS = [
    "B",
    "D1",
    "D2",
    "D",
    "E_tipos",
    "D_ac",
]  # opcionais: A/C, sempre com o mesmo orçamento; ausentes são apenas avisados
LATENT_EPOCH = 100
LATENT_TRAINING_SEED = 44
LATENT_SEED = 2026
LATENT_SAMPLES = 16
FIXED_TYPES = [ONLY_TYPE] if ONLY_TYPE else ["water"]  # precisa existir no treino
if RUN_LATENT_DIAGNOSTIC:
    import hashlib

    candidates = df[
        (df.split == "train") & df.types.map(lambda t: sorted(t) == sorted(FIXED_TYPES))
    ].sort_values("id")
    assert not candidates.empty, "Escolha tipos que existam no treino."
    example = candidates.iloc[0]
    fixed_attrs = example[pg.ATTRS].to_numpy(float)
    alternative_types = [
        list(t)
        for t in df[df.split == "train"].types.map(tuple).value_counts().head(4).index
    ]
    diagnostic_rows = []
    for name in LATENT_MODELS:
        checkpoint = (
            BASE_OUT
            / f"{name}_v2_seed{LATENT_TRAINING_SEED}"
            / f"checkpoint_{LATENT_EPOCH:04d}.pt"
        )
        if not checkpoint.exists():
            print("Não executado; checkpoint ausente:", checkpoint)
            continue
        provenance = dict(
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            train_condition_id=int(example.id),
            types=FIXED_TYPES,
            attrs=list(map(float, fixed_attrs)),
            latent_seed=LATENT_SEED,
            n=LATENT_SAMPLES,
            comparison_types=alternative_types,
        )
        tag = (
            f"{name}_seed{LATENT_TRAINING_SEED}_epoch{LATENT_EPOCH:04d}_latent{LATENT_SEED}_"
            + "+".join(FIXED_TYPES)
        )
        report = BASE_OUT / "latent_diagnostics" / tag
        if report.exists():
            assert (
                report / "provenance.json"
            ).exists(), "Diagnóstico incompleto: preserve a pasta e use outro destino."
            assert (
                json.loads((report / "provenance.json").read_text(encoding="utf8"))
                == provenance
            ), "Diagnóstico existente é de outras entradas/pesos."
            diagnostic = json.loads(
                (report / "latent_diagnostic.json").read_text(encoding="utf8")
            )
        else:
            model = v2.load_generator(checkpoint)
            diagnostic = ev.latent_diagnostic(
                model,
                report,
                FIXED_TYPES,
                fixed_attrs,
                norm,
                seed=LATENT_SEED,
                n=LATENT_SAMPLES,
                comparison_types=alternative_types,
            )
            (report / "provenance.json").write_text(
                json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf8"
            )
            del model
        print(name, diagnostic)
        diagnostic_rows.append(
            dict(
                model=name,
                epoch=LATENT_EPOCH,
                latent_rmse=diagnostic["varying_z_pairwise_rgb_rmse"],
                coarse_rmse=diagnostic["varying_z_pairwise_coarse_rmse"],
                repeat_error=diagnostic["same_inputs_max_abs"],
                numeric_effect=diagnostic["numeric_change_fixed_z_max_abs"],
            )
        )
        for image in [
            "same_z_same_c.png",
            "vary_z_fixed_c.png",
            "vary_types_fixed_z.png",
            "vary_attrs_fixed_z.png",
        ]:
            print(name, image)
            display(Image.open(report / image))
    if diagnostic_rows:
        display(pd.DataFrame(diagnostic_rows))
# Distâncias maiores podem significar ruído; nunca declarar vencedor apenas pelo número.
else:
    print(
        "Diagnóstico não executado. Para avaliar os checkpoints existentes, ative RUN_LATENT_DIAGNOSTIC nesta célula."
    )
""")

md("""## Descobrir execuções e inspecionar antes de avaliar
Dados e checkpoints históricos são preservados. Não compare épocas 100 e 800 como
se tivessem o mesmo orçamento. Só checkpoints salvos permitem avaliar uma época histórica.
Padrão atual: B/D1/D2/D, seed44, checkpoint100. Depois do piloto D_ac, use ["D", "D_ac"] para a comparação pareada. EVALUATION_SEEDS controla a avaliação, independentemente de SEEDS dos treinos.
""")

code("""CONFIGURATIONS = ["B", "D1", "D2", "D"]
EVALUATION_SEEDS = [44]
SELECTED_CHECKPOINT = (
    "checkpoint_0100.pt"  # ou checkpoint_0800.pt, escolhido só na validação
)
runs = {
    (name, seed): BASE_OUT / f"{name}_v2_seed{seed}"
    for name in CONFIGURATIONS
    for seed in EVALUATION_SEEDS
    if (BASE_OUT / f"{name}_v2_seed{seed}" / SELECTED_CHECKPOINT).exists()
}
for key, folder in runs.items():
    ck = torch.load(
        folder / SELECTED_CHECKPOINT, map_location="cpu", weights_only=False
    )
    history = pd.read_csv(folder / "history.csv")
    window = history[history.epoch.between(ck["epoch"] - 19, ck["epoch"])]
    print(
        key,
        "checkpoint da época",
        ck["epoch"],
        "| histórico salvo:",
        len(history),
        "épocas",
    )
    # Janela das 20 épocas que terminam NO checkpoint avaliado, não na cauda do histórico.
    print(
        f"  épocas {int(window.epoch.min())}-{int(window.epoch.max())}:",
        dict(
            d_loss=round(float(window.d_loss.mean()), 4),
            g_loss=round(float(window.g_loss.mean()), 4),
            d_real=round(float(window.d_real.mean()), 4),
            d_fake=round(float(window.d_fake.mean()), 4),
            gap=round(float((window.d_real - window.d_fake).mean()), 4),
        ),
    )
    display(Image.open(folder / f'samples_{ck["epoch"]:04d}.png'))
if runs:
    display(
        v2.plot_curves(
            list(runs.values()),
            save=BASE_OUT / f"comparison_curves_{Path(SELECTED_CHECKPOINT).stem}.png",
        )
    )
expected_runs = {(name, seed) for name in CONFIGURATIONS for seed in EVALUATION_SEEDS}
missing_runs = expected_runs - set(runs)
print("Procurando em:", BASE_OUT.resolve())
print("Checkpoints encontrados:", len(runs), "/", len(expected_runs))
if missing_runs:
    print("Faltam checkpoints para:", sorted(missing_runs))
    for name, seed in sorted(missing_runs):
        folder = BASE_OUT / f"{name}_v2_seed{seed}"
        saved = sorted(p.name for p in folder.glob("checkpoint_*.pt"))
        print(
            f"  {folder}: pasta {'existe' if folder.exists() else 'NÃO existe'};",
            "checkpoints salvos:",
            saved[-3:] or "nenhum",
        )
    if not BASE_OUT.exists() or not any(BASE_OUT.iterdir()):
        print(
            "  outputs_v2_ema vazio/ausente: confira USE_DRIVE e execute a célula de ambiente antes."
        )
print("Esta célula só localiza os modelos; a avaliação é ativada na próxima seção.")
""")

md(
    """## Classificador de tipos treinado do zero
CNN pequena com RGB como único input, 18 logits multi-label, BCE com pesos calculados
só no treino. Trinta épocas; menor BCE na validação escolhe a época; limiar fixo 0,5.
Teste não treina nem calibra a sonda. Compare F1 micro/macro e Brier em reais de validação
com a previsão constante da frequência de treino. Se a sonda for fraca, não interprete
seu resultado em geradas como evidência semântica. Ela pode reconhecer sobretudo cor."""
)

code("""RUN_VALIDATION = False
TYPE_EPOCHS = 30
classifier = None
if RUN_VALIDATION:
    assert runs, (
        f"Nenhum {SELECTED_CHECKPOINT} encontrado em {BASE_OUT.resolve()}. "
        "Veja a saída da célula de localização acima e confira se o Drive está montado."
    )
    assert not missing_runs, f"Faltam checkpoints declarados: {sorted(missing_runs)}"
    classifier = ev.train_type_classifier(
        df,
        norm,
        BASE_OUT / "type_classifier_seed2026",
        epochs=TYPE_EPOCHS,
        seed=2026,
        reuse=True,
    )
    display(
        json.loads(
            (BASE_OUT / "type_classifier_seed2026/metrics_real_val.json").read_text(
                encoding="utf8"
            )
        )
    )
else:
    print(
        "Validação não executada. Ative RUN_VALIDATION=True aqui e execute também a célula de avaliação seguinte."
    )
""")

md(
    """## Referências reais, geração, condicionamento e vizinhos
Reais de validação→treino usam o mesmo banco e RMSE das geradas→treino; não há autovizinho.
Reporte diversidade global dos reais e por tipos exatos quando houver pelo menos dois.
Global mistura tipos e não é um alvo direto para uma única condição. RMSE usa RGB [-1,1].
A galeria e os vizinhos permanecem brutos; o classificador compara pedidos corretos e
embaralhados. Baixa distância não prova cópia; alta distância não demonstra originalidade."""
)

code("""validation_results = []
if RUN_VALIDATION:
    import hashlib

    for (name, seed), folder in runs.items():
        checkpoint = folder / SELECTED_CHECKPOINT
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = v2.load_generator(checkpoint)
        report = folder / f"validation_{Path(SELECTED_CHECKPOINT).stem}_analysis_v3"
        report.mkdir(exist_ok=True)
        metrics = pg.evaluate(
            model,
            report,
            df,
            norm,
            split="val",
            type_classifier=classifier,
            evaluation_cases=EVALUATION_CASES,
        )
        metrics["model"] = name
        metrics["seed"] = seed
        metrics["epoch"] = ck["epoch"]
        validation_results.append(metrics)
        (report / "provenance.json").write_text(
            json.dumps(
                dict(
                    checkpoint=str(checkpoint),
                    checkpoint_sha256=hashlib.sha256(
                        checkpoint.read_bytes()
                    ).hexdigest(),
                    epoch=ck["epoch"],
                    config=ck["config"],
                ),
                indent=2,
            )
        )
        display(metrics)
        display(
            json.loads((report / "real_reference_val.json").read_text(encoding="utf8"))
        )
        display(json.loads((report / "types_val.json").read_text(encoding="utf8")))
        for image in ["gallery_val.png", "neighbors_val.png", "real_neighbors_val.png"]:
            display(Image.open(report / image))
    comparison = pd.concat(validation_results, ignore_index=True)
    # Um arquivo por checkpoint: avaliar a época 800 não apaga a comparação da época 100.
    comparison.to_csv(
        BASE_OUT / f"comparison_val_{Path(SELECTED_CHECKPOINT).stem}.csv", index=False
    )
    # Não trate condições distintas como réplicas de sementes. Para dispersão entre sementes:
    per_seed = comparison.groupby(["model", "seed"])[
        ["diversity_coarse", "nearest_train_rmse"]
    ].mean()
    display(per_seed.groupby("model").agg(["mean", "std"]))
else:
    print(
        "Sem novos relatórios: RUN_VALIDATION está False. Não é necessário ativar treinamento para avaliar."
    )
""")

md("""## Varredura de checkpoints — a época escolhida só pela validação
Para a primeira seed de `EVALUATION_SEEDS`, mede em cada checkpoint salvo (a cada 50 épocas):
diversidade dentro da condição (galeria padronizada), RMSE ao treino, fração de amostras de
condições de validação mais próximas do treino que o próprio sprite reservado, concentração no
vizinho de treino mais comum e diferença de F1 de tipos (pedidos − embaralhados).
Em rgb96 (D, seed 44), parar antes **não** melhorava a diversidade (1,7 na época 100; 3,3 na 800)
e a atração pelo treino já existia na época 50: o checkpoint 800 foi mantido.
Saídas: `sweep_<modelo>_seed<seed>.csv` e `sweep_seed<seed>.png` em `BASE_OUT`.""")

code("""RUN_CHECKPOINT_SWEEP = False
if RUN_CHECKPOINT_SWEEP:
    import matplotlib.pyplot as plt

    seed0 = EVALUATION_SEEDS[0]
    sweeps = {}
    for name in CONFIGURATIONS:
        out = BASE_OUT / f"sweep_{name}_seed{seed0}.csv"
        if out.exists():
            sweeps[name] = pd.read_csv(out)
            continue
        sweeps[name] = gal.checkpoint_sweep(
            BASE_OUT / f"{name}_v2_seed{seed0}", df, norm,
            conditions=gal.standard_conditions(df), classifier=classifier,
        )
        sweeps[name].to_csv(out, index=False)
    columns = [c for c in ["diversidade_condicao", "frac_mais_perto_que_real", "frac_vizinho_mais_comum", "f1_diferenca"]
               if all(c in s for s in sweeps.values())]
    fig, axes = plt.subplots(1, len(columns), figsize=(4.2 * len(columns), 3.4), squeeze=False)
    for ax, column in zip(axes[0], columns):
        for name, s in sweeps.items():
            ax.plot(s.epoch, s[column], marker="o", ms=3, label=name)
        ax.set_title(column, fontsize=9)
        ax.set_xlabel("época")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(BASE_OUT / f"sweep_seed{seed0}.png", dpi=140)
    display(fig)
    for name, s in sweeps.items():
        print(name)
        display(s.round(3))
""")

md("""## Galeria padronizada — mesmas condições e mesmo z para todos os modelos
O professor não definiu condições comuns; usamos uma lista fixa, derivada só do TREINO:
os **18 tipos puros**, as 6 combinações duplas **mais frequentes**, 6 combinações **raras**
(uma ocorrência no treino) e 6 combinações **ausentes** do treino entre tipos bem
representados. Atributos = mediana do treino para aqueles tipos. 8 amostras por condição,
z fixo (seed 2026) e igual em todos os modelos, para comparar lado a lado.
Saídas em `<modelo>/galeria_padrao_<checkpoint>/`: `galeria_tipos.png`,
`galeria_combinacoes.png`, `memorizacao_mais_proximas.png` (amostra mais próxima do treino ×
sprite real), `metricas_galeria.csv` e `condicoes.csv`.""")

code("""RUN_STANDARD_GALLERY = False
STANDARD_CONDITIONS = gal.standard_conditions(df)
display(gal.conditions_table(STANDARD_CONDITIONS))
if RUN_STANDARD_GALLERY:
    assert runs, "Execute a célula de localização dos checkpoints antes."
    for (name, seed), folder in runs.items():
        out = folder / f"galeria_padrao_{Path(SELECTED_CHECKPOINT).stem}"
        if out.exists():
            print("Já existe, preservada:", out)
            continue
        model = v2.load_generator(folder / SELECTED_CHECKPOINT)
        metrics = gal.standard_gallery(model, out, df, norm, STANDARD_CONDITIONS, classifier=classifier)
        print(name, seed)
        display(metrics.groupby("group")[metrics.columns[3:]].mean(numeric_only=True).round(3))
        for image in ["galeria_tipos.png", "galeria_combinacoes.png", "memorizacao_mais_proximas.png"]:
            display(Image.open(out / image))
        del model
""")

md("""## Condições de pokémon reservados — o modelo segue condições que não viu?
Para cada sprite da VALIDAÇÃO, gera 4 amostras com a condição dele (tipos + atributos reais)
e compara com o sprite real, que nunca entrou no treino. Mede: diversidade, distância ao treino
(a gerada fica mais perto do treino do que o próprio real? sinal de memorização), F1 de tipos
com pedido correto × embaralhado. No teste final, o mesmo é feito com o TESTE.
Saídas em `<modelo>/condicoes_reservadas_val_<checkpoint>/`.""")

code("""RUN_HELDOUT_CONDITIONS = False
heldout_results = []
if RUN_HELDOUT_CONDITIONS:
    assert runs, "Execute a célula de localização dos checkpoints antes."
    for (name, seed), folder in runs.items():
        out = folder / f"condicoes_reservadas_val_{Path(SELECTED_CHECKPOINT).stem}"
        if out.exists():
            summary = json.loads((out / "resumo_val.json").read_text(encoding="utf8"))
        else:
            model = v2.load_generator(folder / SELECTED_CHECKPOINT)
            summary = gal.heldout_conditions(model, out, df, norm, "val", classifier=classifier)
            del model
        heldout_results.append(dict(model=name, seed=seed, **{k: v for k, v in summary.items() if not isinstance(v, str)}))
        display(Image.open(out / "painel_val.png"))
    heldout_table = pd.DataFrame(heldout_results)
    heldout_table.to_csv(BASE_OUT / f"comparison_heldout_val_{Path(SELECTED_CHECKPOINT).stem}.csv", index=False)
    display(heldout_table)
    display(heldout_table.groupby("model").agg(["mean", "std"]).round(3))
""")

md("""## Avaliação humana às cegas — coerência, pixel art, artefatos, aparência de sprite
Gera, para a primeira seed de `EVALUATION_SEEDS`, 24 imagens de cada modelo de `CONFIGURATIONS`
(condições da galeria padronizada) misturadas com 24 sprites reais de VALIDAÇÃO, embaralhadas e
numeradas. Cada avaliador preenche uma cópia de `avaliacao_MODELO.csv` (notas 1–5) olhando
`pagina_XX.png`, sem abrir a chave. Depois, coloque `avaliacao_<nome>.csv` na pasta e ative
`RUN_BLIND_SUMMARY`. Os reais servem de teto: se um modelo receber notas parecidas, é bom sinal.""")

code("""RUN_BLIND_SHEET = False
RUN_BLIND_SUMMARY = False
BLIND_DIR = BASE_OUT / f"avaliacao_cega_{Path(SELECTED_CHECKPOINT).stem}"
if RUN_BLIND_SHEET:
    seed0 = EVALUATION_SEEDS[0]
    models = {
        name: v2.load_generator(BASE_OUT / f"{name}_v2_seed{seed0}" / SELECTED_CHECKPOINT)
        for name in CONFIGURATIONS
    }
    gal.blind_sheet(models, BLIND_DIR, df, norm, conditions=STANDARD_CONDITIONS)
    print("Folhas em", BLIND_DIR.resolve())
    display(Image.open(BLIND_DIR / "pagina_01.png"))
    del models
if RUN_BLIND_SUMMARY:
    filled = sorted(p.name for p in BLIND_DIR.glob("avaliacao_*.csv") if p.name != "avaliacao_MODELO.csv")
    assert filled, (
        "PARADA DE PROPÓSITO: a avaliação humana às cegas ainda não foi preenchida.\\n"
        f"Em {BLIND_DIR.resolve()}:\\n"
        "  1. cada avaliador copia avaliacao_MODELO.csv para avaliacao_<seu_nome>.csv;\\n"
        "  2. dá notas inteiras de 1 a 5 nos 4 critérios olhando pagina_01..04.png (sem abrir a chave);\\n"
        "  3. salva o CSV nessa pasta e executa o notebook de novo.\\n"
        "Nada do conjunto de teste foi usado."
    )
    print("Planilhas encontradas:", filled)
    display(gal.blind_summary(BLIND_DIR))
""")

md("""## Avaliação controlada B × E_tipos — mesmos tipos, checkpoint e orçamento
Depois do piloto, ative RUN_TYPES_ONLY_VALIDATION. Usa B100 e E100 da mesma seed,
o mesmo snapshot e z. Não altera o plano padrão de A/B/C/D: este relatório é separado.
Aqui são avaliadas só comum/rara/combinação ausente, igualmente para B e E. Intervenções
HP/speed seriam repetições da mesma condição efetiva em E e não contam como diversidade.
A CNN de tipos é treinada do zero/reutilizada; a seleção usa somente validação.
Para E, uma geração personalizada pode usar v2.type_only_condition(['fire']) sem
fornecer stats, altura ou peso. Isso vale para o modelo E, não para os demais.
Não incluir automaticamente E no teste final: primeiro congele escolha e orçamento.""")

code("""RUN_TYPES_ONLY_VALIDATION = False
if RUN_TYPES_ONLY_VALIDATION:
    import hashlib

    control = types_baseline_checkpoint()
    variant = (
        BASE_OUT
        / f"{TYPES_VARIANT}_v2_seed{TYPES_SEED}"
        / f"checkpoint_{TYPES_EPOCHS:04d}.pt"
    )
    assert variant.exists(), "Execute o piloto E antes de comparar."
    base_ck = torch.load(control, map_location="cpu", weights_only=False)
    variant_ck = torch.load(variant, map_location="cpu", weights_only=False)
    assert variant_ck["config"] == v2.CONFIGS[TYPES_VARIANT]
    assert variant_ck["epoch"] == base_ck["epoch"] == TYPES_EPOCHS
    for key in [
        "data_hash",
        "norm",
        "width",
        "batch",
        "seed",
        "lr_g",
        "lr_d",
        "ema_decay",
    ]:
        assert (
            variant_ck["signature"][key] == base_ck["signature"][key]
        ), f"Comparação não controlada: {key}"
    classifier = ev.train_type_classifier(
        df,
        norm,
        BASE_OUT / "type_classifier_seed2026",
        epochs=TYPE_EPOCHS,
        seed=2026,
        reuse=True,
    )
    shared_cases = [
        case
        for case in EVALUATION_CASES
        if case[0] in ["comum", "rara", "combinacao_ausente"]
    ]
    summary = []
    for name, checkpoint in [(TYPES_BASE, control), (TYPES_VARIANT, variant)]:
        model = v2.load_generator(checkpoint)
        report = (
            checkpoint.parent
            / f"validation_types_only_checkpoint_{TYPES_EPOCHS:04d}_analysis_v3"
        )
        metrics = pg.evaluate(
            model,
            report,
            df,
            norm,
            split="val",
            type_classifier=classifier,
            evaluation_cases=shared_cases,
        )
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        (report / "provenance.json").write_text(
            json.dumps(
                dict(
                    checkpoint_sha256=hashlib.sha256(
                        checkpoint.read_bytes()
                    ).hexdigest(),
                    model=name,
                    seed=TYPES_SEED,
                    epoch=TYPES_EPOCHS,
                    config=ck["config"],
                    case_labels=[c[0] for c in shared_cases],
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        types_result = json.loads(
            (report / "types_val.json").read_text(encoding="utf8")
        )
        summary.append(
            dict(
                model=name,
                seed=TYPES_SEED,
                epoch=TYPES_EPOCHS,
                diversity_coarse=float(metrics.diversity_coarse.mean()),
                nearest_train_rmse=float(metrics.nearest_train_rmse.mean()),
                generated_micro_f1=types_result["generated"]["micro_f1"],
                shuffled_micro_f1=types_result["shuffled_requests"]["micro_f1"],
                real_val_micro_f1=types_result["real_heldout"]["micro_f1"],
            )
        )
        display(metrics)
        display(types_result)
        for image in ["gallery_val.png", "neighbors_val.png", "real_neighbors_val.png"]:
            display(Image.open(report / image))
        if name == TYPES_VARIANT:
            c = v2.type_only_condition(["fire"]).repeat(16, 1)
            z = torch.randn(16, model.z, generator=torch.Generator().manual_seed(2026))
            with torch.no_grad():
                samples = model(z, c)
            pg.save_grid(samples, report / "custom_fire_types_only.png")
            display(Image.open(report / "custom_fire_types_only.png"))
        del model
    comparison_types = pd.DataFrame(summary)
    comparison_types.to_csv(
        BASE_OUT
        / f"comparison_types_only_seed{TYPES_SEED}_epoch{TYPES_EPOCHS:04d}.csv",
        index=False,
    )
    display(comparison_types)
# Qualidade, diversidade e condicionamento devem ser discutidos juntos; não basta maior F1/RMSE.
""")

md(
    """## Decisão e teste final (desativado)
Preencha DECISION com arquitetura, checkpoint, épocas, sementes, análise de validação e limitações.
Finalize comparação pareada antes de acessar teste. Salve o registro e os hashes antes da avaliação.
Não declare ausência de memorização; descreva evidências e vieses. Não reajuste pelo teste."""
)

code("""FINAL_TEST = False
DECISION = ""
if FINAL_TEST:
    import hashlib

    if classifier is None:  # validação já feita em sessão anterior: reusa a CNN de tipos salva
        assert (BASE_OUT / "type_classifier_seed2026/best.pt").exists(), "Rode a validação antes do teste."
        classifier = ev.train_type_classifier(
            df, norm, BASE_OUT / "type_classifier_seed2026", epochs=TYPE_EPOCHS, seed=2026, reuse=True
        )
    assert len(DECISION.strip()) >= 40
    expected = {(name, seed) for name in CONFIGURATIONS for seed in EVALUATION_SEEDS}
    assert set(runs) == expected, "Complete o conjunto declarado antes do teste."
    frozen = []
    for key, folder in runs.items():
        ck = torch.load(
            folder / SELECTED_CHECKPOINT, map_location="cpu", weights_only=False
        )
        assert ck["epoch"] == FINAL_EPOCHS, "Compare orçamentos iguais antes do teste."
        frozen.append(
            dict(
                model=key[0],
                seed=key[1],
                epoch=ck["epoch"],
                checkpoint=SELECTED_CHECKPOINT,
                sha256=hashlib.sha256(
                    (folder / SELECTED_CHECKPOINT).read_bytes()
                ).hexdigest(),
            )
        )
    record = dict(
        decision=DECISION,
        models=frozen,
        classifier_sha256=hashlib.sha256(
            (BASE_OUT / "type_classifier_seed2026/best.pt").read_bytes()
        ).hexdigest(),
    )
    path = BASE_OUT / "decision_before_test.json"
    if path.exists():
        assert (
            json.loads(path.read_text(encoding="utf8")) == record
        ), "Preserve a decisão já congelada."
    else:
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8"
        )
    for key, folder in runs.items():
        model = v2.load_generator(folder / SELECTED_CHECKPOINT)
        report = folder / f"test_{Path(SELECTED_CHECKPOINT).stem}_analysis_v3"
        display(
            pg.evaluate(
                model,
                report,
                df,
                norm,
                split="test",
                type_classifier=classifier,
                evaluation_cases=EVALUATION_CASES,
            )
        )
        heldout = folder / f"condicoes_reservadas_test_{Path(SELECTED_CHECKPOINT).stem}"
        if not heldout.exists():
            display(gal.heldout_conditions(model, heldout, df, norm, "test", classifier=classifier))
        display(Image.open(heldout / "painel_test.png"))
else:
    print("Teste final fechado.")
""")

md("""## Relatório e exportação
Preencha RELATORIO.md com as evidências reais. A captura histórica não equivale a novo
experimento D. São cerca de 719 sprites de treino de espécies muito diferentes:
melhorias podem ajudar, mas não há garantia de Pokémon limpos ou visualmente agradáveis.
Salve também o notebook executado. O ZIP contém fontes, manifesto, normalização, EMA,
históricos, classificador, métricas e galerias disponíveis; pode ser grande.""")

code("""EXPORT = False
if EXPORT:
    import shutil

    export = BASE_OUT / "reproduction"
    export.mkdir(exist_ok=True)
    for source in [
        pg.ROOT / "manifest_v2.json",
        pg.ROOT / "normalization_v2.json",
        MANIFEST_PATH,
        pg.ROOT / f"normalization_{DATASET_TAG}.json",
        Path("run_info.json"),
        Path("pokemon_gan.py"),
        Path("pokemon_gan_v2.py"),
        Path("pokemon_evaluation.py"),
        Path("pokemon_silhouette.py"),
        Path("pokemon_native96.py"),
        Path("pokemon_gallery.py"),
        Path("README.md"),
        Path("RELATORIO.md"),
        Path("AVALIACAO.md"),
    ]:
        if source.exists():
            shutil.copy2(source, export / source.name)
    archive = shutil.make_archive(str(BASE_OUT) + "_entrega", "zip", root_dir=BASE_OUT)
    print(archive)
    if IN_COLAB:
        from google.colab import files

        files.download(archive)
""")

nb = dict(
    nbformat=4,
    nbformat_minor=5,
    metadata=dict(
        colab=dict(name="Equipe4_Pokemon_GAN.ipynb"),
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python"),
    ),
    cells=cells,
)
for i, cell in enumerate(cells):
    cell["id"] = f"equipe4-{i:03}"
(NB / "Equipe4_Pokemon_GAN.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf8"
)
print("Notebook organizado:", len(cells), "células")


# ------------------------------------------------------------------
# Cópias prontas. As de 01-02/12/2026 (avaliação 800 e piloto D_ac em 64) foram usadas ou
# substituídas pelo piloto 96 e estão em arquivo/backups/20261202_96px/. O canônico continua desligado.
MUST_STAY_FALSE = [
    "RUN_SMOKE",
    "RUN_ABC",
    "RUN_D1",
    "RUN_D2",
    "RUN_D",
    "RUN_OPTIONAL_VARIANTS",
    "RUN_D_FULL",
    "RUN_D_AC",
    "RUN_D_AC_FULL",
    "RUN_96",
    "RUN_STANDARD_GALLERY",
    "RUN_HELDOUT_CONDITIONS",
    "RUN_CHECKPOINT_SWEEP",
    "RUN_BLIND_SHEET",
    "RUN_BLIND_SUMMARY",
    "RUN_TYPES_ONLY_PILOT",
    "RUN_TYPES_ONLY_VALIDATION",
    "FINAL_TEST",
    "EXPORT",
]
LATENT_MODELS_DEFAULT = """LATENT_MODELS = [
    "B",
    "D1",
    "D2",
    "D",
    "E_tipos",
    "D_ac",
]  # opcionais: A/C, sempre com o mesmo orçamento; ausentes são apenas avisados"""


def configured_copy(base_cells, replacements, must_stay_false):
    """Copia as células, aplica substituições exatas e confere as flags que não podem ligar."""
    import copy
    import re

    variant = copy.deepcopy(base_cells)
    for old, new in replacements:
        hits = [
            c for c in variant if c["cell_type"] == "code" and old in "".join(c["source"])
        ]
        assert len(hits) == 1, f"Substituição ambígua ou ausente: {old!r}"
        text = "".join(hits[0]["source"]).replace(old, new)
        assert text.count(new) == 1
        hits[0]["source"] = text.splitlines(True)
    code_text = "\n".join(
        "".join(c["source"]) for c in variant if c["cell_type"] == "code"
    )
    for flag in must_stay_false:
        found = re.findall(rf"^{flag} = (\w+)", code_text, flags=re.M)
        assert found == ["False"], f"{flag} deveria continuar False: {found}"
    return variant


# Execução final gray96 (03/12/2026): pasta nova com data e hora, D, D_ac e D_ac_cut por 800
# épocas nas seeds 44, 42 e 43, depois validação, varredura de checkpoints, galeria, condições
# reservadas e folhas da avaliação cega. O teste final continua fechado (feito depois, na mesma pasta).
# A cópia rgb96 de 02/12 (já executada) foi para arquivo/backups/20261202_96px/.
# Execução final rgb96 (05/12/2026): mesmo roteiro, colorido, depois dos testes P&B/cinza sem melhoria.
FINAL_96_NAMES = {"gray96": "Equipe4_Pokemon_GAN_final_gray96.ipynb", "rgb96": "Equipe4_Pokemon_GAN_final_rgb96.ipynb"}
FINAL_96_REPLACEMENTS = [
    ("USE_DRIVE = False", "USE_DRIVE = True"),
    (
        "SEEDS = [42, 43, 44]  # se não houver orçamento, use [42] e reporte a limitação",
        "SEEDS = [44, 42, 43]  # 44 primeiro: comparável com as execuções anteriores",
    ),
    ("RUN_96 = False", "RUN_96 = True"),
    ("RUN_LATENT_DIAGNOSTIC = False", "RUN_LATENT_DIAGNOSTIC = True"),
    (LATENT_MODELS_DEFAULT, 'LATENT_MODELS = ["D", "D_ac", "D_ac_cut"]'),
    ("LATENT_EPOCH = 100", "LATENT_EPOCH = 800"),
    ('CONFIGURATIONS = ["B", "D1", "D2", "D"]', 'CONFIGURATIONS = ["D", "D_ac", "D_ac_cut"]'),
    ("EVALUATION_SEEDS = [44]", "EVALUATION_SEEDS = [44, 42, 43]"),
    (
        '"checkpoint_0100.pt"  # ou checkpoint_0800.pt, escolhido só na validação',
        '"checkpoint_0800.pt"  # troque pela época escolhida na varredura, se for o caso',
    ),
    ("RUN_VALIDATION = False", "RUN_VALIDATION = True"),
    ("RUN_CHECKPOINT_SWEEP = False", "RUN_CHECKPOINT_SWEEP = True"),
    ("RUN_STANDARD_GALLERY = False", "RUN_STANDARD_GALLERY = True"),
    ("RUN_HELDOUT_CONDITIONS = False", "RUN_HELDOUT_CONDITIONS = True"),
    ("RUN_BLIND_SHEET = False", "RUN_BLIND_SHEET = True"),
]
FINAL_96_ON = ("RUN_96", "RUN_STANDARD_GALLERY", "RUN_HELDOUT_CONDITIONS", "RUN_BLIND_SHEET", "RUN_CHECKPOINT_SWEEP")
FINAL_96_MUST_STAY_FALSE = [f for f in MUST_STAY_FALSE if f not in FINAL_96_ON]


DATASET_LINE = 'DATASET = "gray96"  # principal: 96x96 nativo em tons de cinza; "rgb96" = colorido; "rgb" = 64 antigo; P&B binário 64: "silhouette", "outline", "lineart"'
LABEL_LINE = 'RUN_LABEL = "gray96"  # descrição curta que vai no nome da pasta: dataset e etapa, ex. gray96_final'
FINAL_96_INTROS = {
    "gray96": ("em preto e branco (tons de cinza)", "03/12/2026", "e converte para tons de cinza", "(em cinza)", ""),
    "rgb96": ("colorida", "05/12/2026", "(coloridos, fundo branco)", "(colorida)",
              "\nModelo escolhido: **D colorido 96, época 800**. Os testes de 04/12 (lineart só de água,\n"
              "silhueta e cinza com todos os tipos) não melhoraram. Esta execução refaz todos os treinos\n"
              "numa pasta nova; a rodada `rgb96_final` de 02/12 continua intacta para comparação.\n"),
}


def build_final_96(base_cells, dataset):
    name = FINAL_96_NAMES[dataset]
    replacements = [
        (DATASET_LINE, f'DATASET = "{dataset}"  # execução final 96x96 nativa'),
        (LABEL_LINE, f'RUN_LABEL = "{dataset}_final"  # descrição curta que vai no nome da pasta'),
    ] + FINAL_96_REPLACEMENTS
    variant = configured_copy(base_cells, replacements, FINAL_96_MUST_STAY_FALSE)
    kind, date, convert, cnn, extra = FINAL_96_INTROS[dataset]
    intro = dict(
        cell_type="markdown",
        metadata={},
        source=f"""## Execução final {kind} 96×96: D × D_ac × D_ac_cut ({date})
Colab Pro com GPU (A100 de preferência). Ambiente de execução → **Executar tudo**.
{extra}
1. Cria `MyDrive/Resultados Pokemons/Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_{dataset}_final`.
2. Baixa os 1025 sprites da PokeAPI em 96×96 sem reescala {convert}.
3. Treina **D**, **D_ac** e **D_ac_cut**, 800 épocas cada, seed 44, depois 42, depois 43
   (9 treinos; a execução colorida levou ~25 min por treino, então contar ~4 h).
4. Diagnóstico de z (seed 44, época 800), CNN de tipos do zero {cnn}, validação dos 9
   modelos, varredura de checkpoints (seed 44), galeria padronizada, condições de pokémon de
   validação e folhas da avaliação às cegas. A localização precisa mostrar **9 / 9**.

**Se a sessão cair:** a primeira célula imprimiu o nome da pasta; cole-o em `RUN_FOLDER` e
execute tudo de novo. O treino retoma de `last.pt`; o que já foi avaliado é preservado.

**Depois:** avaliação às cegas (`avaliacao_cega_checkpoint_0800/`), escolha do modelo e da época
(varredura) e teste final, nesta mesma pasta.
""".splitlines(True),
    )
    variant.insert(1, intro)
    for i, cell in enumerate(variant):
        cell["id"] = f"equipe4-{dataset[0]}96-{i:03}"
    out = dict(nb, cells=variant)
    out["metadata"] = dict(nb["metadata"], colab=dict(name=name))
    ((NB if dataset == "rgb96" else ABL) / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"Cópia da execução final {dataset}:", name, len(variant), "células")


build_final_96(cells, "gray96")
build_final_96(cells, "rgb96")


# Teste final (05/12/2026): decisão congelada pela validação da rodada rgb96_final de 05/12.
# Sem treino nem nova validação: resumo da avaliação às cegas (obrigatório, vem antes) e teste.
FINAL_TEST_NAME = "Equipe4_Pokemon_GAN_teste_final_rgb96.ipynb"
FINAL_TEST_FOLDER = "Equipe4_Pokemon_GAN_20261205_1126_rgb96_final"
FINAL_DECISION = (
    "Modelo final: D (hinge + projeção + CBN + pool sum + max_shift 4 + attr_noise 0,1), colorido 96x96 "
    "nativo, checkpoint EMA da época 800, seeds 44, 42 e 43 (rodada rgb96_final de 05/12/2026). "
    "Validação reservada (147 condições x 4): diversidade grossa D 3,11 ± 0,13 contra D_ac 2,87 ± 0,34 e "
    "D_ac_cut 2,77 ± 0,90 (real 4,75); diferença de F1 de tipos (pedidos - embaralhados) 0,127 ± 0,018, "
    "igual à dos outros (0,128 e 0,134): o classificador auxiliar não melhorou o tipo e deixou a "
    "diversidade instável (D_ac_cut seed 44: 1,84). Época 800 mantida: na varredura (seed 44) 500-600 "
    "ficaram dentro do ruído entre seeds. Testes de ablação de 04/12 (lineart só água, silhueta e cinza "
    "com todos os tipos) foram piores. Limitações: ~69% das amostras ficam mais perto do treino que o "
    "sprite real reservado (atração por exemplos de treino); o tipo age sobretudo na paleta, pouco na "
    "forma; diversidade ~65% da real. D_ac e D_ac_cut são avaliados no teste só como comparação; "
    "nada é reajustado pelo teste."
)
FINAL_TEST_REPLACEMENTS = [
    ("USE_DRIVE = False", "USE_DRIVE = True"),
    (DATASET_LINE, 'DATASET = "rgb96"  # execução final 96x96 nativa'),
    (
        'RUN_FOLDER = None  # None = pasta NOVA com data e hora; para retomar, cole aqui o nome impresso abaixo',
        f'RUN_FOLDER = "{FINAL_TEST_FOLDER}"  # pasta da rodada final; nada é treinado',
    ),
    (
        "SEEDS = [42, 43, 44]  # se não houver orçamento, use [42] e reporte a limitação",
        "SEEDS = [44, 42, 43]",
    ),
    ('CONFIGURATIONS = ["B", "D1", "D2", "D"]', 'CONFIGURATIONS = ["D", "D_ac", "D_ac_cut"]'),
    ("EVALUATION_SEEDS = [44]", "EVALUATION_SEEDS = [44, 42, 43]"),
    (
        '"checkpoint_0100.pt"  # ou checkpoint_0800.pt, escolhido só na validação',
        '"checkpoint_0800.pt"  # escolhido na validação (varredura)',
    ),
    ("RUN_BLIND_SUMMARY = False", "RUN_BLIND_SUMMARY = True  # exige as planilhas preenchidas: avaliação humana antes do teste"),
    ("FINAL_TEST = False", "FINAL_TEST = True"),
    ('DECISION = ""', "DECISION = " + repr(FINAL_DECISION)),
]


def build_final_test(base_cells):
    on = ("RUN_BLIND_SUMMARY", "FINAL_TEST")
    variant = configured_copy(base_cells, FINAL_TEST_REPLACEMENTS, [f for f in MUST_STAY_FALSE if f not in on])
    intro = dict(cell_type="markdown", metadata={}, source=f"""## Teste final — D colorido 96, época 800 (05/12/2026)
Usa a pasta `{FINAL_TEST_FOLDER}`. **Não treina nem refaz a validação.** Executar tudo (GPU ajuda, não é obrigatória).

1. **Antes:** cada avaliador copia `avaliacao_MODELO.csv` para `avaliacao_<nome>.csv` em
   `outputs_v2_ema_rgb96/avaliacao_cega_checkpoint_0800/` e dá as notas olhando `pagina_01` a `pagina_04.png`,
   sem abrir a chave. Sem essas planilhas o notebook para na célula da avaliação cega (de propósito).
2. O notebook resume a avaliação humana (`resumo_avaliacao_humana.csv`, `concordancia_avaliadores.csv`),
   congela a decisão com os hashes dos checkpoints (`decision_before_test.json`) e avalia o **conjunto de
   teste** uma única vez: `test_checkpoint_0800_analysis_v3/` e `condicoes_reservadas_test_checkpoint_0800/`
   em cada um dos 9 modelos.
3. **Não reexecute para "melhorar" o teste.** Se a sessão cair no meio, executar de novo repete a mesma
   avaliação (mesmas sementes, decisão já congelada; o registro não pode mudar).
""".splitlines(True))
    variant.insert(1, intro)
    for i, cell in enumerate(variant):
        cell["id"] = f"equipe4-tf96-{i:03}"
    out = dict(nb, cells=variant)
    out["metadata"] = dict(nb["metadata"], colab=dict(name=FINAL_TEST_NAME))
    (NB / FINAL_TEST_NAME).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print("Teste final rgb96:", FINAL_TEST_NAME, len(variant), "células")


build_final_test(cells)


# ------------------------------------------------------------------
# Teste rápido (04/12/2026): sugestão do professor "só um tipo" + "preto e branco, só a borda",
# em 96 nativo. Notebook enxuto e separado: não mexe nas execuções principais.
LINEART_TEST_NAME = "Equipe4_teste_lineart96_water.ipynb"
SILHOUETTE_TEST_NAME = "Equipe4_teste_silhouette96_todos.ipynb"

LINEART_INTRO = """# Equipe 4 — teste: um tipo só, preto e branco "só a borda" (96×96 nativo)
Teste rápido das sugestões do professor: **base de um tipo só** (água, o maior: 118 sprites de
treino; fogo tem só 47) e **preto e branco, só a borda**. Aqui "borda" é o modo `lineart`:
contorno da silhueta + traços escuros do próprio desenho (luminância ≤ 80), em preto puro sobre
branco. `outline` (só o contorno) e `silhouette` (cheia) também existem: troque `MODE`.

- Sprites 96×96 **sem reescala**, mesma posição dos datasets `rgb96`/`gray96`.
- Partição oficial (`PARTITION_V2`) mantida: o filtro por tipo só remove sprites; nenhum sprite de
  validação ou teste vai para o treino. Normalização dos atributos refeita no treino filtrado.
- Modelo **D** (o melhor das rodadas anteriores), 800 épocas, seeds 44, 42, 43. Com 118 imagens
  cada treino leva poucos minutos.
- Com um tipo só, a posição de água na condição fica sempre em 1: o que varia é o **tipo
  secundário** e os **atributos**. O teste é para **ver como fica**, não para escolher o modelo final.

Colab com GPU → **Executar tudo**. Cria `MyDrive/Resultados Pokemons/Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_lineart96_water_teste`.
Se a sessão cair, cole o nome impresso em `RUN_FOLDER` e execute de novo (o treino retoma)."""

SILHOUETTE_INTRO = """# Equipe 4 — teste: silhueta preenchida, todos os tipos (96×96 nativo)
O teste `lineart` só de água (04/12) colapsou: um único rabisco por seed, para qualquer z e
condição. Duas causas prováveis: **poucos dados** (118 sprites) e **sinal esparso** (traços de 1 px,
~4% da imagem). Este teste ataca as duas: **silhueta preenchida** (máscara alfa ≥ 128, preto sobre
branco; sinal denso) e **todos os tipos** (719 sprites de treino).

- Sprites 96×96 **sem reescala**, mesma posição dos datasets `rgb96`/`gray96`; partição oficial
  (`PARTITION_V2`) e normalização do treino completo, iguais às rodadas principais.
- Modelo **D** (o melhor das rodadas anteriores), 800 épocas, seeds 44, 42, 43.
- Pergunta principal: sem cor nem traço interno, **o tipo muda a forma**? Veja o painel 2
  (mesmo z, tipos diferentes) e o 1 (variando z: formas diferentes ou colapso?).

Colab com GPU → **Executar tudo**. Cria `MyDrive/Resultados Pokemons/Equipe4_Pokemon_GAN_AAAAMMDD_HHMM_silhouette96_todos_teste`.
Se a sessão cair, cole o nome impresso em `RUN_FOLDER` e execute de novo (o treino retoma)."""


GRAY_TEST_NAME = "Equipe4_teste_gray96_todos.ipynb"
GRAY_INTRO = """# Equipe 4 — teste: tons de cinza, todos os tipos (96×96 nativo)
Os testes em preto e branco (`lineart` só de água e `silhouette` com todos os tipos, 04/12) ficaram
ruins: sem os detalhes internos o gerador não tem o que aprender além do contorno. Aqui a imagem é
o **sprite colorido convertido para cinza** (luminância), que mantém olhos, sombras e traços internos.

- Mesmo dataset `gray96` da rodada `gray96_final` (03/12): 719 sprites de treino, partição oficial.
- Modelo **D**, 800 épocas, seeds 44, 42, 43, com os mesmos painéis dos testes P&B (o painel 2 —
  mesmo z, tipos diferentes — é a pergunta principal).
- **Não precisa treinar de novo**: a rodada `gray96_final` já tem esses checkpoints. Para só gerar
  painéis e números, ponha `RUN_FOLDER = "Equipe4_Pokemon_GAN_20261203_1734_gray96_final"` e
  `RUN_TRAIN = False`. Com `RUN_FOLDER = None` treina do zero numa pasta nova.

Colab com GPU → **Executar tudo**."""


def build_bw_test(nb_name, mode, only_type, label, intro, id_prefix):
    global cells
    saved, cells = cells, []
    md(intro)

    code("""import json, os, platform, subprocess, sys
from pathlib import Path

try:
    from google.colab import drive

    IN_COLAB = True
except ImportError:
    IN_COLAB = False
USE_DRIVE = IN_COLAB
RESULTS_FOLDER = "Resultados Pokemons"
RUN_LABEL = "__LABEL__"
RUN_FOLDER = None  # None = pasta nova; para retomar, cole o nome impresso abaixo
START_DIR = globals().get("START_DIR", Path.cwd())
if USE_DRIVE:
    drive.mount("/content/drive")
    results = Path("/content/drive/MyDrive") / RESULTS_FOLDER
else:
    results = START_DIR / RESULTS_FOLDER
if RUN_FOLDER is None and globals().get("RUN_DIR"):
    work = RUN_DIR
elif RUN_FOLDER is None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo("America/Sao_Paulo"))
    work = results / f"Equipe4_Pokemon_GAN_{now:%Y%m%d_%H%M}_{RUN_LABEL}"
    if work.exists():
        work = results / f"Equipe4_Pokemon_GAN_{now:%Y%m%d_%H%M%S}_{RUN_LABEL}"
    work.mkdir(parents=True, exist_ok=False)
else:
    work = results / RUN_FOLDER
    assert work.is_dir(), f"Pasta para retomar não encontrada: {work}"
RUN_DIR = work
os.chdir(RUN_DIR)
print("Pasta desta execução:", RUN_DIR)
print(f"Para retomar: RUN_FOLDER = {RUN_DIR.name!r}")
""".replace("__LABEL__", label))

    md("## Módulos do projeto (mesmo código de `src/`)")
    for name in ["pokemon_gan.py", "pokemon_gan_v2.py", "pokemon_evaluation.py", "pokemon_native96.py"]:
        code(module_cell(name))

    md("## Configuração")
    code("""import importlib
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from PIL import Image
from IPython.display import display
import pokemon_gan as pg, pokemon_gan_v2 as v2, pokemon_evaluation as ev, pokemon_native96 as n96

for module in (pg, v2, ev, n96):
    importlib.reload(module)
MODE = __MODE__  # "lineart" = borda + traços do desenho; "outline" = só o contorno; "silhouette" = cheia
ONLY_TYPE = __ONLY__  # None = todos os tipos; "water" = maior tipo (118 de treino); fogo tem só 47
MODELS = ["D"]  # opcional: acrescente "D_ac_cut" (cutout contra decorar poucos dados)
SEEDS = [44, 42, 43]
EPOCHS = 800
TRAIN_ARGS = dict(width=48, batch=32, lr_g=2e-4, lr_d=2e-4, ema_decay=0.999, sample_every=10, checkpoint_every=50)
TAG = n96.dataset_tag(MODE, ONLY_TYPE)
BASE_OUT = Path(f"outputs_v2_ema_{TAG}")
BASE_OUT.mkdir(exist_ok=True)
pg.OUT = BASE_OUT
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(TAG, "| saídas em", BASE_OUT, "|", platform.python_version(), torch.__version__,
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
if not Path("run_info.json").exists():
    Path("run_info.json").write_text(json.dumps(dict(
        run_folder=Path.cwd().name, label=RUN_LABEL, dataset=TAG, mode=MODE, only_type=ONLY_TYPE,
        models=MODELS, seeds=SEEDS, epochs=EPOCHS, train_args=TRAIN_ARGS,
        python=platform.python_version(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    ), indent=2, ensure_ascii=False), encoding="utf8")


def to_uint8(x):
    # tensor [-1, 1] (N, 3, H, W) -> lista de imagens H x W x 3 uint8
    return list(((x.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy())


def sheet(tiles, ncol=8, scale=2, pad=2):
    # folha de contato com linhas cinza entre as imagens
    h, w = tiles[0].shape[:2]
    tiles = list(tiles) + [np.full_like(tiles[0], 255)] * (-len(tiles) % ncol)
    rows = []
    for i in range(0, len(tiles), ncol):
        row = []
        for t in tiles[i : i + ncol]:
            row += [t, np.full((h, pad, 3), 170, np.uint8)]
        rows += [np.concatenate(row, 1), np.full((pad, (w + pad) * ncol, 3), 170, np.uint8)]
    image = Image.fromarray(np.concatenate(rows, 0))
    return image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
""".replace("__MODE__", repr(mode)).replace("__ONLY__", repr(only_type)))

    md("""## Dados
Baixa os 1025 sprites da PokeAPI (alguns minutos, com cache em `data/cache`), gera a versão
preto e branco de todos e, se `ONLY_TYPE` estiver definido, filtra os que têm esse tipo.
Confira a folha antes de treinar.""")
    code("""df, norm = n96.load_or_collect(pg.ROOT, mode=MODE, only_type=ONLY_TYPE)
display(df.groupby("split").agg(imagens=("id", "size"), familias=("family", "nunique")))
train_df = df[df.split == "train"].sort_values("id")
val_df = df[df.split == "val"].sort_values("id")
if ONLY_TYPE:
    secondary = train_df.types.map(lambda t: "+".join(x for x in t if x != ONLY_TYPE) or f"(só {ONLY_TYPE})")
    display(secondary.value_counts().to_frame("treino"))
else:
    display(train_df.types.map(lambda t: "+".join(t)).value_counts().head(15).to_frame("treino (15 combinações mais comuns)"))
X_TRAIN = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32)).permute(2, 0, 1) / 127.5 - 1
                       for p in train_df.path]).to(DEVICE)
X_VAL = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32)).permute(2, 0, 1) / 127.5 - 1
                     for p in val_df.path]).to(DEVICE)
print("Sprites reais de treino (os 48 primeiros):")
display(sheet(to_uint8(X_TRAIN[:48]), ncol=12))
print("Fração média de pixels pretos:", round(float((X_TRAIN < 0).float().mean()), 3))
""")

    md("## Treino (D, 800 épocas por seed)")
    code("""RUN_TRAIN = True
if RUN_TRAIN:
    assert torch.cuda.is_available(), "Treino exige GPU."
    for seed in SEEDS:
        for name in MODELS:
            folder = BASE_OUT / f"{name}_v2_seed{seed}"
            model, folder = v2.train(df, norm, name=name, seed=seed, epochs=EPOCHS,
                                     resume=(folder / "last.pt").exists(), **TRAIN_ARGS)
            del model
            torch.cuda.empty_cache()
            display(v2.training_diagnostics(folder))
            print(name, "seed", seed, "época", EPOCHS)
            display(Image.open(folder / f"samples_{EPOCHS:04d}.png"))
""")

    md("""## Evolução das amostras fixas
Mesmo z e mesmas condições em todas as épocas (de cima para baixo: 50, 100, 200, 400, 800).
A primeira faixa são os sprites reais dessas condições.""")
    code("""EVOLUTION = [50, 100, 200, 400, 800]
for seed in SEEDS:
    for name in MODELS:
        folder = BASE_OUT / f"{name}_v2_seed{seed}"
        parts = [folder / "reference_real.png"] + [folder / f"samples_{e:04d}.png" for e in EVOLUTION]
        parts = [Image.open(p).convert("RGB") for p in parts if p.exists()]
        if not parts:
            continue
        canvas = Image.new("RGB", (parts[0].width, sum(p.height + 8 for p in parts)), (170, 170, 170))
        y = 0
        for p in parts:
            canvas.paste(p, (0, y))
            y += p.height + 8
        canvas.save(folder / "evolucao.png")
        print(name, "seed", seed)
        display(canvas)
""")

    md("""## Números por época (validação)
Para cada sprite de validação, 4 amostras com a condição dele (z fixo, seed 2026).
- **diversidade**: distância média entre amostras da mesma condição, em 8×8 (como no projeto);
  referência: a mesma medida nos reais de validação.
- **RMSE ao treino**: distância de cada amostra ao sprite de treino mais próximo.
- **mais perto que o real**: fração de amostras mais perto do treino do que o próprio sprite real
  de validação está. Valor alto = atração por exemplos de treino.""")
    code("""@torch.no_grad()
def nearest_train(images):
    d = torch.cdist(images.flatten(1), X_TRAIN.flatten(1)) / images[0].numel() ** 0.5
    best, idx = d.min(1)
    return best, idx


@torch.no_grad()
def evaluate_checkpoint(path, k=4, seed=2026):
    g = v2.load_generator(path, DEVICE)
    conds = torch.stack([pg.condition(r.types, r[pg.ATTRS].to_numpy(float), norm) for _, r in val_df.iterrows()]).to(DEVICE)
    z = torch.randn(len(conds) * k, g.z, generator=torch.Generator().manual_seed(seed)).to(DEVICE)
    fake = g(z, conds.repeat_interleave(k, 0)).view(len(conds), k, *X_VAL.shape[1:])
    diversity = float(np.mean([ev.coarse_diversity(f) for f in fake]))
    gen_rmse, _ = nearest_train(fake.flatten(0, 1))
    real_rmse, _ = nearest_train(X_VAL)
    closer = (gen_rmse.view(len(conds), k) < real_rmse[:, None]).float().mean()
    return dict(diversidade=diversity, rmse_ao_treino=float(gen_rmse.mean()),
                mais_perto_que_real=float(closer), pretos=float((fake < 0).float().mean()))


rows = []
for seed in SEEDS:
    for name in MODELS:
        for epoch in range(100, EPOCHS + 1, 100):
            path = BASE_OUT / f"{name}_v2_seed{seed}" / f"checkpoint_{epoch:04d}.pt"
            if path.exists():
                rows.append(dict(modelo=name, seed=seed, epoca=epoch, **evaluate_checkpoint(path)))
metrics = pd.DataFrame(rows)
metrics.to_csv(BASE_OUT / "metricas_por_epoca.csv", index=False)
real_ref = dict(diversidade_reais_val=ev.coarse_diversity(X_VAL), rmse_reais_val_ao_treino=float(nearest_train(X_VAL)[0].mean()),
                pretos_reais=float((X_TRAIN < 0).float().mean()))
print("Referência real:", {k: round(v, 3) for k, v in real_ref.items()})
display(metrics.round(3))
display(metrics[metrics.epoca == EPOCHS].groupby("modelo")[["diversidade", "rmse_ao_treino", "mais_perto_que_real"]].agg(["mean", "std"]).round(3))
""")

    md("""## Painéis para olhar
Escolha a seed e a época (padrão: 44, 800). Os painéis ficam em `visualizacao_<modelo>_seed<seed>_ep<época>/`.
1. **Variando z** com a condição fixa (um sprite de treino só de água): formas diferentes?
2. **Mesmo z, tipo diferente** (linhas = z; colunas = tipos/combinações; com um tipo só, o secundário).
3. **Mesmo z, atributos de −2 a +2 desvios** (todos juntos): muda tamanho ou forma?
4. **Memorização**: cada amostra (esquerda) e o sprite de treino mais próximo (direita).
5. **Validação**: em cada linha, o sprite real reservado e 4 amostras com a condição dele
   (no máximo 16 sprites de validação, sorteio fixo).""")
    code("""VIS_MODEL, VIS_SEED, VIS_EPOCH = MODELS[0], 44, EPOCHS
FIXED_TYPE = ONLY_TYPE or "water"  # tipo da condição dos painéis 1 e 3
path = BASE_OUT / f"{VIS_MODEL}_v2_seed{VIS_SEED}" / f"checkpoint_{VIS_EPOCH:04d}.pt"
out = BASE_OUT / f"visualizacao_{VIS_MODEL}_seed{VIS_SEED}_ep{VIS_EPOCH:04d}"
out.mkdir(exist_ok=True)
g = v2.load_generator(path, DEVICE)
gen = torch.Generator().manual_seed(2026)
with torch.no_grad():
    base = train_df[train_df.types.map(lambda t: list(t) == [FIXED_TYPE])].iloc[0]
    attrs = base[pg.ATTRS].to_numpy(float)
    c = pg.condition([FIXED_TYPE], attrs, norm).to(DEVICE)
    z = torch.randn(16, g.z, generator=gen).to(DEVICE)
    panel = sheet(to_uint8(g(z, c.repeat(16, 1))), ncol=8)
    panel.save(out / "1_variando_z.png")
    print("1. Variando z; condição de", base["name"], list(base.types))
    display(panel)

    if ONLY_TYPE:
        combos = [[ONLY_TYPE]] + [sorted(t) for t in train_df.types.map(tuple).value_counts().index if len(t) == 2][:5]
    else:  # tipos com formas típicas bem diferentes + a combinação dupla mais comum
        combos = [["water"], ["fire"], ["grass"], ["bug"], ["psychic"], ["rock"], ["ghost"], ["flying", "normal"]]
    zs = z[:4]
    tiles = []
    for zi in zs:
        for t in combos:
            tiles += to_uint8(g(zi[None], pg.condition(t, attrs, norm)[None].to(DEVICE)))
    panel = sheet(tiles, ncol=len(combos))
    panel.save(out / "2_mesmo_z_tipo_secundario.png")
    print("2. Colunas:", ["+".join(t) for t in combos])
    display(panel)

    steps = torch.linspace(-2, 2, 7, device=DEVICE)
    tiles = []
    for zi in zs:
        cs = c.repeat(len(steps), 1)
        cs[:, len(pg.TYPES):] += steps[:, None]
        tiles += to_uint8(g(zi[None].repeat(len(steps), 1), cs))
    panel = sheet(tiles, ncol=len(steps))
    panel.save(out / "3_mesmo_z_atributos.png")
    print("3. Colunas: atributos de -2 a +2 desvios")
    display(panel)

    conds = torch.stack([pg.condition(r.types, r[pg.ATTRS].to_numpy(float), norm) for _, r in train_df.sample(12, random_state=0).iterrows()]).to(DEVICE)
    fake = g(torch.randn(12, g.z, generator=gen).to(DEVICE), conds)
    best, idx = nearest_train(fake)
    tiles = []
    for f, i in zip(to_uint8(fake), idx.tolist()):
        tiles += [f, to_uint8(X_TRAIN[i : i + 1])[0]]
    panel = sheet(tiles, ncol=8)
    panel.save(out / "4_memorizacao.png")
    print("4. Pares amostra | treino mais próximo; RMSE:", [round(float(b), 3) for b in best])
    display(panel)

    show = sorted(np.random.default_rng(0).choice(len(val_df), min(16, len(val_df)), replace=False).tolist())
    tiles = []
    for i in show:
        r = val_df.iloc[i]
        cv = pg.condition(r.types, r[pg.ATTRS].to_numpy(float), norm).to(DEVICE).repeat(4, 1)
        tiles += [to_uint8(X_VAL[i : i + 1])[0]] + to_uint8(g(torch.randn(4, g.z, generator=gen).to(DEVICE), cv))
    panel = sheet(tiles, ncol=5)
    panel.save(out / "5_validacao_real_e_amostras.png")
    print("5. Linhas:", [f"{val_df.iloc[i]['name']} ({'+'.join(val_df.iloc[i].types)})" for i in show])
    display(panel)
del g
""")

    nb_test = dict(nb, cells=cells)
    nb_test["metadata"] = dict(nb["metadata"], colab=dict(name=nb_name))
    for i, cell in enumerate(cells):
        cell["id"] = f"equipe4-{id_prefix}-{i:03}"
    (ABL / nb_name).write_text(json.dumps(nb_test, ensure_ascii=False, indent=1), encoding="utf8")
    print("Teste P&B:", nb_name, len(cells), "células")
    cells = saved


build_bw_test(LINEART_TEST_NAME, "lineart", "water", "lineart96_water_teste", LINEART_INTRO, "la96")
build_bw_test(SILHOUETTE_TEST_NAME, "silhouette", None, "silhouette96_todos_teste", SILHOUETTE_INTRO, "si96")
build_bw_test(GRAY_TEST_NAME, "gray", None, "gray96_todos_teste", GRAY_INTRO, "gr96")
