#!/usr/bin/env python3
"""Equipe 4: dataset principal em 96x96 nativo, baixado direto da PokeAPI (https://pokeapi.co/api/v2).

Para cada espécie 1..1025:
    GET https://pokeapi.co/api/v2/pokemon/{id}/          tipos, atributos, URL do sprite
    GET https://pokeapi.co/api/v2/pokemon-species/{id}/  cadeia evolutiva (família)
    GET sprites.front_default                            PNG 96x96 com fundo transparente
O endereço do PNG é o que a própria API devolve em sprites.front_default (repositório
PokeAPI/sprites); nada vem de cópias antigas do Drive.

Pré-processamento NATIVE96 (sem redimensionar):
    * transparência composta sobre fundo branco (como no pipeline 64);
    * a figura (recorte pelo alfa) é colada no centro de uma tela 96x96 com deslocamento
      inteiro: todo pixel do sprite original vira exatamente um pixel da imagem;
    * nenhum vizinho-mais-próximo, nenhuma escala: o tamanho relativo entre espécies é mantido.
Modo "gray" (preto e branco em tons de cinza): a mesma imagem convertida para luminância
(ITU-R 601: 0,299 R + 0,587 G + 0,114 B), repetida nos três canais para que redes e avaliação
não mudem. Fundo continua branco (255). Os dois modos usam o mesmo cache de downloads.
Modos binários (preto e branco puro, sugestão do professor "só a borda"), na mesma geometria:
    "silhouette"  silhueta cheia (alfa >= 128);
    "outline"     só a borda de 1 pixel da silhueta (4-vizinhos);
    "lineart"     borda da silhueta + traços escuros do próprio desenho (luminância <= 80).
Mesmos limiares de pokemon_silhouette (64); aqui sem reescala.
Base por tipo (ONLY_TYPE): filter_type() mantém só sprites com o tipo, sem mudar a partição;
a normalização é recalculada no treino filtrado (load_or_collect(..., only_type=...)).
Se algum sprite tiver figura maior que 96 px (não esperado), a coleta para e lista os ids.

A partição treino/validação/teste é a do manifest_v2.json (719/147/159), embutida abaixo
em PARTITION_V2. Ela nunca é sorteada de novo: nenhum sprite do teste protegido entra no
treino, e os resultados de 96 são comparáveis aos de 64.

Saídas (dentro de --root, padrão "data"):
    cache/                    respostas brutas da API e PNGs originais (mesmo formato de pokemon_gan.fetch)
    sprites_<tag>/<id>.png    imagens 96x96 (tag = rgb96 ou gray96)
    manifest_<tag>.json       mesmas colunas do manifest_v2.json + medidas do sprite original
    normalization_<tag>.json  média/desvio de log(1+atributos), só no treino
    preview_<tag>.png         folha de contato para conferência visual

Linha de comando:
    python pokemon_native96.py collect --root data     # baixa (com cache) e monta o dataset
    python pokemon_native96.py collect --limit 30      # teste rápido com as 30 primeiras espécies
    python pokemon_native96.py collect --mode gray     # versão em tons de cinza
    python pokemon_native96.py collect --mode lineart  # preto e branco: borda + traços do desenho
"""

import argparse
import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

API = "https://pokeapi.co/api/v2"
SIZE = 96
# modo -> (tag dos arquivos, identificador do pré-processamento)
MODES = {
    "rgb": ("rgb96", "native96_white_center_v1"),
    "gray": ("gray96", "native96_gray_v1"),
    "silhouette": ("silhouette96", "native96_silhouette_v1"),
    "outline": ("outline96", "native96_outline_v1"),
    "lineart": ("lineart96", "native96_lineart_v1"),
}
BINARY_MODES = ("silhouette", "outline", "lineart")
ALPHA_THRESHOLD = 128  # alfa abaixo disso é fundo (igual a pokemon_silhouette)
DARK_THRESHOLD = 80  # luminância máxima de um traço do desenho no modo lineart
TAG, PREPROCESS = MODES["rgb"]  # compatibilidade: valores do modo colorido
N_SPECIES = 1025
TYPES = "normal fire water electric grass ice fighting poison ground flying psychic bug rock ghost dragon dark steel fairy".split()
ATTRS = ["hp", "attack", "defense", "special-attack", "special-defense", "speed", "height", "weight"]

# Partição oficial (manifest_v2.json de 30/11/2026, 1025 espécies). Treino = todos os outros ids.
PARTITION_V2 = {
    "val": [
        37, 38, 41, 42, 48, 49, 83, 100, 101, 104, 105, 127, 131, 150, 169, 183, 184, 206,
        222, 234, 244, 251, 255, 256, 257, 280, 281, 282, 298, 322, 323, 324, 327, 338, 349,
        350, 381, 390, 391, 392, 410, 411, 412, 413, 414, 417, 427, 428, 436, 437, 441, 475,
        489, 490, 495, 496, 497, 554, 555, 557, 558, 566, 567, 568, 569, 570, 571, 590, 591,
        595, 596, 624, 625, 627, 628, 631, 646, 649, 659, 660, 686, 687, 690, 691, 703, 707,
        710, 711, 716, 725, 726, 727, 728, 729, 730, 741, 751, 752, 774, 776, 778, 782, 783,
        784, 799, 800, 802, 810, 811, 812, 831, 832, 856, 857, 858, 859, 860, 861, 864, 865,
        872, 873, 876, 880, 884, 899, 909, 910, 911, 926, 927, 938, 939, 946, 947, 948, 949,
        982, 983, 994, 999, 1000, 1002, 1018, 1020, 1021, 1024
    ],
    "test": [
        10, 11, 12, 29, 30, 31, 43, 44, 45, 63, 64, 65, 69, 70, 71, 84, 85, 96, 97, 108,
        109, 110, 122, 140, 141, 152, 153, 154, 155, 156, 157, 182, 185, 191, 192, 207, 231,
        232, 235, 243, 246, 247, 248, 250, 252, 253, 254, 265, 266, 267, 268, 269, 283, 284,
        287, 288, 289, 293, 294, 295, 296, 297, 313, 341, 342, 359, 366, 367, 368, 377, 380,
        385, 387, 388, 389, 396, 397, 398, 431, 432, 434, 435, 438, 439, 447, 448, 459, 460,
        463, 472, 479, 488, 492, 517, 518, 531, 535, 536, 537, 538, 543, 544, 545, 550, 551,
        552, 553, 597, 598, 605, 606, 610, 611, 612, 615, 621, 626, 629, 630, 644, 688, 689,
        702, 704, 705, 706, 720, 747, 748, 759, 760, 767, 768, 786, 794, 795, 813, 814, 815,
        843, 844, 866, 882, 902, 940, 941, 944, 945, 950, 951, 952, 955, 956, 963, 964, 967,
        984, 989, 1004
    ],
}


def split_of(pokemon_id):
    for split, ids in PARTITION_V2.items():
        if pokemon_id in ids:
            return split
    return "train"


def check_partition(df):
    """Falha se o DataFrame tiver alguma espécie fora da partição oficial."""
    expected = df.id.map(split_of)
    wrong = df[df.split != expected]
    if len(wrong):
        raise ValueError(
            f"{len(wrong)} sprites com partição diferente da oficial, ex.: "
            f"{wrong[['id', 'split']].head().to_dict('records')}"
        )


# ---------------------------------------------------------------- download
_session_lock = threading.Lock()
_sessions = {}


def _session():
    import requests

    key = threading.get_ident()
    with _session_lock:
        if key not in _sessions:
            s = requests.Session()
            s.headers["User-Agent"] = "pokemon-gan-coursework/1.0 (python-requests)"
            _sessions[key] = s
        return _sessions[key]


def fetch(root, url, binary=False):
    """GET com cache em root/cache (mesmo nome de arquivo de pokemon_gan.fetch)."""
    import requests

    cache = Path(root) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
        for attempt in range(6):
            try:
                r = _session().get(url, timeout=40)
                r.raise_for_status()
                tmp = path.with_suffix(f".tmp{threading.get_ident()}")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
    raw = path.read_bytes()
    return raw if binary else json.loads(raw)


# ---------------------------------------------------------------- imagem
def _figure(raw):
    """PNG original -> figura RGBA recortada pelo alfa (sem reescala) e o PNG inteiro."""
    image = Image.open(io.BytesIO(raw)).convert("RGBA")
    box = image.getchannel("A").getbbox()
    if box is None:
        raise ValueError("Sprite completamente transparente")
    figure = image.crop(box)
    w, h = figure.size
    if max(w, h) > SIZE:
        raise ValueError(f"Figura {w}x{h} maior que {SIZE}px: exigiria reescala")
    return image, figure


def native_rgba(raw):
    """RGBA 96x96 com fundo TRANSPARENTE e a mesma posição de native_sprite (para os modos binários)."""
    _, figure = _figure(raw)
    w, h = figure.size
    canvas = np.zeros((SIZE, SIZE, 4), np.uint8)
    x0, y0 = (SIZE - w) // 2, (SIZE - h) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = np.asarray(figure)
    return canvas


def border(mask):
    """Pixels da máscara com algum vizinho (4-conexo) fora dela: contorno de 1 pixel."""
    p = np.pad(mask, 1, constant_values=False)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def binary_shape(rgba, mode):
    """Máscara booleana do que fica preto em cada modo binário."""
    mask = rgba[..., 3] >= ALPHA_THRESHOLD
    if mode == "silhouette":
        return mask
    if mode == "outline":
        return border(mask)
    if mode == "lineart":
        luminance = rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        return border(mask) | (mask & (luminance <= DARK_THRESHOLD))
    raise ValueError(f"modo binário deve ser um de {BINARY_MODES}")


def to_binary(rgba, mode):
    """Preto (0) onde binary_shape é verdadeiro, branco (255) no resto; três canais iguais."""
    gray = np.where(binary_shape(rgba, mode), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))


def native_sprite(raw):
    """PNG original -> (RGB 96x96 sem reescala, medidas). Cada pixel original vira um pixel."""
    image, figure = _figure(raw)
    w, h = figure.size
    canvas = Image.new("RGBA", (SIZE, SIZE), "white")
    canvas.alpha_composite(figure, ((SIZE - w) // 2, (SIZE - h) // 2))
    info = dict(
        source_width=image.width,
        source_height=image.height,
        figure_width=w,
        figure_height=h,
        partial_alpha_pixels=int(((np.asarray(figure)[..., 3] > 0) & (np.asarray(figure)[..., 3] < 255)).sum()),
    )
    return canvas.convert("RGB"), info


def to_gray(image):
    """RGB -> tons de cinza por luminância ITU-R 601, três canais iguais (fundo branco continua 255)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = (rgb @ np.array([0.299, 0.587, 0.114], np.float32)).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))


def mode_info(mode):
    if mode not in MODES:
        raise ValueError(f"mode deve ser um de {sorted(MODES)}")
    return MODES[mode]


# ---------------------------------------------------------------- coleta
def _one(root, pokemon_id, mode="rgb"):
    tag, preprocess = mode_info(mode)
    p = fetch(root, f"{API}/pokemon/{pokemon_id}/")
    s = fetch(root, f"{API}/pokemon-species/{pokemon_id}/")
    url = p["sprites"]["front_default"]
    if not url:
        return None, f"{pokemon_id}: sem front_default"
    try:
        raw = fetch(root, url, binary=True)
        image, info = native_sprite(raw)
    except ValueError as e:
        return None, f"{pokemon_id}: {e}"
    if mode == "gray":
        image = to_gray(image)
    elif mode in BINARY_MODES:
        image = to_binary(native_rgba(raw), mode)
    path = Path(root) / f"sprites_{tag}" / f"{pokemon_id}.png"
    image.save(path)
    row = dict(
        id=pokemon_id,
        name=p["name"],
        family=s["evolution_chain"]["url"],
        types=sorted(t["type"]["name"] for t in p["types"]),
        path=path.as_posix(),
        sprite_url=url,
        preprocess=preprocess,
        sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        split=split_of(pokemon_id),
        **info,
    )
    row.update({x["stat"]["name"]: x["base_stat"] for x in p["stats"]})
    row.update(height=p["height"], weight=p["weight"])
    return row, None


def make_norm(df):
    """Igual a pokemon_gan.prepare: média e desvio de log(1+atributos) só no treino."""
    values = np.log1p(df[df.split == "train"][ATTRS].to_numpy(float))
    return {
        "mean": values.mean(0).tolist(),
        "std": np.maximum(values.std(0), 1e-6).tolist(),
        "types": TYPES,
        "attrs": ATTRS,
    }


def audit(df):
    """Família nunca em mais de uma partição; imagens idênticas entre partições são avisadas."""
    sets = [set(df[df.split == s].family) for s in ["train", "val", "test"]]
    leaks = [sets[i] & sets[j] for i in range(3) for j in range(i)]
    if any(leaks):
        raise ValueError(f"Família em mais de uma partição: {sorted(set().union(*leaks))[:5]}")
    crossing = [
        sorted(zip(g.split, g.id)) for _, g in df.groupby("sha256") if g.split.nunique() > 1
    ]
    return crossing


def manifest_path(root="data", mode="rgb"):
    return Path(root) / f"manifest_{mode_info(mode)[0]}.json"


def collect(root="data", limit=N_SPECIES, workers=8, mode="rgb"):
    """Baixa da PokeAPI (com cache) e grava sprites, manifesto e normalização. Retorna (df, norm)."""
    root = Path(root)
    tag, _ = mode_info(mode)
    (root / f"sprites_{tag}").mkdir(parents=True, exist_ok=True)
    from tqdm.auto import tqdm

    ids = list(range(1, limit + 1))
    with ThreadPoolExecutor(workers) as pool:
        results = list(tqdm(pool.map(lambda i: _one(root, i, mode), ids), total=len(ids), desc=f"PokeAPI {tag}"))
    rows = [r for r, _ in results if r is not None]
    problems = [e for _, e in results if e is not None]
    if problems:
        raise ValueError(f"{len(problems)} espécies sem sprite utilizável: {problems[:10]}")
    df = pd.DataFrame(rows)
    check_partition(df)
    crossing = audit(df)
    df.to_json(manifest_path(root, mode), orient="records", indent=2)
    norm = make_norm(df)
    (root / f"normalization_{tag}.json").write_text(json.dumps(norm, indent=2))
    report(df, crossing)
    preview(df, root / f"preview_{tag}.png")
    return df, norm


def load(root="data", mode="rgb"):
    """Lê o manifesto 96 já coletado, confere partição, arquivos e tamanho. Retorna (df, norm)."""
    root = Path(root)
    tag, preprocess = mode_info(mode)
    df = pd.read_json(manifest_path(root, mode))
    if not df.preprocess.eq(preprocess).all():
        raise ValueError("Manifesto com outro pré-processamento; colete de novo em outra pasta.")
    check_partition(df)
    missing = [p for p in df.path if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} imagens ausentes, ex.: {missing[0]}")
    with Image.open(df.path.iloc[0]) as im:
        if im.size != (SIZE, SIZE):
            raise ValueError(f"Imagem {im.size}, esperado {SIZE}x{SIZE}")
    audit(df)
    norm = make_norm(df)
    (root / f"normalization_{tag}.json").write_text(json.dumps(norm, indent=2))
    return df, norm


def dataset_tag(mode="rgb", only_type=None):
    """Nome da variante para pastas de saída, ex.: gray96, lineart96_water."""
    tag = mode_info(mode)[0]
    if only_type is None:
        return tag
    if only_type not in TYPES:
        raise ValueError(f"Tipo desconhecido: {only_type}")
    return f"{tag}_{only_type}"


def filter_type(df, only_type):
    """Só sprites que têm only_type (sozinho ou combinado). A partição de cada sprite não muda."""
    if only_type is None:
        return df
    if only_type not in TYPES:
        raise ValueError(f"Tipo desconhecido: {only_type}")
    out = df[df.types.map(lambda t: only_type in t)].reset_index(drop=True)
    check_partition(out)
    if not (out.split == "train").any():
        raise ValueError(f"Nenhum sprite de treino com o tipo {only_type}")
    return out


def load_or_collect(root="data", workers=8, mode="rgb", only_type=None):
    """Lê (ou baixa) o dataset do modo; com only_type, filtra e refaz a normalização no treino filtrado."""
    if manifest_path(root, mode).exists():
        df, norm = load(root, mode)
    else:
        df, norm = collect(root, workers=workers, mode=mode)
    if only_type is None:
        return df, norm
    df = filter_type(df, only_type)
    norm = make_norm(df)
    (Path(root) / f"normalization_{dataset_tag(mode, only_type)}.json").write_text(json.dumps(norm, indent=2))
    return df, norm


def report(df, crossing=()):
    print(f"{len(df)} sprites {SIZE}x{SIZE} sem reescala; partição herdada do manifest_v2.json")
    print(df.groupby("split").agg(imagens=("id", "size"), familias=("family", "nunique")).to_string())
    side = df[["figure_width", "figure_height"]].max(axis=1)
    print(
        f"Lado maior da figura: mín {side.min()}, mediana {side.median():.0f}, máx {side.max()} px "
        f"(o pipeline 64 esticava/encolhia tudo para 56)"
    )
    odd = df[(df.source_width != SIZE) | (df.source_height != SIZE)]
    if len(odd):
        print(f"{len(odd)} PNGs originais não eram {SIZE}x{SIZE} (figura coube sem reescala):", odd.id.tolist()[:10])
    partial = int((df.partial_alpha_pixels > 0).sum())
    if partial:
        print(f"{partial} sprites têm pixels semitransparentes (compostos sobre branco).")
    duplicated = int(df.duplicated("sha256", keep=False).sum())
    if duplicated:
        print(f"{duplicated} sprites têm imagem idêntica a outro sprite.")
    if crossing:
        print(
            f"ATENÇÃO: {len(crossing)} imagens idênticas em partições diferentes "
            "(partição mantida; relate como limitação):",
            crossing[:10],
        )


def preview(df, out, n=48, columns=12, scale=2):
    picks = df.iloc[np.linspace(0, len(df) - 1, min(n, len(df))).astype(int)]
    tiles = [np.asarray(Image.open(p).convert("RGB")) for p in picks.path]
    tiles += [np.full((SIZE, SIZE, 3), 255, np.uint8)] * (-len(tiles) % columns)
    rows = [np.concatenate(tiles[i : i + columns], 1) for i in range(0, len(tiles), columns)]
    sheet = Image.fromarray(np.concatenate(rows, 0))
    sheet.resize((sheet.width * scale, sheet.height * scale), Image.Resampling.NEAREST).save(out)
    print("Folha de contato:", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["collect"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--limit", type=int, default=N_SPECIES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=sorted(MODES), default="rgb")
    a = ap.parse_args()
    collect(a.root, a.limit, a.workers, a.mode)


if __name__ == "__main__":
    main()
