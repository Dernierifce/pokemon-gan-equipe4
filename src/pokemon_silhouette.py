#!/usr/bin/env python3
"""Equipe 4: variantes do dataset — preto e branco (silhueta, contorno, traço) e base por tipo.

São EXPERIMENTOS EXTRAS. O modelo principal continua sendo RGB com todos os tipos, porque o
enunciado pede condições variadas e combinações raras. Nada do que já foi gerado é alterado:
manifest_v2.json, normalization_v2.json e sprites_v2/ só são lidos.

Modos de imagem (todos 64x64, três canais iguais, só preto 0 e branco 255):
    silhouette  silhueta cheia, a partir da transparência (alfa >= 128);
    outline     só a borda externa e de furos da silhueta (1 pixel, 4-conexa);
    lineart     borda da silhueta + pixels escuros do próprio desenho (traços internos).
Também existe mode="rgb", que só filtra o manifest_v2.json por tipo, sem refazer imagens.

A geometria é a mesma de pokemon_gan.preprocess_sprite (recorte pelo alfa, maior lado 56,
centralizado em 64x64, vizinho mais próximo): sprite colorido e versão P&B ficam alinhados.

A partição treino/validação/teste é SEMPRE herdada do manifest_v2.json. Ela não é sorteada de
novo, nem com --only-type: assim nenhum sprite do teste protegido entra no treino, e os
experimentos extras são comparáveis ao modelo principal.

Saídas (dentro de --root, padrão "data"):
    sprites_<tag>/<id>.png       imagens P&B
    manifest_<tag>.json          mesmas colunas do manifest_v2.json, com novo caminho e hash
    normalization_<tag>.json     média/desvio de log(1+atributos), só no treino do subconjunto
em que <tag> é o modo, ou "<modo>_<tipo>" com --only-type.

Linha de comando (a pasta "data" precisa estar na pasta de trabalho atual):
    python pokemon_silhouette.py counts                          # imagens por tipo e partição
    python pokemon_silhouette.py counts  --only-type fire        # e combinações com fire
    python pokemon_silhouette.py preview                         # original/silhueta/contorno/traço
    python pokemon_silhouette.py build   --mode silhouette
    python pokemon_silhouette.py build   --mode lineart --only-type water

No notebook, DATASET e ONLY_TYPE na célula de configuração escolhem a variante; a célula de
dados chama build() se faltar o manifesto e depois load().
"""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import pokemon_gan as pg

TYPES = pg.TYPES
ATTRS = pg.ATTRS
PREPROCESS_BASE = pg.PREPROCESS
SIZE, FIT = 64, 56
ALPHA_THRESHOLD = 128  # alfa abaixo disso é fundo
DARK_THRESHOLD = 80  # luminância (0-255) máxima de um traço do desenho no modo lineart
MODES = ("silhouette", "outline", "lineart")
SOURCE_MANIFEST = "manifest_v2.json"


# ---------------------------------------------------------------- nomes
def dataset_tag(mode="silhouette", only_type=None):
    """Nome da variante. ("rgb", None) é o dataset principal e não tem tag."""
    if mode not in MODES + ("rgb",):
        raise ValueError(f"mode deve ser um de {MODES + ('rgb',)}")
    if only_type is not None and only_type not in TYPES:
        raise ValueError(f"Tipo desconhecido: {only_type}")
    if mode == "rgb" and only_type is None:
        return ""
    return f"{mode}_{only_type}" if only_type else mode


def manifest_path(root="data", mode="silhouette", only_type=None):
    tag = dataset_tag(mode, only_type)
    return Path(root) / (f"manifest_{tag}.json" if tag else SOURCE_MANIFEST)


# ---------------------------------------------------------------- imagens
def _cache_file(root, url):
    return Path(root) / "cache" / hashlib.sha256(url.encode()).hexdigest()


def fetch_binary(root, url, allow_download=True):
    """Lê o sprite do cache da PokeAPI (mesmo formato de pokemon_gan.fetch); baixa se faltar."""
    path = _cache_file(root, url)
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(f"Sprite ausente do cache: {url}")
        import requests

        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                r = requests.get(url, timeout=40)
                r.raise_for_status()
                path.write_bytes(r.content)
                time.sleep(0.08)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    return path.read_bytes()


def fitted_rgba(raw):
    """Sprite RGBA 64x64 com fundo transparente e a geometria de pokemon_gan.preprocess_sprite."""
    image = Image.open(io.BytesIO(raw)).convert("RGBA")
    box = image.getchannel("A").getbbox()
    if box is None:
        raise ValueError("Sprite completamente transparente")
    image = image.crop(box)
    scale = FIT / max(image.size)
    size = tuple(max(1, round(v * scale)) for v in image.size)
    image = image.resize(size, Image.Resampling.NEAREST)
    canvas = np.zeros((SIZE, SIZE, 4), np.uint8)
    x0, y0 = (SIZE - size[0]) // 2, (SIZE - size[1]) // 2
    canvas[y0 : y0 + size[1], x0 : x0 + size[0]] = np.asarray(image)
    return canvas


def alpha_mask(rgba):
    return rgba[..., 3] >= ALPHA_THRESHOLD


def border(mask):
    """Pixels da máscara com algum vizinho (4-conexo) fora dela: contorno de 1 pixel."""
    p = np.pad(mask, 1, constant_values=False)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def dark_strokes(rgba, threshold=DARK_THRESHOLD):
    """Pixels opacos escuros do desenho (luminância ITU-R 601)."""
    rgb = rgba[..., :3].astype(np.float32)
    luminance = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    return alpha_mask(rgba) & (luminance <= threshold)


def shape(rgba, mode):
    """Máscara booleana do que fica preto em cada modo."""
    mask = alpha_mask(rgba)
    if mode == "silhouette":
        return mask
    if mode == "outline":
        return border(mask)
    if mode == "lineart":
        return border(mask) | dark_strokes(rgba)
    raise ValueError(f"mode deve ser um de {MODES}")


def render(black):
    """Imagem RGB 64x64 em preto (0) e branco (255). Três canais iguais mantêm o pipeline atual."""
    gray = np.where(black, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))


# ---------------------------------------------------------------- partição e normalização
def read_source(root="data"):
    """manifest_v2.json validado: é a única fonte da partição."""
    df = pd.read_json(Path(root) / SOURCE_MANIFEST)
    if "preprocess" not in df or not df.preprocess.eq(PREPROCESS_BASE).all():
        raise ValueError("manifest_v2.json usa pré-processamento antigo; refaça a coleta.")
    if "split" not in df or not df.split.isin(["train", "val", "test"]).all():
        raise ValueError("manifest_v2.json sem partição válida.")
    return df


def filter_type(df, only_type):
    if only_type is None:
        return df.reset_index(drop=True)
    if only_type not in TYPES:
        raise ValueError(f"Tipo desconhecido: {only_type}")
    return df[df.types.map(lambda t: only_type in t)].reset_index(drop=True)


def make_norm(df):
    """Igual a pokemon_gan.prepare: média e desvio de log(1+atributos) só no treino."""
    train = df[df.split == "train"]
    if train.empty:
        raise ValueError("Subconjunto sem imagens de treino.")
    values = np.log1p(train[ATTRS].to_numpy(float))
    return {
        "mean": values.mean(0).tolist(),
        "std": np.maximum(values.std(0), 1e-6).tolist(),
        "types": TYPES,
        "attrs": ATTRS,
    }


def audit(df):
    """Família e grupo nunca em mais de uma partição (herdado do manifest_v2)."""
    for column in ("family", "group"):
        sets = [set(df[df.split == s][column]) for s in ["train", "val", "test"]]
        assert all(
            not sets[i] & sets[j] for i in range(3) for j in range(i)
        ), f"Vazamento entre partições em {column}"


def cross_split_duplicates(df):
    """Imagens idênticas em partições diferentes. Na versão P&B, espécies diferentes podem
    ter a mesma silhueta; isso é reportado, sem mudar a partição protegida."""
    groups = df.groupby("sha256")
    return [
        sorted(zip(g.split, g.id))
        for _, g in groups
        if g.split.nunique() > 1
    ]


def check_split_matches_source(df, root="data"):
    source = read_source(root)[["id", "split"]]
    merged = df[["id", "split"]].merge(source, on="id", suffixes=("", "_v2"))
    if len(merged) != len(df) or not merged.eval("split == split_v2").all():
        raise ValueError("A partição deste manifesto difere do manifest_v2.json.")


# ---------------------------------------------------------------- resumo por tipo
def type_counts(df):
    """Imagens por tipo e partição (sprites com dois tipos contam nos dois)."""
    rows = []
    for t in TYPES:
        s = df[df.types.map(lambda x: t in x)]
        sizes = s.groupby("split").size()
        rows.append(
            dict(
                tipo=t,
                train=int(sizes.get("train", 0)),
                val=int(sizes.get("val", 0)),
                test=int(sizes.get("test", 0)),
                familias_train=int(s[s.split == "train"].family.nunique()),
            )
        )
    return pd.DataFrame(rows).sort_values("train", ascending=False, ignore_index=True)


def type_summary(df, only_type):
    """Com um só tipo, o que ainda varia é o tipo secundário e os atributos."""
    train = df[df.split == "train"]
    combos = train.types.map(
        lambda t: "+".join(x for x in t if x != only_type) or "(sem segundo tipo)"
    )
    return combos.value_counts().rename_axis("tipo_secundario").to_frame("imagens_treino")


def evaluation_cases(df, norm, only_type=None):
    """Plano de avaliação. Sem only_type é exatamente pokemon_gan.evaluation_conditions.
    Com only_type, todos os pedidos contêm esse tipo: comum, rara, combinação ausente e
    variações de HP/speed, com mediana e quantis do treino do subconjunto."""
    if only_type is None:
        return pg.evaluation_conditions(df, norm)
    train = df[df.split == "train"]
    counts = train.types.map(lambda x: "+".join(x)).value_counts()
    common = counts.index[0].split("+")
    rare = counts.index[-1].split("+")
    unseen = next(
        (
            sorted([only_type, t])
            for t in TYPES
            if t != only_type and "+".join(sorted([only_type, t])) not in counts
        ),
        None,
    )
    base = train[ATTRS].median().to_numpy(float)
    cases = [("comum", common, base), ("rara", rare, base)]
    if unseen:
        cases.append(("combinacao_ausente", unseen, base))
    for stat in ["hp", "speed"]:
        for q in [0.1, 0.9]:
            a = base.copy()
            a[ATTRS.index(stat)] = train[stat].quantile(q)
            cases.append((f"{stat}_{q}", common, a))
    return cases


# ---------------------------------------------------------------- comandos
def build(root="data", mode="silhouette", only_type=None, allow_download=True):
    """Gera imagens P&B e manifesto. Não sobrescreve um manifesto existente."""
    if mode not in MODES:
        raise ValueError(f"build só gera modos P&B {MODES}; rgb usa as imagens existentes.")
    root = Path(root)
    tag = dataset_tag(mode, only_type)
    target = manifest_path(root, mode, only_type)
    if target.exists():
        raise FileExistsError(f"{target} já existe; use load() ou apague a variante antes.")
    source = filter_type(read_source(root), only_type)
    if only_type:
        print(f"Filtro de tipo {only_type!r}: {len(source)} sprites")
    folder = root / f"sprites_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, black = [], []
    for _, r in source.iterrows():
        image = render(shape(fitted_rgba(fetch_binary(root, r.sprite_url, allow_download)), mode))
        path = folder / f"{r.id}.png"
        image.save(path)
        row = r.to_dict()
        row.update(
            path=path.as_posix(),
            preprocess=f"{PREPROCESS_BASE}+{mode}",
            sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            source_sha256=r.sha256,
        )
        rows.append(row)
        black.append(float((np.asarray(image)[..., 0] == 0).mean()))
    df = pd.DataFrame(rows)
    audit(df)
    df.to_json(target, orient="records", indent=2)
    norm = make_norm(df)
    (root / f"normalization_{tag}.json").write_text(json.dumps(norm, indent=2))

    print(f"Modo {mode}: {len(df)} imagens em {folder}; partição herdada do manifest_v2.json")
    print(df.groupby("split").agg(imagens=("id", "size"), familias=("family", "nunique")).to_string())
    print(
        f"Fração de pixels pretos: média {np.mean(black):.3f}, "
        f"mín {np.min(black):.3f}, máx {np.max(black):.3f}"
    )
    tiny = [int(i) for i, b in zip(df.id, black) if b * SIZE * SIZE < 20]
    if tiny:
        print("ATENÇÃO: menos de 20 pixels pretos (confira à mão):", tiny)
    duplicated = int(df.duplicated("sha256", keep=False).sum())
    if duplicated:
        print(f"{duplicated} sprites têm imagem idêntica a outro sprite nesta variante.")
    crossing = cross_split_duplicates(df)
    if crossing:
        print(
            f"ATENÇÃO: {len(crossing)} imagens idênticas em partições diferentes "
            "(partição mantida; relate como limitação):",
            crossing[:10],
        )
    return df, norm


def load(root="data", mode="silhouette", only_type=None):
    """Substitui pd.read_json(manifest) + pokemon_gan.prepare(df) no notebook. Retorna (df, norm).
    mode="rgb" com only_type filtra o dataset colorido sem gerar imagens novas."""
    root = Path(root)
    tag = dataset_tag(mode, only_type)
    if not tag:
        raise ValueError("Dataset principal: use pd.read_json + pokemon_gan.prepare.")
    if mode == "rgb":
        df = filter_type(read_source(root), only_type)
    else:
        path = manifest_path(root, mode, only_type)
        if not path.exists():
            raise FileNotFoundError(f"{path} não existe: rode build() antes.")
        df = pd.read_json(path)
        if not df.preprocess.eq(f"{PREPROCESS_BASE}+{mode}").all():
            raise ValueError("O manifesto não corresponde ao modo pedido; refaça o build.")
        check_split_matches_source(df, root)
    missing = [p for p in df.path if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} imagens ausentes, por exemplo {missing[0]}. "
            f'A pasta "{root.name}" precisa estar na pasta de trabalho atual.'
        )
    audit(df)
    norm = make_norm(df)
    (root / f"normalization_{tag}.json").write_text(json.dumps(norm, indent=2))
    return df, norm


def preview(root="data", n=24, columns=12, scale=3, allow_download=True):
    """Folha de contato: original, silhueta, contorno e traço, para olhar antes de decidir."""
    root = Path(root)
    source = read_source(root)
    picks = source.iloc[np.linspace(0, len(source) - 1, n).astype(int)]
    tiles = []
    for _, r in picks.iterrows():
        rgba = fitted_rgba(fetch_binary(root, r.sprite_url, allow_download))
        original = Image.open(r.path).convert("RGB")
        tiles.append([original] + [render(shape(rgba, m)) for m in MODES])
    rows = []
    for start in range(0, len(tiles), columns):
        block = tiles[start : start + columns]
        for k in range(len(MODES) + 1):
            line = [np.asarray(t[k]) for t in block]
            line += [np.full((SIZE, SIZE, 3), 255, np.uint8)] * (columns - len(block))
            rows.append(np.concatenate(line, axis=1))
        rows.append(np.full((6, columns * SIZE, 3), 200, np.uint8))
    sheet = Image.fromarray(np.concatenate(rows, axis=0))
    sheet = sheet.resize((sheet.width * scale, sheet.height * scale), Image.Resampling.NEAREST)
    out = root / "preview_silhouette.png"
    sheet.save(out)
    print("Linhas de cada bloco: original, silhueta, contorno, traço.  Arquivo:", out)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["counts", "preview", "build"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--mode", choices=MODES, default="silhouette")
    ap.add_argument("--only-type", choices=TYPES, default=None, help="experimento extra: só este tipo")
    ap.add_argument("--n", type=int, default=24, help="quantidade de sprites no preview")
    ap.add_argument("--no-download", action="store_true", help="falha se um sprite não estiver no cache")
    a = ap.parse_args()
    if a.command == "counts":
        source = read_source(a.root)
        print(type_counts(source).to_string(index=False))
        if a.only_type:
            print()
            print(type_summary(filter_type(source, a.only_type), a.only_type).to_string())
    elif a.command == "preview":
        preview(a.root, a.n, allow_download=not a.no_download)
    else:
        build(a.root, a.mode, a.only_type, allow_download=not a.no_download)


if __name__ == "__main__":
    main()
