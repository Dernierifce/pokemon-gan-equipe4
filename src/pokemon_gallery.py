"""Equipe 4: galeria padronizada, condições de pokémon reservados e avaliação humana às cegas.

Nada aqui treina modelos. Todas as escolhas de condição usam só o TREINO; os bancos de
vizinhos usam o treino (memorização) e, quando pedido, a partição reservada (val/test).

standard_conditions(df)          condições comuns a todos os modelos: 18 tipos puros,
                                 combinações frequentes, raras e ausentes no treino
standard_gallery(g, folder, ...)  grades com o MESMO z para todos os modelos + métricas +
                                 painel de memorização (gerada x vizinho real de treino)
heldout_conditions(g, folder, ...) gera com a condição de cada pokémon reservado (val/test)
                                 e compara com o sprite real que ficou fora do treino
blind_sheet(models, folder, ...)  folhas anônimas (modelos + sprites reais de validação) e
                                 planilha para notas 1-5; a chave fica em arquivo separado
blind_summary(folder)            junta as planilhas preenchidas e resume por origem
checkpoint_sweep(run, df, norm)  as mesmas medidas ao longo das épocas salvas, para escolher a
                                 época só pela validação (e mostrar se parar antes ajudaria)
"""

import json
import string
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw

import pokemon_gan as pg
import pokemon_evaluation as ev

TYPES, ATTRS = pg.TYPES, pg.ATTRS
CRITERIA = ["coerencia", "pixel_art", "sem_artefatos", "aparencia_sprite"]
CRITERIA_HELP = {
    "coerencia": "1 = forma sem sentido; 5 = criatura coerente, partes no lugar",
    "pixel_art": "1 = borrado/ruidoso; 5 = pixels nítidos, paleta limitada, contorno de sprite",
    "sem_artefatos": "1 = muitos artefatos (manchas, ruído, cortes); 5 = nenhum artefato",
    "aparencia_sprite": "1 = não parece um sprite de Pokémon; 5 = passaria por um sprite real",
}


# ---------------------------------------------------------------- utilidades
def _key(types):
    return "+".join(sorted(types))


def _to_uint8(images):
    return ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def _grid(rows, labels, out, scale=2, label_width=230, gap=4):
    """rows: lista de tensores [n,3,s,s] em [-1,1]; um rótulo por linha. PNG com fundo branco."""
    s = rows[0].shape[-1]
    n = max(len(r) for r in rows)
    cell = s * scale + gap
    sheet = Image.new("RGB", (label_width + n * cell, len(rows) * cell + gap), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (row, label) in enumerate(zip(rows, labels)):
        y = gap + i * cell
        for k, line in enumerate(str(label).split("\n")[:4]):
            draw.text((6, y + 4 + 13 * k), line, fill=(0, 0, 0))
        for j, img in enumerate(_to_uint8(row)):
            tile = Image.fromarray(img.permute(1, 2, 0).numpy())
            tile = tile.resize((s * scale, s * scale), Image.Resampling.NEAREST)
            sheet.paste(tile, (label_width + j * cell, y))
    sheet.save(out)
    return out


def _train_bank(df, norm):
    rows = df[df.split == "train"].reset_index(drop=True)
    images = torch.stack([x for x, _ in pg.Sprites(rows, norm)])
    return rows, images


def _nearest(images, bank):
    flat = images.flatten(1)
    d = torch.cdist(flat, bank.flatten(1)) / flat.shape[1] ** 0.5
    return d.min(1)


# ---------------------------------------------------------------- condições padronizadas
def standard_conditions(df, n_frequent=6, n_rare=6, n_absent=6):
    """Lista fixa de condições, derivada só do treino. Atributos = mediana do treino dos
    sprites com esses tipos (ou com algum deles; senão a mediana global)."""
    train = df[df.split == "train"]
    combos = train.types.map(_key).value_counts()
    single = {t: int(train.types.map(lambda x: t in x).sum()) for t in TYPES}
    global_median = train[ATTRS].median().to_numpy(float)

    def attrs_for(types):
        both = train[train.types.map(lambda x: all(t in x for t in types))]
        if len(both) == 0:
            both = train[train.types.map(lambda x: any(t in x for t in types))]
        return both[ATTRS].median().to_numpy(float) if len(both) else global_median

    def row(group, types):
        return dict(
            group=group,
            label=f"{group}: {_key(types)}",
            types=sorted(types),
            attrs=attrs_for(types),
            train_count=int(combos.get(_key(types), 0)),
        )

    out = [row("tipo", [t]) for t in TYPES]
    duals = combos[combos.index.str.contains(r"\+")]
    out += [row("frequente", k.split("+")) for k in duals.index[:n_frequent]]
    rare = sorted(duals[duals == 1].index)
    if rare:
        picks = np.linspace(0, len(rare) - 1, min(n_rare, len(rare))).round().astype(int)
        out += [row("rara", rare[i].split("+")) for i in sorted(set(picks))]
    absent = [
        (min(single[a], single[b]), a, b)
        for i, a in enumerate(TYPES)
        for b in TYPES[i + 1 :]
        if _key([a, b]) not in combos
    ]
    # combinações ausentes entre tipos bem representados: o modelo conhece as partes
    absent.sort(key=lambda x: (-x[0], x[1], x[2]))
    out += [row("ausente", [a, b]) for _, a, b in absent[:n_absent]]
    return out


def conditions_table(conditions):
    return pd.DataFrame(
        [
            dict(grupo=c["group"], tipos=_key(c["types"]), exemplos_treino=c["train_count"],
                 **dict(zip(ATTRS, np.round(c["attrs"], 1))))
            for c in conditions
        ]
    )


# ---------------------------------------------------------------- galeria padronizada
@torch.no_grad()
def standard_gallery(g, folder, df, norm, conditions=None, n=8, seed=2026, classifier=None):
    """Mesmo z e mesmas condições para qualquer modelo: as galerias são comparáveis lado a lado."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} já existe; preserve-a e use outra pasta.")
    folder.mkdir(parents=True)
    conditions = conditions or standard_conditions(df)
    device = next(g.parameters()).device
    was_training = g.training
    g.eval()
    z = torch.randn(n, g.z, generator=torch.Generator().manual_seed(seed)).to(device)
    train_rows, bank = _train_bank(df, norm)
    images, records = [], []
    try:
        for c in conditions:
            cond = pg.condition(c["types"], c["attrs"], norm).to(device).repeat(n, 1)
            x = g(z, cond).cpu()
            images.append(x)
            nearest = _nearest(x, bank)
            rec = dict(
                group=c["group"],
                types=_key(c["types"]),
                train_count=c["train_count"],
                diversity_coarse=ev.coarse_diversity(x),
                nearest_train_rmse_mean=float(nearest.values.mean()),
                nearest_train_rmse_min=float(nearest.values.min()),
                nearest_train_id=int(train_rows.iloc[int(nearest.indices[nearest.values.argmin()])].id),
            )
            if classifier is not None:
                p = ev.classify(classifier, x)
                req = torch.tensor([t in c["types"] for t in TYPES])
                rec["prob_tipos_pedidos"] = float(p[:, req].mean())
                rec["prob_outros_tipos"] = float(p[:, ~req].mean())
                rec["acerta_todos_tipos"] = float((p[:, req] >= 0.5).all(1).float().mean())
            records.append(rec)
    finally:
        g.train(was_training)
    metrics = pd.DataFrame(records)
    metrics.to_csv(folder / "metricas_galeria.csv", index=False)
    conditions_table(conditions).to_csv(folder / "condicoes.csv", index=False)
    torch.save(dict(z=z.cpu(), images=torch.stack(images), conditions=conditions), folder / "galeria.pt")

    def label(c, r):
        extra = f"\ndiv {r['diversity_coarse']:.2f}  viz {r['nearest_train_rmse_mean']:.2f}"
        if "prob_tipos_pedidos" in r:
            extra += f"\np(tipo) {r['prob_tipos_pedidos']:.2f}"
        return f"{c['types'][0]}" + (f"+{c['types'][1]}" if len(c["types"]) > 1 else "") + \
            f"  ({c['group']}, treino={c['train_count']})" + extra

    labels = [label(c, r) for c, r in zip(conditions, records)]
    tipos = [i for i, c in enumerate(conditions) if c["group"] == "tipo"]
    combos = [i for i, c in enumerate(conditions) if c["group"] != "tipo"]
    _grid([images[i] for i in tipos], [labels[i] for i in tipos], folder / "galeria_tipos.png")
    if combos:
        _grid([images[i] for i in combos], [labels[i] for i in combos], folder / "galeria_combinacoes.png")

    # memorização: em cada condição, a amostra MAIS próxima do treino ao lado do vizinho real
    pairs, pair_labels = [], []
    for c, x, r in zip(conditions, images, records):
        nearest = _nearest(x, bank)
        j = int(nearest.values.argmin())
        pairs.append(torch.stack([x[j], bank[int(nearest.indices[j])]]))
        pair_labels.append(
            f"{_key(c['types'])}\nRMSE {float(nearest.values[j]):.3f}\nreal: id {r['nearest_train_id']}"
        )
    _grid(pairs, pair_labels, folder / "memorizacao_mais_proximas.png", label_width=170)
    (folder / "LEIA.txt").write_text(
        "galeria_tipos.png e galeria_combinacoes.png: cada linha é uma condição, cada coluna um z fixo "
        f"(seed {seed}, igual para todos os modelos). div = diversidade grossa (8x8); viz = RMSE médio "
        "até o sprite de treino mais próximo ([-1,1]); p(tipo) = probabilidade média que a CNN de tipos "
        "dá aos tipos pedidos. memorizacao_mais_proximas.png: em cada condição, a amostra mais próxima "
        "do treino (esquerda) e esse sprite real (direita). RMSE baixo pede inspeção visual; não prova cópia.\n",
        encoding="utf8",
    )
    return metrics


# ---------------------------------------------------------------- pokémon reservados
@torch.no_grad()
def heldout_conditions(g, folder, df, norm, split="val", n=4, seed=2026, classifier=None, panel=24):
    """Para cada sprite da partição reservada, gera n amostras com a SUA condição (tipos +
    atributos) e compara com ele. Mede: o modelo segue condições que não viu em treino?
    copia o treino? O sprite real nunca entra na geração."""
    if split not in ("val", "test"):
        raise ValueError("split deve ser 'val' ou 'test'")
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} já existe; preserve-a e use outra pasta.")
    folder.mkdir(parents=True)
    device = next(g.parameters()).device
    was_training = g.training
    g.eval()
    held = df[df.split == split].reset_index(drop=True)
    reals = torch.stack([x for x, _ in pg.Sprites(held, norm)])
    conds = torch.stack([c for _, c in pg.Sprites(held, norm)])
    train_rows, bank = _train_bank(df, norm)
    gen = torch.Generator().manual_seed(seed)
    out, rows = [], []
    try:
        for i in range(len(held)):
            z = torch.randn(n, g.z, generator=gen).to(device)
            x = g(z, conds[i : i + 1].to(device).repeat(n, 1)).cpu()
            out.append(x)
    finally:
        g.train(was_training)
    images = torch.stack(out)  # [N, n, 3, s, s]
    flat = images.flatten(0, 1)
    nearest = _nearest(flat, bank)
    real_nearest = _nearest(reals, bank)
    to_real = (images - reals[:, None]).flatten(2).pow(2).mean(2).sqrt()  # [N, n]
    for i, r in held.iterrows():
        k = slice(i * n, (i + 1) * n)
        rows.append(
            dict(
                id=int(r.id), name=r["name"], types=_key(r.types),
                diversity_coarse=ev.coarse_diversity(images[i]),
                gen_to_own_real_rmse=float(to_real[i].mean()),
                gen_nearest_train_rmse=float(nearest.values[k].mean()),
                real_nearest_train_rmse=float(real_nearest.values[i]),
            )
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(folder / f"condicoes_{split}.csv", index=False)
    summary = dict(
        split=split,
        sprites=len(held),
        samples_per_condition=n,
        diversity_coarse_mean=float(metrics.diversity_coarse.mean()),
        gen_nearest_train_rmse_mean=float(metrics.gen_nearest_train_rmse.mean()),
        real_nearest_train_rmse_mean=float(metrics.real_nearest_train_rmse.mean()),
        frac_gen_closer_to_train_than_real_is=float(
            (metrics.gen_nearest_train_rmse < metrics.real_nearest_train_rmse).mean()
        ),
        caveat="Gerada mais próxima do treino que o próprio real reservado sugere atração por exemplos de treino; inspecione o painel.",
    )
    if classifier is not None:
        requested = conds[:, : len(TYPES)].repeat_interleave(n, 0)
        p = ev.classify(classifier, flat)
        shuffled = requested[torch.randperm(len(requested), generator=torch.Generator().manual_seed(seed))]
        summary["types_generated"] = ev.type_scores(p, requested)["micro_f1"]
        summary["types_shuffled_requests"] = ev.type_scores(p, shuffled)["micro_f1"]
        summary["types_real_heldout"] = ev.type_scores(ev.classify(classifier, reals), conds[:, : len(TYPES)])["micro_f1"]
    (folder / f"resumo_{split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    torch.save(dict(ids=held.id.tolist(), images=images, seed=seed), folder / f"geradas_{split}.pt")
    picks = np.linspace(0, len(held) - 1, min(panel, len(held))).round().astype(int)
    rows_img = [torch.cat([reals[i : i + 1], images[i]]) for i in picks]
    labels = [f"{held.iloc[i]['name']}\n{_key(held.iloc[i].types)}\n(real | geradas)" for i in picks]
    _grid(rows_img, labels, folder / f"painel_{split}.png", label_width=170)
    return summary


# ---------------------------------------------------------------- varredura de checkpoints
@torch.no_grad()
def checkpoint_sweep(run, df, norm, epochs=None, conditions=None, n=8, seed=2026, classifier=None):
    """Para cada checkpoint_XXXX.pt da pasta run: diversidade dentro da condição (galeria
    padronizada), RMSE ao treino, fração de amostras de condições de validação mais próximas do
    treino que o próprio sprite real reservado, concentração no vizinho de treino mais comum e,
    com classificador, a diferença de F1 entre tipos pedidos e embaralhados. Só validação."""
    import pokemon_gan_v2 as v2

    run = Path(run)
    conditions = conditions or standard_conditions(df)
    train_rows, bank = _train_bank(df, norm)
    val = df[df.split == "val"].reset_index(drop=True)
    items = [pg.Sprites(val, norm)[i] for i in range(len(val))]
    vreal = torch.stack([x for x, _ in items])
    vcond = torch.stack([c for _, c in items])
    real_near = _nearest(vreal, bank).values
    z = torch.randn(n, 96, generator=torch.Generator().manual_seed(seed))
    zv = torch.randn(len(val), 96, generator=torch.Generator().manual_seed(seed + 1))
    found = sorted(run.glob("checkpoint_*.pt"))
    if epochs is not None:
        found = [f for f in found if int(f.stem.split("_")[1]) in set(epochs)]
    rows = []
    for ck in found:
        g = v2.load_generator(ck).eval()
        device = next(g.parameters()).device
        divs, nears, protos, imgs, req = [], [], [], [], []
        for c in conditions:
            cond = pg.condition(c["types"], c["attrs"], norm).repeat(n, 1)
            x = g(z.to(device), cond.to(device)).cpu()
            divs.append(ev.coarse_diversity(x))
            near = _nearest(x, bank)
            nears.append(float(near.values.mean()))
            protos += near.indices.tolist()
            imgs.append(x)
            req.append(cond[:, : len(TYPES)])
        xv = g(zv.to(device), vcond.to(device)).cpu()
        gv = _nearest(xv, bank).values
        top = pd.Series(protos).value_counts()
        row = dict(
            epoch=int(ck.stem.split("_")[1]),
            diversidade_condicao=float(np.mean(divs)),
            rmse_ao_treino=float(np.mean(nears)),
            frac_mais_perto_que_real=float((gv < real_near).float().mean()),
            vizinho_mais_comum_id=int(train_rows.iloc[int(top.index[0])].id),
            frac_vizinho_mais_comum=float(top.iloc[0] / len(protos)),
        )
        if classifier is not None:
            p = ev.classify(classifier, torch.cat(imgs))
            y = torch.cat(req)
            shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
            row["f1_pedidos"] = ev.type_scores(p, y)["micro_f1"]
            row["f1_embaralhados"] = ev.type_scores(p, shuffled)["micro_f1"]
            row["f1_diferenca"] = row["f1_pedidos"] - row["f1_embaralhados"]
        rows.append(row)
        del g
    table = pd.DataFrame(rows)
    table["real_val_diversidade"] = ev.coarse_diversity(vreal)
    table["real_val_rmse_ao_treino"] = float(real_near.mean())
    return table


# ---------------------------------------------------------------- avaliação humana às cegas
def _ids(n):
    letters = string.ascii_uppercase
    return [f"{letters[i // 100 % 26]}{i % 100:02d}" for i in range(n)]


@torch.no_grad()
def blind_sheet(models, folder, df, norm, per_source=24, seed=2026, conditions=None, page=24):
    """models: dict nome -> gerador. Mistura per_source imagens de cada modelo com per_source
    sprites reais de VALIDAÇÃO, embaralha e numera. Gera páginas PNG com o número de cada imagem,
    planilha em branco e chave separada (não abrir antes de avaliar)."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} já existe; preserve-a e use outra pasta.")
    folder.mkdir(parents=True)
    conditions = conditions or standard_conditions(df)
    rng = np.random.default_rng(seed)
    items = []
    for name, g in models.items():
        device = next(g.parameters()).device
        was_training = g.training
        g.eval()
        z = torch.randn(per_source, g.z, generator=torch.Generator().manual_seed(seed)).to(device)
        cs = [conditions[i % len(conditions)] for i in range(per_source)]
        c = torch.stack([pg.condition(x["types"], x["attrs"], norm) for x in cs]).to(device)
        try:
            x = g(z, c).cpu()
        finally:
            g.train(was_training)
        items += [dict(source=name, detail=_key(cs[i]["types"]), image=x[i]) for i in range(per_source)]
    val = df[df.split == "val"].reset_index(drop=True)
    picks = rng.choice(len(val), min(per_source, len(val)), replace=False)
    sprites = pg.Sprites(val, norm)
    items += [dict(source="real_validacao", detail=f"id {int(val.iloc[i].id)}", image=sprites[int(i)][0]) for i in picks]
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    ids = _ids(len(items))
    key = [dict(id=i, source=it["source"], detail=it["detail"]) for i, it in zip(ids, items)]
    (folder / "chave_NAO_ABRIR_antes_de_avaliar.json").write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf8")
    sheet = pd.DataFrame({"id": ids, **{c: "" for c in CRITERIA}, "comentario": ""})
    sheet.to_csv(folder / "avaliacao_MODELO.csv", index=False)
    s = items[0]["image"].shape[-1]
    scale, cols = 3, 6
    for p0 in range(0, len(items), page):
        chunk = list(zip(ids[p0 : p0 + page], items[p0 : p0 + page]))
        rows = (len(chunk) + cols - 1) // cols
        cell_w, cell_h = s * scale + 16, s * scale + 30
        img = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
        draw = ImageDraw.Draw(img)
        for k, (i, it) in enumerate(chunk):
            x0, y0 = (k % cols) * cell_w + 8, (k // cols) * cell_h + 4
            tile = Image.fromarray(_to_uint8(it["image"][None])[0].permute(1, 2, 0).numpy())
            img.paste(tile.resize((s * scale, s * scale), Image.Resampling.NEAREST), (x0, y0))
            draw.text((x0, y0 + s * scale + 6), i, fill=(0, 0, 0))
        img.save(folder / f"pagina_{p0 // page + 1:02d}.png")
    (folder / "INSTRUCOES.txt").write_text(
        "Avaliação às cegas. Cada avaliador copia avaliacao_MODELO.csv para avaliacao_<seu_nome>.csv,\n"
        "olha as páginas pagina_XX.png e dá uma nota inteira de 1 a 5 em cada critério, para cada id.\n"
        "Não abra a chave antes de terminar. Algumas imagens são sprites reais (controle).\n\n"
        + "\n".join(f"{c}: {h}" for c, h in CRITERIA_HELP.items())
        + "\n\nDepois, coloque os CSVs preenchidos nesta pasta e rode a célula de resumo do notebook.\n",
        encoding="utf8",
    )
    return folder


def blind_summary(folder):
    """Junta avaliacao_<nome>.csv preenchidas com a chave. Média, desvio e n por origem e critério."""
    folder = Path(folder)
    key = pd.DataFrame(json.loads((folder / "chave_NAO_ABRIR_antes_de_avaliar.json").read_text(encoding="utf8")))
    frames = []
    for path in sorted(folder.glob("avaliacao_*.csv")):
        if path.name == "avaliacao_MODELO.csv":
            continue
        rated = pd.read_csv(path)
        missing = rated[CRITERIA].isna().any(axis=1).sum()
        if missing:
            print(f"{path.name}: {missing} linhas incompletas (ignoradas)")
        rated = rated.dropna(subset=CRITERIA)
        bad = ~rated[CRITERIA].isin([1, 2, 3, 4, 5]).all(axis=1)
        if bad.any():
            raise ValueError(f"{path.name}: notas fora de 1-5 nos ids {rated[bad].id.tolist()[:5]}")
        rated["avaliador"] = path.stem.replace("avaliacao_", "")
        frames.append(rated)
    if not frames:
        raise FileNotFoundError("Nenhuma planilha avaliacao_<nome>.csv preenchida nesta pasta.")
    data = pd.concat(frames).merge(key, on="id")
    long = data.melt(id_vars=["id", "avaliador", "source"], value_vars=CRITERIA, var_name="criterio", value_name="nota")
    table = long.groupby(["source", "criterio"]).nota.agg(["mean", "std", "count"]).round(2).unstack("criterio")
    table.to_csv(folder / "resumo_avaliacao_humana.csv")
    if data.avaliador.nunique() >= 2:
        wide = long.pivot_table(index=["id", "criterio"], columns="avaliador", values="nota")
        corr = wide.corr(method="spearman")
        corr.to_csv(folder / "concordancia_avaliadores.csv")
    return table
