"""Real-data references and an explicit type classifier trained from scratch."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import pokemon_gan as pg


def coarse_diversity(images):
    if len(images) < 2:
        return None
    # grade 8x8 fixa: em 64 é igual a avg_pool2d(8); em 96 mede a mesma escala espacial
    return float(torch.pdist(F.adaptive_avg_pool2d(images, 8).flatten(1)).mean())


@torch.no_grad()
def real_reference(df, banks, folder, split="val", seed=2026):
    """Same metrics and RGB [-1,1] scale as generated images; no self neighbors."""
    folder = Path(folder)
    side = int(round((banks["train"].shape[1] / 3) ** 0.5))  # 64 ou 96
    train = banks["train"].reshape(-1, 3, side, side).cpu()
    held = banks[split].reshape(-1, 3, side, side).cpu()
    flat = held.flatten(1)
    distances = torch.cdist(flat, train.flatten(1)) / flat.shape[1] ** 0.5
    nearest = distances.min(1)
    train_rows = df[df.split == "train"].reset_index(drop=True)
    held_rows = df[df.split == split].reset_index(drop=True)
    rows = [
        dict(
            real_id=int(held_rows.iloc[i].id),
            nearest_train_id=int(train_rows.iloc[int(nearest.indices[i])].id),
            nearest_train_rmse=float(nearest.values[i]),
        )
        for i in range(len(held))
    ]
    pd.DataFrame(rows).to_csv(folder / f"real_neighbors_{split}.csv", index=False)
    rng = torch.Generator().manual_seed(seed)
    ids = torch.randperm(len(held), generator=rng)[: min(16, len(held))]
    pairs = torch.stack(
        [image for i in ids for image in [held[i], train[nearest.indices[i]]]]
    )
    pg.save_grid(pairs, folder / f"real_neighbors_{split}.png", columns=4)
    stats = dict(
        split=split,
        train_count=len(train),
        heldout_count=len(held),
        rgb_range=[-1, 1],
        train_diversity_coarse=coarse_diversity(train),
        heldout_diversity_coarse=coarse_diversity(held),
        heldout_to_train_rmse_mean=float(nearest.values.mean()),
        heldout_to_train_rmse_median=float(nearest.values.median()),
        heldout_to_train_rmse_q05=float(torch.quantile(nearest.values, 0.05)),
        heldout_to_train_rmse_q95=float(torch.quantile(nearest.values, 0.95)),
        caveat="Referência global mistura tipos; a diversidade condicional exige subconjuntos com >=2 reais. RMSE em [-1,1] é 2x o RMSE em [0,1].",
    )
    (folder / f"real_reference_{split}.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return stats


class TypeClassifier(nn.Module):
    """Small multilabel CNN. RGB is the only input; no pretrained features."""

    def __init__(self, width=16):
        super().__init__()
        self.width = width
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width * 2, width * 4, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Linear(width * 4 * 16, len(pg.TYPES))

    def forward(self, images):
        return self.head(self.features(images).flatten(1))


def type_scores(probabilities, targets):
    p = torch.as_tensor(probabilities).detach().cpu()
    y = torch.as_tensor(targets).detach().cpu() > 0.5
    pred = p >= 0.5
    tp = (pred & y).sum(0).float()
    denom = pred.sum(0) + y.sum(0)
    per_type = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.zeros_like(tp))
    return dict(
        micro_f1=float(2 * tp.sum() / denom.sum().clamp_min(1)),
        macro_f1_all18=float(per_type.mean()),
        brier=float((p - y.float()).square().mean()),
        per_type_f1=dict(zip(pg.TYPES, per_type.tolist())),
        support=dict(zip(pg.TYPES, y.sum(0).tolist())),
        threshold=0.5,
    )


def classifier_signature(df):
    rows = df[df.split.isin(["train", "val"])].sort_values("id")
    fields = [k for k in ["id", "split", "types", "sha256", "path"] if k in rows]
    return hashlib.sha256(rows[fields].to_json(orient="records").encode()).hexdigest()


@torch.no_grad()
def classify(model, images, batch=64):
    model.eval()
    device = next(model.parameters()).device
    return torch.cat(
        [model(chunk.to(device)).sigmoid().cpu() for chunk in images.split(batch)]
    )


def real_type_scores(model, df, norm, split):
    items = [
        pg.Sprites(df[df.split == split], norm)[i]
        for i in range(sum(df.split == split))
    ]
    if not items:
        raise ValueError("Partição vazia para o classificador")
    images = torch.stack([x for x, c in items])
    y = torch.stack([c[: len(pg.TYPES)] for x, c in items])
    return type_scores(classify(model, images), y)


def train_type_classifier(
    df, norm, folder, epochs=30, batch=32, width=16, seed=2026, device=None, reuse=False
):
    """Only train images update weights; val BCE selects epoch; test is never loaded."""
    if min(epochs, batch, width) < 1:
        raise ValueError("Hiperparâmetros inválidos")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(
        dataset=classifier_signature(df),
        epochs=epochs,
        batch=batch,
        width=width,
        seed=seed,
        version="types_cnn_v1",
    )
    checkpoint = folder / "best.pt"
    if checkpoint.exists():
        if not reuse:
            raise FileExistsError(
                "Classificador já treinado; use reuse=True ou outra pasta"
            )
        if not (folder / "completed.json").exists():
            raise ValueError(
                "Treino do classificador incompleto; preserve a pasta e inicie em outra."
            )
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise ValueError("Classificador incompatível com dados ou configuração")
        model = TypeClassifier(width)
        model.load_state_dict(ck["model"])
        model.classifier_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return model.eval()
    pg.seed_all(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train = pg.Sprites(df[df.split == "train"], norm)
    val = pg.Sprites(df[df.split == "val"], norm)
    if not len(train) or not len(val):
        raise ValueError("Treino e validação devem ser não vazios")
    train_ids = set(df[df.split == "train"].id)
    val_ids = set(df[df.split == "val"].id)
    if train_ids & val_ids:
        raise ValueError("IDs de treino e validação sobrepostos")
    targets = torch.tensor(
        [
            [t in row.types for t in pg.TYPES]
            for _, row in df[df.split == "train"].iterrows()
        ],
        dtype=torch.float32,
    )
    positive = targets.sum(0)
    pos_weight = (
        ((len(train) - positive) / positive.clamp_min(1)).clamp(1, 20).to(device)
    )
    model = TypeClassifier(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = DataLoader(
        train,
        batch_size=batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation = DataLoader(val, batch_size=batch, shuffle=False)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        for x, c in batches:
            x, y = x.to(device), c[:, : len(pg.TYPES)].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(x), y, pos_weight=pos_weight
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss do classificador não finita")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, c in validation:
                val_total += float(
                    F.binary_cross_entropy_with_logits(
                        model(x.to(device)), c[:, : len(pg.TYPES)].to(device)
                    )
                ) * len(x)
        val_loss = val_total / len(val)
        history.append(dict(epoch=epoch + 1, train_bce=total / count, val_bce=val_loss))
        if val_loss < best:
            best = val_loss
            torch.save(
                dict(
                    model=model.state_dict(),
                    signature=signature,
                    epoch=epoch + 1,
                    positive_counts=positive.tolist(),
                    pos_weight=pos_weight.cpu(),
                ),
                checkpoint,
            )
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    prior = targets.mean(0)
    val_targets = torch.tensor(
        [
            [t in row.types for t in pg.TYPES]
            for _, row in df[df.split == "val"].iterrows()
        ],
        dtype=torch.float32,
    )
    metrics = dict(
        epoch=ck["epoch"],
        validation=real_type_scores(model, df, norm, "val"),
        constant_train_prior=type_scores(prior.repeat(len(val), 1), val_targets),
        train_positive_counts=dict(zip(pg.TYPES, positive.tolist())),
        caveat="Se falhar em reais reservados, a sonda não demonstra condicionamento semântico. Nenhum dado de teste usado no ajuste.",
    )
    (folder / "metrics_real_val.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
    )
    (folder / "completed.json").write_text(
        json.dumps(dict(signature=signature, completed_epochs=epochs), indent=2),
        encoding="utf8",
    )
    model.classifier_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return model


@torch.no_grad()
def generated_type_scores(
    classifier, images, requested, folder, df, norm, split, seed=2026
):
    p = classify(classifier, images)
    rng = torch.Generator().manual_seed(seed)
    shuffled = requested[torch.randperm(len(requested), generator=rng)]
    prior = torch.tensor(
        [
            [t in row.types for t in pg.TYPES]
            for _, row in df[df.split == "train"].iterrows()
        ],
        dtype=torch.float32,
    ).mean(0)
    result = dict(
        classifier_sha256=getattr(classifier, "classifier_sha256", None),
        generated=type_scores(p, requested),
        shuffled_requests=type_scores(p, shuffled),
        constant_train_prior=type_scores(prior.repeat(len(requested), 1), requested),
        real_heldout=real_type_scores(classifier, df, norm, split),
        caveat="Sonda pequena treinada do zero; cores podem determinar previsões. F1 não prova semântica de Pokémon.",
    )
    (Path(folder) / f"types_{split}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    np.savez_compressed(
        Path(folder) / f"types_{split}.npz",
        probabilities=p.numpy(),
        requested=requested.numpy(),
    )
    return result


def condition_multiplicity(df, active_attrs=None):
    """Count condition groups in TRAIN only; do not inspect held-out attributes."""
    attrs = pg.ATTRS if active_attrs is None else list(active_attrs)
    if not set(attrs) <= set(pg.ATTRS):
        raise ValueError("Atributos desconhecidos")
    train = df[df.split == "train"]
    if train.empty:
        raise ValueError("Treino vazio")
    from collections import Counter

    groups = Counter(
        (tuple(sorted(row.types)), *(float(row[a]) for a in attrs))
        for _, row in train.iterrows()
    )
    sizes = list(groups.values())
    return dict(
        train_images=len(train),
        active_attrs=attrs,
        distinct_conditions=len(groups),
        singleton_conditions=sum(n == 1 for n in sizes),
        images_in_singleton_conditions=sum(n for n in sizes if n == 1),
        min_examples_per_condition=min(sizes),
        max_examples_per_condition=max(sizes),
        mean_examples_per_condition=len(train) / len(groups),
    )


@torch.no_grad()
def latent_diagnostic(
    g, folder, types, attrs, norm, seed=2026, n=16, comparison_types=None
):
    """Controlled G(z,c) probes in eval. No model updates, global RNG changes or test data."""
    if n < 2:
        raise ValueError("Use pelo menos duas amostras")
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError("Preserve o diagnóstico existente; use outra pasta.")
    device = next(g.parameters()).device
    c = pg.condition(types, attrs, norm).to(device).repeat(n, 1)
    z = torch.randn(n, g.z, generator=torch.Generator().manual_seed(seed)).to(device)
    repeated_z = z[:1].repeat(n, 1)
    alternatives = comparison_types or [["water"], ["fire"], ["grass"], ["electric"]]
    if len(alternatives) < 2:
        raise ValueError("Use pelo menos dois pedidos de tipos")
    c_types = torch.stack([pg.condition(t, attrs, norm) for t in alternatives]).to(
        device
    )
    altered = c.clone()
    altered[:, len(pg.TYPES) :] += torch.linspace(-2, 2, n, device=device)[:, None]
    was_training = g.training
    try:
        g.eval()
        same = g(repeated_z, c).cpu()
        varied_z = g(z, c).cpu()
        varied_types = g(z[:1].repeat(len(c_types), 1), c_types).cpu()
        varied_attributes = g(repeated_z, altered).cpu()
    finally:
        g.train(was_training)
    flat = varied_z.flatten(1)
    coarse = F.adaptive_avg_pool2d(varied_z, 8).flatten(1)
    same_delta = float((same - same[:1]).abs().max())
    result = dict(
        seed=seed,
        n=n,
        types=list(types),
        attributes=dict(zip(pg.ATTRS, map(float, attrs))),
        rgb_range=[-1, 1],
        same_inputs_max_abs=same_delta,
        varying_z_pairwise_rgb_rmse=float(
            torch.pdist(flat).mean() / flat.shape[1] ** 0.5
        ),
        varying_z_diversity_coarse=coarse_diversity(varied_z),
        varying_z_pairwise_coarse_rmse=float(
            torch.pdist(coarse).mean() / coarse.shape[1] ** 0.5
        ),
        varying_types_fixed_z_pairwise_rgb_rmse=float(
            torch.pdist(varied_types.flatten(1)).mean() / flat.shape[1] ** 0.5
        ),
        numeric_change_fixed_z_max_abs=float((varied_attributes - same).abs().max()),
        comparison_types=alternatives,
        caveat="Sem limiar universal: ruído pode aumentar distâncias. Inspecione as grades. O diagnóstico usa condição de treino, não comprova generalização.",
    )
    if hasattr(g, "cmask"):
        result["condition_mask"] = g.cmask.detach().cpu().tolist()
    folder.mkdir(parents=True)
    for name, images in [
        ("same_z_same_c", same),
        ("vary_z_fixed_c", varied_z),
        ("vary_types_fixed_z", varied_types),
        ("vary_attrs_fixed_z", varied_attributes),
    ]:
        pg.save_grid(images, folder / f"{name}.png", columns=min(8, len(images)))
    torch.save(
        dict(
            z=z.cpu(),
            c=c.cpu(),
            comparison_c=c_types.cpu(),
            altered_c=altered.cpu(),
            same=same,
            varied_z=varied_z,
            varied_types=varied_types,
            varied_attributes=varied_attributes,
        ),
        folder / "inputs_and_outputs.pt",
    )
    (folder / "latent_diagnostic.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return result
