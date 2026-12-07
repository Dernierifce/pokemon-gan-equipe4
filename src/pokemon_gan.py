"""Equipe 4: GAN condicional explícita, sem pesos pré-treinados."""

from pathlib import Path
import copy, hashlib, io, json, random, time
import numpy as np
import pandas as pd
import requests
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from tqdm.auto import tqdm

TYPES = "normal fire water electric grass ice fighting poison ground flying psychic bug rock ghost dragon dark steel fairy".split()
ATTRS = [
    "hp",
    "attack",
    "defense",
    "special-attack",
    "special-defense",
    "speed",
    "height",
    "weight",
]
ROOT = Path("data")
OUT = Path("outputs")
VERSION = "v2_alpha_multicond"
PREPROCESS = "alpha_crop_fit56_center64_nearest_v2"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fetch(url, binary=False):
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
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
    raw = path.read_bytes()
    return raw if binary else json.loads(raw)


def preprocess_sprite(image):
    """Recorta pelo alfa, mantém proporções e reserva margem de 4 pixels."""
    image = image.convert("RGBA")
    box = image.getchannel("A").getbbox()
    if box is None:
        raise ValueError("Sprite completamente transparente")
    image = image.crop(box)
    scale = 56 / max(image.size)
    size = tuple(max(1, round(v * scale)) for v in image.size)
    image = image.resize(size, Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", (64, 64), "white")
    canvas.alpha_composite(image, ((64 - size[0]) // 2, (64 - size[1]) // 2))
    return canvas.convert("RGB")


def collect(limit=1025):
    """Uma vista frontal padrão por espécie; variantes não duplicam espécies."""
    ROOT.mkdir(exist_ok=True)
    (ROOT / "sprites_v2").mkdir(exist_ok=True)
    rows = []
    for i in tqdm(range(1, limit + 1), desc="PokeAPI"):
        p = fetch(f"https://pokeapi.co/api/v2/pokemon/{i}/")
        s = fetch(p["species"]["url"])
        url = p["sprites"]["front_default"]
        if not url:
            continue
        image = preprocess_sprite(Image.open(io.BytesIO(fetch(url, True))))
        path = ROOT / "sprites_v2" / f"{i}.png"
        image.save(path)
        row = dict(
            id=i,
            name=p["name"],
            family=s["evolution_chain"]["url"],
            types=sorted(t["type"]["name"] for t in p["types"]),
            path=str(path),
            sprite_url=url,
            preprocess=PREPROCESS,
            sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        )
        row.update({x["stat"]["name"]: x["base_stat"] for x in p["stats"]})
        row.update(height=p["height"], weight=p["weight"])
        rows.append(row)
    df = pd.DataFrame(rows)
    # Une também famílias com sprites idênticos: impede cópias entre partições.
    parent = {x: x for x in df.family.unique()}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for _, group in df.groupby("sha256"):
        fs = list(group.family)
        for f in fs[1:]:
            parent[find(f)] = find(fs[0])
    df["group"] = df.family.map(find)
    groups = sorted(df.group.unique())
    random.Random(42).shuffle(groups)
    n = len(groups)
    mapping = {
        g: ("train" if k < int(0.7 * n) else "val" if k < int(0.85 * n) else "test")
        for k, g in enumerate(groups)
    }
    df["split"] = df.group.map(mapping)
    df.to_json(ROOT / "manifest_v2.json", orient="records", indent=2)
    return df


def prepare(df):
    if "preprocess" not in df or not df.preprocess.eq(PREPROCESS).all():
        raise ValueError("Refaça collect(): o manifesto usa pré-processamento antigo.")
    train = df[df.split == "train"]
    values = np.log1p(train[ATTRS].to_numpy(float))
    norm = {
        "mean": values.mean(0).tolist(),
        "std": np.maximum(values.std(0), 1e-6).tolist(),
        "types": TYPES,
        "attrs": ATTRS,
    }
    (ROOT / "normalization_v2.json").write_text(json.dumps(norm, indent=2))
    for a in ("family", "sha256", "group"):
        sets = [set(df[df.split == s][a]) for s in ["train", "val", "test"]]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    return norm


def condition(types, attrs, norm):
    if not 1 <= len(set(types)) <= 2 or any(t not in TYPES for t in types):
        raise ValueError("Forneça um ou dois tipos válidos")
    hot = np.array([t in types for t in TYPES], dtype=np.float32)
    a = (np.log1p(np.asarray(attrs, float)) - norm["mean"]) / norm["std"]
    return torch.tensor(np.r_[hot, a], dtype=torch.float32)


class Sprites(Dataset):
    def __init__(self, df, norm):
        self.df = df.reset_index(drop=True)
        self.norm = norm

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = (
            torch.from_numpy(np.array(Image.open(r.path), dtype=np.float32)).permute(
                2, 0, 1
            )
            / 127.5
            - 1
        )
        return x, condition(r.types, r[ATTRS].to_numpy(float), self.norm)


class Generator(nn.Module):
    def __init__(self, z=96, c=26, width=32):
        super().__init__()
        self.z = z
        self.fc = nn.Linear(z + c, width * 8 * 4 * 4)
        self.blocks = nn.ModuleList()
        for a, b in [
            (width * 8, width * 4),
            (width * 4, width * 2),
            (width * 2, width),
        ]:
            self.blocks.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(a + c, b, 3, 1, 1),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                )
            )
        self.output = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(width + c, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z, c):
        h = self.fc(torch.cat([z, c], 1)).view(len(z), -1, 4, 4)
        for block in self.blocks:
            h = block(
                torch.cat([h, c[:, :, None, None].expand(-1, -1, *h.shape[2:])], 1)
            )
        return self.output(
            torch.cat([h, c[:, :, None, None].expand(-1, -1, *h.shape[2:])], 1)
        )


class Discriminator(nn.Module):
    def __init__(self, c=26, width=32, projection=False):
        super().__init__()
        self.projection = projection
        layers = []
        a = 3 if projection else 3 + c
        for b in [width, width * 2, width * 4, width * 8]:
            conv = nn.Conv2d(a, b, 4, 2, 1)
            layers += [nn.utils.spectral_norm(conv), nn.LeakyReLU(0.2)]
            a = b
        self.net = nn.Sequential(*layers)
        self.score = nn.Linear(a, 1)
        self.embed = nn.Linear(c, a, bias=False) if projection else None

    def forward(self, x, c):
        if not self.projection:
            x = torch.cat([x, c[:, :, None, None].expand(-1, -1, 64, 64)], 1)
        h = self.net(x).mean((2, 3))
        out = self.score(h).squeeze(1)
        if self.projection:
            out = out + (h * self.embed(c)).sum(1) / h.shape[1] ** 0.5
        return out


CONFIGS = {
    "A": dict(projection=False, loss="bce", lr=2e-4),
    "B": dict(projection=True, loss="hinge", lr=2e-4),
    "C": dict(projection=True, loss="hinge", lr=2e-4, mismatch=True),
}


def save_grid(images, path, columns=8):
    images = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).to(torch.uint8)
    s = images.shape[-1]  # 64 ou 96
    canvas = Image.new(
        "RGB", (columns * s, ((len(images) + columns - 1) // columns) * s), "white"
    )
    for i, x in enumerate(images):
        canvas.paste(
            Image.fromarray(x.permute(1, 2, 0).numpy()),
            ((i % columns) * s, (i // columns) * s),
        )
    canvas.save(path)


def augment(images):
    """Espelhamento horizontal aleatório; diferenciável também para G."""
    flip = torch.rand(len(images), 1, 1, 1, device=images.device) < 0.5
    return torch.where(flip, images.flip(-1), images)


@torch.no_grad()
def compare_bn_modes(g, z, c, folder, prefix="bn"):
    """Usa cópias: diagnóstico não modifica os buffers BatchNorm do modelo."""
    results = {}
    for mode in ["eval", "train"]:
        model = copy.deepcopy(g)
        model.train(mode == "train")
        results[mode] = model(z, c).cpu()
        save_grid(results[mode], folder / f"{prefix}_{mode}.png")
        del model
    delta = (results["train"] - results["eval"]).abs().mean().item()
    (folder / f"{prefix}_difference.json").write_text(
        json.dumps({"mean_abs_difference": delta})
    )
    return results


def train(
    df,
    norm,
    name="A",
    epochs=100,
    seed=42,
    batch=32,
    width=32,
    resume=False,
    sample_every=10,
    checkpoint_every=50,
    lr_d=None,
):
    if epochs < 1 or batch < 1 or sample_every < 1 or checkpoint_every < 1:
        raise ValueError("Épocas, lote e intervalos devem ser positivos.")
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CONFIGS[name]
    folder = OUT / f"{name}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(
        version=VERSION,
        preprocess=PREPROCESS,
        width=width,
        batch=batch,
        seed=seed,
        config=cfg,
        norm=norm,
        lr_d=cfg["lr"] if lr_d is None else lr_d,
        data_hash=hashlib.sha256(
            df.sort_values("id").to_json(orient="records").encode()
        ).hexdigest(),
        augmentation="horizontal_flip_p0.5",
        monitor="16_train_conditions_v1",
    )
    if (folder / "last.pt").exists() and not resume:
        raise FileExistsError(
            f"{folder}: use resume=True ou outro diretório para um novo experimento."
        )
    g = Generator(width=width).to(device)
    d = Discriminator(width=width, projection=cfg["projection"]).to(device)
    og = torch.optim.Adam(g.parameters(), lr=cfg["lr"], betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), lr=signature["lr_d"], betas=(0.5, 0.999))
    # Os PNGs de treino são abertos uma única vez, antes do laço de épocas.
    dataset = Sprites(df[df.split == "train"], norm)
    if not len(dataset):
        raise ValueError("Partição de treino vazia")
    items = [dataset[i] for i in range(len(dataset))]
    try:
        all_x = torch.stack([x for x, c in items]).to(device)
        all_c = torch.stack([c for x, c in items]).to(device)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "Sem VRAM para cache de treino. Libere a GPU ou reduza o dataset explicitamente."
        ) from exc
    del items
    # RNG local: grades fixas idênticas em A/B/C, sem consumir o RNG do treino.
    fixed_rng = torch.Generator().manual_seed(2026)
    fixed_ids = torch.randperm(len(dataset), generator=fixed_rng)[:16]
    if len(fixed_ids) < 16:
        fixed_ids = fixed_ids.repeat((16 + len(fixed_ids) - 1) // len(fixed_ids))[:16]
    fixed_c = all_c[fixed_ids.to(device)]
    fixed_z = torch.randn(16, g.z, generator=fixed_rng).to(device)
    history = []
    start = 0
    if resume:
        if not (folder / "last.pt").exists():
            print(f"{name}: sem checkpoint; iniciando do zero.")
        else:
            ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
            if ck.get("signature") != signature:
                raise ValueError(
                    "Checkpoint incompatível com dados/arquitetura/configuração v2. Use outra pasta."
                )
            g.load_state_dict(ck["g"])
            d.load_state_dict(ck["d"])
            og.load_state_dict(ck["og"])
            od.load_state_dict(ck["od"])
            history = ck["history"]
            start = ck["epoch"]
            torch.set_rng_state(ck["rng"].cpu())
            if device.type == "cuda" and ck["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(ck["cuda_rng"])
    reference_rows = dataset.df.iloc[fixed_ids.tolist()]
    torch.save(
        {"z": fixed_z.cpu(), "c": fixed_c.cpu(), "ids": reference_rows.id.tolist()},
        folder / "fixed_samples.pt",
    )
    save_grid(all_x[fixed_ids.to(device)], folder / "reference_real.png")
    reference_rows[["id", "types"] + ATTRS].to_json(
        folder / "reference_conditions.json", orient="records", indent=2
    )
    (folder / "training.json").write_text(json.dumps(signature, indent=2))
    for epoch in tqdm(range(start, epochs), desc=f"GAN {name}"):
        g.train()
        d.train()
        totals = np.zeros(4)
        order = torch.randperm(len(all_x), device=device)
        for ids in order.split(batch):
            real, c = all_x[ids], all_c[ids]
            n = len(real)
            fake = g(torch.randn(n, g.z, device=device), c)
            # Mesma política de aumento para reais, falsas e pares trocados.
            real_aug = augment(real)
            dr, dfake = d(real_aug, c), d(augment(fake.detach()), c)
            ld = (
                (F.softplus(-dr).mean() + F.softplus(dfake).mean())
                if cfg["loss"] == "bce"
                else (F.relu(1 - dr).mean() + F.relu(1 + dfake).mean())
            )

            # Imagem real com condição trocada deve ser tratada como falsa.
            if cfg.get("mismatch", False):
                wrong = c[torch.randperm(n, device=device)]
                dw = d(real_aug, wrong)
                ld = ld + 0.5 * (
                    F.softplus(dw).mean()
                    if cfg["loss"] == "bce"
                    else F.relu(1 + dw).mean()
                )

            od.zero_grad()
            ld.backward()
            od.step()
            for p in d.parameters():
                p.requires_grad_(False)
            pred = d(augment(fake), c)
            lg = F.softplus(-pred).mean() if cfg["loss"] == "bce" else -pred.mean()
            og.zero_grad()
            lg.backward()
            og.step()
            for p in d.parameters():
                p.requires_grad_(True)
            totals += [
                ld.item() * n,
                lg.item() * n,
                dr.detach().mean().item() * n,
                dfake.detach().mean().item() * n,
            ]
        history.append(
            dict(
                epoch=epoch + 1,
                d_loss=totals[0] / len(dataset),
                g_loss=totals[1] / len(dataset),
                d_real=totals[2] / len(dataset),
                d_fake=totals[3] / len(dataset),
            )
        )
        if (epoch + 1) % sample_every == 0 or epoch + 1 == epochs:
            with torch.no_grad():
                g.eval()
                samples = g(fixed_z, fixed_c)
                g.train()
            save_grid(samples, folder / f"samples_{epoch+1:04d}.png")
        ck = dict(
            g=g.state_dict(),
            d=d.state_dict(),
            og=og.state_dict(),
            od=od.state_dict(),
            epoch=epoch + 1,
            history=history,
            norm=norm,
            width=width,
            config=cfg,
            seed=seed,
            rng=torch.get_rng_state(),
            signature=signature,
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        )
        # Substituição atômica evita last.pt parcialmente gravado em interrupções.
        torch.save(ck, folder / "last.tmp")
        (folder / "last.tmp").replace(folder / "last.pt")
        if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == epochs:
            torch.save(ck, folder / f"checkpoint_{epoch+1:04d}.pt")
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    compare_bn_modes(g, fixed_z, fixed_c, folder)
    return g.eval(), folder


def evaluation_conditions(df, norm):
    counts = df[df.split == "train"].types.map(lambda x: "+".join(x)).value_counts()
    common = counts.index[0].split("+")
    rare = counts.index[-1].split("+")
    unseen = next(
        (
            [a, b]
            for i, a in enumerate(TYPES)
            for b in TYPES[i + 1 :]
            if "+".join(sorted([a, b])) not in counts
        ),
        None,
    )
    base = df[df.split == "train"][ATTRS].median().to_numpy(float)
    cases = [("comum", common, base), ("rara", rare, base)]
    if unseen:
        cases.append(("combinacao_ausente", unseen, base))
    for stat in ["hp", "speed"]:
        for q in [0.1, 0.9]:
            a = base.copy()
            a[ATTRS.index(stat)] = df[df.split == "train"][stat].quantile(q)
            cases.append((f"{stat}_{q}", common, a))
    return cases


@torch.no_grad()
def evaluate(
    g,
    folder,
    df,
    norm,
    split="val",
    seed=2026,
    n=16,
    type_classifier=None,
    evaluation_cases=None,
):
    """Métricas descritivas em pixels; não equivalem a semântica ou FID."""
    from matplotlib import pyplot as plt

    if split not in ["val", "test"] or n < 2:
        raise ValueError("Use val/test e pelo menos duas amostras")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    from pokemon_evaluation import (
        real_reference,
        coarse_diversity,
        generated_type_scores,
    )

    seed_all(seed)
    device = next(g.parameters()).device
    g.eval()
    cases = (
        evaluation_conditions(df, norm)
        if evaluation_cases is None
        else list(evaluation_cases)
    )
    if not cases:
        raise ValueError("Plano de avaliação vazio")
    z = torch.randn(n, g.z, generator=torch.Generator().manual_seed(seed)).to(device)
    banks = {
        s: torch.stack([x for x, c in Sprites(df[df.split == s], norm)]).flatten(1)
        for s in ["train", split]
    }
    reference = real_reference(df, banks, folder, split, seed)
    records = []
    generated = []
    manifest = []
    neighbor_records = []
    requested = []
    torch.save(z.cpu(), folder / f"latent_{split}.pt")
    fig, axes = plt.subplots(
        len(cases), n, figsize=(n * 1.3, len(cases) * 1.6), squeeze=False
    )
    pairs, pa = plt.subplots(len(cases), 4, figsize=(9, len(cases) * 2), squeeze=False)
    for row, (label, types, attrs) in enumerate(cases):
        c = condition(types, attrs, norm).to(device).repeat(n, 1)
        images = g(z, c).cpu()
        generated.append(images)
        requested.append(c[:, : len(TYPES)].cpu())
        flat = images.flatten(1)
        distances = {
            s: torch.cdist(flat, bank) / flat.shape[1] ** 0.5
            for s, bank in banks.items()
        }
        nearest = distances["train"].min(1)
        # Distância após redução a 8x8 reduz sensibilidade a ruído fino (64 e 96 comparáveis).
        coarse = F.adaptive_avg_pool2d(images, 8).flatten(1)
        diversity = torch.pdist(coarse).mean().item()
        edge = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs().mean().item()
        records.append(
            dict(
                condition=label,
                types="+".join(types),
                train_count=int(
                    sum(
                        sorted(t) == sorted(types)
                        for t in df[df.split == "train"].types
                    )
                ),
                diversity_coarse=diversity,
                nearest_train_rmse=nearest.values.mean().item(),
                nearest_holdout_rmse=distances[split].min(1).values.mean().item(),
                edge_difference=edge,
            )
        )
        for real_split in ["train", split]:
            subset = torch.tensor(
                [sorted(t) == sorted(types) for t in df[df.split == real_split].types]
            )
            subset_images = banks[real_split].reshape(-1, *images.shape[1:])[subset]
            records[-1][f"real_{real_split}_count"] = len(subset_images)
            records[-1][f"real_{real_split}_diversity_coarse"] = coarse_diversity(
                subset_images
            )
        records[-1]["real_holdout_to_train_rmse"] = reference[
            "heldout_to_train_rmse_mean"
        ]
        records[-1]["real_holdout_diversity_global"] = reference[
            "heldout_diversity_coarse"
        ]
        manifest.append(
            dict(label=label, types=types, attrs=dict(zip(ATTRS, map(float, attrs))))
        )
        for j, img in enumerate(images):
            array = (
                ((img.permute(1, 2, 0).numpy() + 1) * 127.5)
                .clip(0, 255)
                .astype("uint8")
            )
            Image.fromarray(array).save(folder / f"{split}_{label}_{j:02}.png")
            neighbor_records.append(
                dict(
                    condition=label,
                    sample=j,
                    nearest_train_id=int(
                        df[df.split == "train"].iloc[int(nearest.indices[j])].id
                    ),
                    nearest_train_rmse=float(nearest.values[j]),
                    nearest_holdout_id=int(
                        df[df.split == split].iloc[int(distances[split][j].argmin())].id
                    ),
                    nearest_holdout_rmse=float(distances[split][j].min()),
                )
            )
            axes[row, j].imshow(array, interpolation="nearest")
            axes[row, j].axis("off")
        axes[row, 0].set_title(label + " / " + "+".join(types), fontsize=7)
        for j in range(2):
            real = banks["train"][nearest.indices[j]].view(images.shape[1:])
            for k, img in enumerate([images[j], real]):
                pa[row, 2 * j + k].imshow(
                    (img.permute(1, 2, 0).numpy() + 1) / 2, interpolation="nearest"
                )
                pa[row, 2 * j + k].axis("off")
                pa[row, 2 * j + k].set_title(
                    "Gerado" if k == 0 else f"Treino RMSE={nearest.values[j]:.3f}",
                    fontsize=8,
                )
    fig.tight_layout()
    fig.savefig(folder / f"gallery_{split}.png", dpi=140)
    plt.close(fig)
    pairs.tight_layout()
    pairs.savefig(folder / f"neighbors_{split}.png", dpi=140)
    plt.close(pairs)
    # Mesmo ruído, condições distintas: efeito causal operacional, não prova semântica.
    base = generated[0]
    sensitivity = {
        cases[i][0]: (generated[i] - base).abs().mean().item()
        for i in range(1, len(cases))
    }
    result = pd.DataFrame(records)
    result.to_csv(folder / f"metrics_{split}.csv", index=False)
    pd.DataFrame(neighbor_records).to_csv(
        folder / f"neighbors_{split}.csv", index=False
    )
    (folder / f"conditions_{split}.json").write_text(json.dumps(manifest, indent=2))
    (folder / f"sensitivity_{split}.json").write_text(json.dumps(sensitivity, indent=2))
    if type_classifier is not None:
        generated_type_scores(
            type_classifier,
            torch.cat(generated),
            torch.cat(requested),
            folder,
            df,
            norm,
            split,
            seed,
        )
    torch.save(
        dict(
            images=torch.cat(generated), requested_types=torch.cat(requested), z=z.cpu()
        ),
        folder / f"generated_{split}.pt",
    )
    if hasattr(g, "cmask"):
        (folder / f"conditioning_mask_{split}.json").write_text(
            json.dumps(
                dict(types=TYPES, attrs=ATTRS, mask=g.cmask.cpu().tolist()), indent=2
            )
        )
    return result
