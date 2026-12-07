"""Equipe 4 - cGAN v2 (treino revisado). Usa coleta, divisão, condição e avaliação de pokemon_gan.py.

Mudanças em relação à v1:
  * dados e condições carregados uma vez como tensores na GPU (bem mais rápido);
  * aumento de dados diferenciável (espelhamento + deslocamento inteiro de pixels), aplicado
    a reais e falsas antes do discriminador;
  * discriminador com SpectralNorm em todas as camadas (inclusive nas configs com concatenação);
  * condição injetada em todos os blocos do gerador (BatchNorm condicional) na config B/C;
  * termo de condição errada (real + condição trocada = falso) na config C;
  * EMA dos pesos do gerador (é ele que o treino devolve para avaliar);
  * grade de amostras fixas a cada `sample_every` épocas + checkpoints para retomar.

Uso (Colab, depois de collect/prepare do pokemon_gan.py):
    import pokemon_gan as pg, pokemon_gan_v2 as v2
    v2.smoke_test()                      # confere execução e formatos em ~1 min
    g, folder = v2.train(df, norm, name='B', epochs=100)
    pg.evaluate(g, folder, df, norm, split='val')

Integração: último lote parcial incluído, checkpoints por época/históricos, assinatura
de compatibilidade, bloqueio de sobrescrita e carregamento explícito do gerador EMA.
resume=True não restaura estados aleatórios; não equivale numericamente a treino contínuo.

Opções de configuração (patch D). Todas são chaves opcionais em CONFIGS[nome]; sem elas o
comportamento é idêntico ao anterior, então A, B e C e seus checkpoints não mudam:
  pool        'mean' (padrão) | 'sum'  -> agregação espacial no fim do discriminador
  proj_scale  True (padrão) | False    -> divide o termo de projeção por sqrt(dim)
  max_shift   inteiro (padrão 8)       -> deslocamento máximo, em pixels, do aumento
  attr_noise  float (padrão 0)         -> desvio do ruído gaussiano somado aos atributos
                                          numéricos padronizados (só no treino)
  attr_keep   lista de nomes de ATTRS  -> usa só esses atributos; os demais são zerados
                                          dentro das redes (G e D), no treino e na geração
  aux_types   float (padrão 0)         -> peso do classificador auxiliar de tipos (AC-GAN).
                                          D ganha uma saída de 18 logits; D aprende a
                                          classificar os tipos só em imagens REAIS e G é
                                          penalizado se a imagem gerada não for classificada
                                          com os tipos pedidos. 0 = desligado (sem camada nova).
  cutout      float (padrão 0)         -> fração do lado da imagem apagada por um quadrado em
                                          posição aleatória (DiffAugment, Zhao et al. 2020), em
                                          reais e falsas antes de D. Combate D decorando poucos
                                          dados. 0 = desligado (comportamento anterior).

Resolução: o tamanho vem das imagens (64 = pipeline antigo, 96 = sprites nativos da
pokemon_native96). O gerador começa em size/16 (4x4 ou 6x6) e dobra quatro vezes; o
discriminador reduz quatro vezes até size/16. Em 64 tudo é idêntico ao anterior.
"""

from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from tqdm.auto import tqdm

import pokemon_gan as pg
from pokemon_gan import ATTRS, TYPES, seed_all, condition

SN = nn.utils.spectral_norm
SIZES = (64, 96)
VERSION = "uploaded_cbn_ema_v2"
CONFIG_KEYS = {
    "loss",
    "projection",
    "cbn",
    "mismatch",
    "aug",
    "pool",
    "proj_scale",
    "max_shift",
    "attr_noise",
    "attr_keep",
    "aux_types",
    "cutout",
}


def make_cmask(attr_keep=None):
    """Máscara sobre as 26 posições da condição: tipos sempre ativos; atributos só se estiverem em attr_keep."""
    mask = torch.ones(len(TYPES) + len(ATTRS))
    if attr_keep is not None:
        unknown = set(attr_keep) - set(ATTRS)
        if unknown:
            raise ValueError(f"Atributos desconhecidos em attr_keep: {sorted(unknown)}")
        for i, a in enumerate(ATTRS):
            mask[len(TYPES) + i] = float(a in attr_keep)
    return mask


def type_only_condition(types):
    """18 type indicators + 8 masked zeros; no numeric attributes are required."""
    if not 1 <= len(set(types)) <= 2 or any(t not in TYPES for t in types):
        raise ValueError("Forneça um ou dois tipos válidos")
    c = torch.zeros(len(TYPES) + len(ATTRS), dtype=torch.float32)
    c[: len(TYPES)] = torch.tensor([t in types for t in TYPES], dtype=torch.float32)
    return c


# ---------------------------------------------------------------- dados
def load_tensors(df, norm, device):
    """Carrega imagens ([-1,1]) e condições (26) de um DataFrame como tensores no device."""
    if df.empty:
        raise ValueError("Partição de treino vazia")
    xs, cs = [], []
    for _, r in df.iterrows():
        img = np.array(Image.open(r.path).convert("RGB"), dtype=np.float32)
        if img.shape[0] != img.shape[1] or img.shape[0] not in SIZES:
            raise ValueError(f"Sprite {img.shape[:2]} fora de {SIZES}: {r.path}")
        if xs and img.shape[0] != xs[0].shape[1]:
            raise ValueError(f"Tamanhos misturados no dataset: {r.path}")
        xs.append(torch.from_numpy(img).permute(2, 0, 1) / 127.5 - 1)
        cs.append(condition(r.types, r[ATTRS].to_numpy(float), norm))
    return torch.stack(xs).to(device), torch.stack(cs).to(device)


def cutout(x, ratio=0.5):
    """Zera (valor 0 em [-1,1]) um quadrado de lado ratio*tamanho em posição aleatória por imagem.
    Igual ao cutout do DiffAugment: multiplicação por máscara, diferenciável para G."""
    if not 0 < ratio < 1:
        raise ValueError("cutout deve estar em (0, 1)")
    n, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    oy = torch.randint(0, h + (1 - ch % 2), (n, 1, 1), device=x.device)
    ox = torch.randint(0, w + (1 - cw % 2), (n, 1, 1), device=x.device)
    gb, gy, gx = torch.meshgrid(
        torch.arange(n, device=x.device),
        torch.arange(ch, device=x.device),
        torch.arange(cw, device=x.device),
        indexing="ij",
    )
    gy = (gy + oy - ch // 2).clamp(0, h - 1)
    gx = (gx + ox - cw // 2).clamp(0, w - 1)
    mask = torch.ones(n, h, w, dtype=x.dtype, device=x.device)
    mask[gb, gy, gx] = 0
    return x * mask.unsqueeze(1)


def augment(x, max_shift=8):
    """Espelhamento horizontal + deslocamento inteiro (até max_shift px), com borda replicada (fundo branco)."""
    n, _, h, w = x.shape
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(3), x)
    k = torch.randint(-max_shift, max_shift + 1, (n, 2), device=x.device).float()
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = 2 * k[:, 0] / w
    theta[:, 1, 2] = 2 * k[:, 1] / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(
        x, grid, mode="nearest", padding_mode="border", align_corners=False
    )


def save_grid(x, path, ncol=8, scale=3):
    a = (
        ((x.detach().cpu().permute(0, 2, 3, 1).numpy() + 1) * 127.5)
        .clip(0, 255)
        .astype("uint8")
    )
    if not len(a):
        raise ValueError("Grade vazia")
    if len(a) % ncol:
        a = np.concatenate(
            [a, np.full((ncol - len(a) % ncol, *a.shape[1:]), 255, dtype=np.uint8)]
        )
    rows = [np.concatenate(list(a[i : i + ncol]), 1) for i in range(0, len(a), ncol)]
    im = Image.fromarray(np.concatenate(rows, 0))
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(path)


# ---------------------------------------------------------------- modelos
class CondBN(nn.Module):
    """BatchNorm sem parâmetros próprios; ganho e viés vêm da condição."""

    def __init__(self, ch, c):
        super().__init__()
        self.bn = nn.BatchNorm2d(ch, affine=False)
        self.gain = nn.Linear(c, ch)
        self.bias = nn.Linear(c, ch)
        nn.init.zeros_(self.gain.weight)
        nn.init.ones_(self.gain.bias)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)

    def forward(self, x, c):
        return (
            self.bn(x) * self.gain(c)[:, :, None, None] + self.bias(c)[:, :, None, None]
        )


class Generator(nn.Module):
    def __init__(self, z=96, c=26, width=48, cbn=True, cmask=None, size=64):
        super().__init__()
        if size not in SIZES:
            raise ValueError(f"size deve ser um de {SIZES}")
        self.z = z
        self.size = size
        self.base = size // 16  # 4 (64) ou 6 (96)
        self.cbn = cbn
        self.register_buffer(
            "cmask",
            make_cmask() if cmask is None else cmask.clone().float(),
            persistent=False,
        )
        self.fc = nn.Linear(z + c, width * 8 * self.base * self.base)
        chans = [width * 8, width * 4, width * 2, width]
        mk = (lambda ch: CondBN(ch, c)) if cbn else (lambda ch: nn.BatchNorm2d(ch))
        self.bn0 = mk(chans[0])
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, 1, 1) for a, b in zip(chans[:-1], chans[1:])
        )
        self.bns = nn.ModuleList(mk(b) for b in chans[1:])
        self.out = nn.Conv2d(width, 3, 3, 1, 1)

    def _n(self, bn, h, c):
        return bn(h, c) if self.cbn else bn(h)

    def forward(self, z, c):
        c = c * self.cmask
        h = self.fc(torch.cat([z, c], 1)).view(len(z), -1, self.base, self.base)
        h = F.relu(self._n(self.bn0, h, c))
        for conv, bn in zip(self.convs, self.bns):  # 4 -> 8 -> 16 -> 32 (96: 6 -> 12 -> 24 -> 48)
            h = F.relu(
                self._n(bn, conv(F.interpolate(h, scale_factor=2, mode="nearest")), c)
            )
        h = F.interpolate(h, scale_factor=2, mode="nearest")  # 32 -> 64 (96: 48 -> 96)
        return torch.tanh(self.out(h))


class Discriminator(nn.Module):
    def __init__(
        self,
        c=26,
        width=48,
        projection=True,
        pool="mean",
        proj_scale=True,
        cmask=None,
        aux_types=False,
    ):
        super().__init__()
        self.projection = projection
        if pool not in ("mean", "sum"):
            raise ValueError("pool deve ser 'mean' ou 'sum'")
        self.pool = pool
        self.proj_scale = proj_scale
        self.register_buffer(
            "cmask",
            make_cmask() if cmask is None else cmask.clone().float(),
            persistent=False,
        )
        a = 3 if projection else 3 + c
        layers = []
        for b in [width, width * 2, width * 4, width * 8]:  # 64 -> 32 -> 16 -> 8 -> 4 (96: ... -> 6)
            layers += [SN(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)]
            a = b
        self.net = nn.Sequential(*layers)
        self.score = SN(nn.Linear(a, 1))
        self.embed = SN(nn.Linear(c, a, bias=False)) if projection else None
        # classificador auxiliar (AC-GAN): só existe quando pedido, então checkpoints antigos carregam iguais
        self.aux = SN(nn.Linear(a, len(TYPES))) if aux_types else None

    def forward(self, x, c, return_aux=False):
        c = c * self.cmask
        if not self.projection:
            x = torch.cat(
                [x, c[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1
            )
        features = self.net(x)
        h = features.mean((2, 3)) if self.pool == "mean" else features.sum((2, 3))
        out = self.score(h).squeeze(1)
        if self.projection:
            scale = h.shape[1] ** 0.5 if self.proj_scale else 1.0
            out = out + (h * self.embed(c)).sum(1) / scale
        if not return_aux:
            return out
        if self.aux is None:
            raise ValueError("Discriminador sem classificador auxiliar (aux_types=0)")
        # média espacial: a escala dos logits não depende de pool='sum'
        return out, self.aux(features.mean((2, 3)))


CONFIGS = {
    "A": dict(loss="bce", projection=False, cbn=False, mismatch=False, aug=True),
    "B": dict(loss="hinge", projection=True, cbn=True, mismatch=False, aug=True),
    "C": dict(loss="hinge", projection=True, cbn=True, mismatch=True, aug=True),
}
# Patch D: cada passo muda UMA coisa em relação ao anterior (partindo de B), para isolar o efeito.
CONFIGS["D1"] = {
    **CONFIGS["B"],
    "pool": "sum",
    "proj_scale": False,
}  # item 1: discriminador
CONFIGS["D1s"] = {
    **CONFIGS["B"],
    "pool": "sum",
}  # alternativa a D1 se D ficar forte demais (mantém /sqrt(dim))
CONFIGS["D2"] = {**CONFIGS["D1"], "max_shift": 4}  # item 2: aumento
CONFIGS["D3"] = {**CONFIGS["D2"], "attr_noise": 0.1}  # item 3a: ruído nos atributos
CONFIGS["D3k"] = {
    **CONFIGS["D2"],
    "attr_keep": ["hp", "attack", "height", "weight"],
}  # item 3b: menos atributos
CONFIGS["D_shift2"] = {**CONFIGS["D3"], "max_shift": 2}
CONFIGS["D"] = {
    **CONFIGS["D3"]
}  # configuração final: ajuste depois de ver os testes isolados
# E changes only the active condition relative to B; no jitter or D pooling changes.
CONFIGS["E_tipos"] = {**CONFIGS["B"], "attr_keep": []}
# D_ac muda UMA coisa em relação a D: classificador auxiliar de tipos (AC-GAN), peso 1.
CONFIGS["D_ac"] = {**CONFIGS["D"], "aux_types": 1.0}
# D_ac_cut muda UMA coisa em relação a D_ac: cutout de 0,3 do lado (03/12/2026). Em 96x96 a separação
# d_real - d_fake crescia até a época 800 (D decorando 719 sprites). 0,5 (padrão do DiffAugment)
# apagaria quase toda figura pequena (lado mediano 59 px); 0,3 apaga um quadrado de ~29 px.
CONFIGS["D_ac_cut"] = {**CONFIGS["D_ac"], "cutout": 0.3}
for _name, _cfg in CONFIGS.items():
    _bad = set(_cfg) - CONFIG_KEYS
    if _bad:
        raise ValueError(f"Chaves desconhecidas em CONFIGS[{_name!r}]: {sorted(_bad)}")


def training_condition(c, cfg):
    """Jitter only standardized numeric attributes; no noise is used at evaluation."""
    sigma = float(cfg.get("attr_noise", 0.0))
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("attr_noise deve ser finito e não negativo")
    if sigma == 0:
        return c
    result = c.clone()
    result[:, len(TYPES) :] += sigma * torch.randn_like(result[:, len(TYPES) :])
    return result


def training_diagnostics(folder, window=20):
    """Loss 1.5 is a diagnostic target, never a quality guarantee; hinge is unbounded."""
    folder = Path(folder)
    history = pd.read_csv(folder / "history.csv")
    tail = history.tail(window)
    adv = tail["d_adv_loss"] if "d_adv_loss" in tail else None
    result = dict(
        epochs=len(history),
        window=len(tail),
        d_loss_tail=float(tail.d_loss.mean()),
        g_loss_tail=float(tail.g_loss.mean()),
        d_real_tail=float(tail.d_real.mean()),
        d_fake_tail=float(tail.d_fake.mean()),
        gap_tail=float((tail.d_real - tail.d_fake).mean()),
        fraction_d_loss_below_1_5=float((history.d_loss < 1.5).mean()),
        adv_loss_tail=float(adv.mean()) if adv is not None else None,
        caveat="Hinge não tem máximo 2. Mismatch aumenta a perda total de C; perdas e gap não provam qualidade.",
    )
    (folder / "training_diagnostics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return result


# ---------------------------------------------------------------- treino
def load_generator(path, device="cpu"):
    """Carrega o gerador EMA, usado nas grades e na avaliação padronizada."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("version") != VERSION:
        raise ValueError("Checkpoint não pertence ao módulo CBN/EMA integrado.")
    g = Generator(
        width=ck["width"],
        cbn=ck["config"]["cbn"],
        cmask=make_cmask(ck["config"].get("attr_keep")),
        size=ck.get("size", 64),  # checkpoints antigos não gravavam o tamanho: eram 64
    ).to(device)
    g.load_state_dict(ck["ema"])
    return g.eval()


def train(
    df,
    norm,
    name="B",
    epochs=100,
    seed=42,
    batch=32,
    width=48,
    resume=False,
    sample_every=10,
    ema_decay=0.999,
    lr_g=2e-4,
    lr_d=2e-4,
    checkpoint_every=50,
):
    if (
        min(epochs, batch, width, sample_every, checkpoint_every) < 1
        or not 0 <= ema_decay < 1
    ):
        raise ValueError("Hiperparâmetros de treino inválidos")
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = copy.deepcopy(CONFIGS[name])
    bce = cfg["loss"] == "bce"
    bad = set(cfg) - CONFIG_KEYS
    if bad:
        raise ValueError(f"Chaves desconhecidas na configuração {name}: {sorted(bad)}")
    cmask = make_cmask(cfg.get("attr_keep")).to(device)
    attr_noise = float(cfg.get("attr_noise", 0.0))
    if not np.isfinite(attr_noise) or attr_noise < 0:
        raise ValueError("attr_noise inválido")
    if not isinstance(cfg.get("max_shift", 8), int) or cfg.get("max_shift", 8) < 0:
        raise ValueError("max_shift deve ser inteiro não negativo")
    aux_weight = float(cfg.get("aux_types", 0.0))
    if not np.isfinite(aux_weight) or aux_weight < 0:
        raise ValueError("aux_types deve ser finito e não negativo")
    n_types = len(TYPES)
    folder = pg.OUT / f"{name}_v2_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = folder / "last.pt"
    if ckpt.exists() and not resume:
        raise FileExistsError(
            f"{folder}: use resume=True ou outra pasta para iniciar um experimento."
        )
    X, C = load_tensors(df[df.split == "train"], norm, device)
    size = X.shape[-1]
    signature = dict(
        version=VERSION,
        width=width,
        batch=batch,
        seed=seed,
        config=cfg,
        norm=norm,
        ema_decay=ema_decay,
        lr_g=lr_g,
        lr_d=lr_d,
        data_hash=hashlib.sha256(
            df.sort_values("id").to_json(orient="records").encode()
        ).hexdigest(),
    )
    if size != 64:  # só registra quando difere: assinaturas dos checkpoints 64 continuam iguais
        signature["size"] = size
    N = len(X)
    steps = (N + batch - 1) // batch
    g = Generator(width=width, cbn=cfg["cbn"], cmask=cmask, size=size).to(device)
    d = Discriminator(
        width=width,
        projection=cfg["projection"],
        pool=cfg.get("pool", "mean"),
        proj_scale=cfg.get("proj_scale", True),
        cmask=cmask,
        aux_types=aux_weight > 0,
    ).to(device)
    ema = copy.deepcopy(g)
    for p in ema.parameters():
        p.requires_grad_(False)
    og = torch.optim.Adam(g.parameters(), lr=lr_g, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), lr=lr_d, betas=(0.5, 0.999))
    ms = cfg.get("max_shift", 8)
    cut = float(cfg.get("cutout", 0.0))
    if not 0 <= cut < 1:
        raise ValueError("cutout deve estar em [0, 1)")
    if not cfg["aug"]:
        aug = lambda x: x
    elif cut > 0:
        aug = lambda x: cutout(augment(x, max_shift=ms), cut)
    else:
        aug = lambda x: augment(x, max_shift=ms)

    # amostras fixas (mesmo z e mesmas condições em toda a grade) + referência real
    idx_fix = torch.linspace(0, N - 1, 16).long().to(device)
    fixed_z = torch.randn(16, g.z, generator=torch.Generator().manual_seed(123)).to(
        device
    )
    fixed_c = C[idx_fix]

    history, start, step = [], 0, 0
    if resume and ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if ck.get("signature") != signature:
            raise ValueError(
                "Checkpoint incompatível com dados/hiperparâmetros do módulo CBN/EMA."
            )
        g.load_state_dict(ck["g"])
        d.load_state_dict(ck["d"])
        ema.load_state_dict(ck["ema"])
        og.load_state_dict(ck["og"])
        od.load_state_dict(ck["od"])
        history, start, step = ck["history"], ck["epoch"], ck["step"]

    save_grid(X[idx_fix], folder / "reference_real.png")
    fixed_rows = df[df.split == "train"].iloc[idx_fix.cpu().tolist()]
    fixed_rows[["id", "types"] + ATTRS].to_json(
        folder / "reference_conditions.json", orient="records", indent=2
    )
    torch.save(
        dict(z=fixed_z.cpu(), c=fixed_c.cpu(), ids=fixed_rows.id.tolist()),
        folder / "fixed_samples.pt",
    )
    (folder / "training.json").write_text(json.dumps(signature, indent=2))
    import platform

    metadata = dict(
        pool=cfg.get("pool", "mean"),
        proj_scale=cfg.get("proj_scale", True),
        max_shift=ms,
        cutout=cut,
        flip_probability=0.5,
        attr_noise=attr_noise,
        active_attrs=cfg.get("attr_keep", ATTRS),
        aux_types=aux_weight,
        width=width,
        image_size=size,
        ema_decay=ema_decay,
        python=platform.python_version(),
        torch=torch.__version__,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        source_sha256={
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in ["pokemon_gan.py", "pokemon_gan_v2.py"]
        },
        rng_resume="legacy v2 checkpoints do not restore random states",
    )
    (folder / "effective_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf8"
    )

    for epoch in tqdm(range(start, epochs), desc=f"cGAN {name}"):
        g.train()
        d.train()
        perm = torch.randperm(N, device=device)
        acc = np.zeros(8)
        for k in range(steps):
            idx = perm[k * batch : (k + 1) * batch]
            real, c = X[idx], C[idx]
            n = len(idx)
            c = training_condition(c, cfg)  # mesma condição perturbada para G e D
            fake = g(torch.randn(n, g.z, device=device), c)
            target_types = c[:, :n_types]  # multi-hot; o ruído só atinge atributos
            ld_zero = fake.new_zeros(())
            aux_d_loss = ld_zero
            if aux_weight > 0:
                dr, real_logits = d(aug(real), c, return_aux=True)
                # AC só em reais: classificar falsas no D tende a reduzir diversidade
                aux_d_loss = F.binary_cross_entropy_with_logits(real_logits, target_types)
            else:
                dr = d(aug(real), c)
            dfk = d(aug(fake.detach()), c)
            ld = (
                (F.softplus(-dr).mean() + F.softplus(dfk).mean())
                if bce
                else (F.relu(1 - dr).mean() + F.relu(1 + dfk).mean())
            )
            adv_loss = ld
            mismatch_loss = ld.new_zeros(())
            if cfg["mismatch"]:  # real + condição errada deve ser rejeitada
                dw = d(aug(real), c[torch.randperm(n, device=device)])
                mismatch_loss = 0.5 * (
                    F.softplus(dw).mean() if bce else F.relu(1 + dw).mean()
                )
                ld = ld + mismatch_loss
            ld = ld + aux_weight * aux_d_loss
            if not torch.isfinite(ld):
                raise FloatingPointError("d_loss não finita")
            od.zero_grad(set_to_none=True)
            ld.backward()
            od.step()

            for p in d.parameters():
                p.requires_grad_(False)
            aux_g_loss = ld_zero
            if aux_weight > 0:
                pred, fake_logits = d(aug(fake), c, return_aux=True)
                aux_g_loss = F.binary_cross_entropy_with_logits(fake_logits, target_types)
            else:
                pred = d(aug(fake), c)
            lg_adv = F.softplus(-pred).mean() if bce else -pred.mean()
            lg = lg_adv + aux_weight * aux_g_loss
            if not torch.isfinite(lg):
                raise FloatingPointError("g_loss não finita")
            og.zero_grad(set_to_none=True)
            lg.backward()
            og.step()
            for p in d.parameters():
                p.requires_grad_(True)

            step += 1
            dec = min(ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), g.parameters()):
                    pe.mul_(dec).add_(p.detach(), alpha=1 - dec)
                for be, b in zip(ema.buffers(), g.buffers()):
                    be.copy_(b)
            acc += (
                np.array(
                    [
                        ld.item(),
                        lg.item(),
                        dr.mean().item(),
                        dfk.mean().item(),
                        adv_loss.item(),
                        mismatch_loss.item(),
                        aux_d_loss.item(),
                        aux_g_loss.item(),
                    ]
                )
                * n
            )
        acc /= N
        history.append(
            dict(
                epoch=epoch + 1,
                d_loss=acc[0],
                g_loss=acc[1],
                d_real=acc[2],
                d_fake=acc[3],
                d_adv_loss=acc[4],
                d_mismatch_loss=acc[5],
                d_gap=acc[2] - acc[3],
                d_aux_loss=acc[6],
                g_aux_loss=acc[7],
            )
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)

        if (epoch + 1) % sample_every == 0 or epoch + 1 == epochs:
            ema.eval()
            with torch.no_grad():
                save_grid(
                    ema(fixed_z, fixed_c), folder / f"samples_{epoch + 1:04d}.png"
                )
        ck = dict(
            g=g.state_dict(),
            d=d.state_dict(),
            ema=ema.state_dict(),
            og=og.state_dict(),
            od=od.state_dict(),
            epoch=epoch + 1,
            step=step,
            history=history,
            norm=norm,
            width=width,
            size=size,
            config=cfg,
            seed=seed,
            version=VERSION,
            signature=signature,
        )
        torch.save(ck, folder / "last.tmp")
        (folder / "last.tmp").replace(ckpt)
        if (epoch + 1) % checkpoint_every == 0 or epoch + 1 == epochs:
            torch.save(ck, folder / f"checkpoint_{epoch+1:04d}.pt")
    training_diagnostics(folder)
    pg.compare_bn_modes(ema, fixed_z, fixed_c, folder)
    return ema.eval(), folder


# ---------------------------------------------------------------- comparação de execuções
def plot_curves(folders, labels=None, save=None):
    """Sobrepõe as curvas de várias execuções: d_loss, separação d_real - d_fake e g_loss."""
    import matplotlib.pyplot as plt

    folders = [Path(f) for f in folders]
    labels = labels or [f.name for f in folders]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    for f, l in zip(folders, labels):
        h = pd.read_csv(f / "history.csv")
        axs[0].plot(h.epoch, h.d_loss, label=l)
        axs[1].plot(h.epoch, h.d_real - h.d_fake, label=l)
        axs[2].plot(h.epoch, h.g_loss, label=l)
    for ax, t in zip(
        axs,
        ["d_loss (hinge sem limite superior)", "separação d_real - d_fake", "g_loss"],
    ):
        ax.set_title(t)
        ax.set_xlabel("época")
        ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=140)
    return fig


# ---------------------------------------------------------------- teste de fumaça
def smoke_test(width=48, names=("A", "B", "C", "D", "E_tipos", "D_ac"), size=64):
    """Roda 2 épocas de A/B/C/D/E_tipos/D_ac com dados sintéticos. Confere execução, formatos e escrita de arquivos."""
    import tempfile

    temporary = tempfile.TemporaryDirectory()
    tmp = Path(temporary.name)
    old = pg.OUT
    pg.OUT = tmp / "outputs"
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        p = tmp / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(p)
        t = sorted(
            str(x)
            for x in rng.choice(TYPES, size=int(rng.integers(1, 3)), replace=False)
        )
        row = dict(id=i, types=t, path=str(p), split="train")
        row.update({a: int(rng.integers(5, 150)) for a in ATTRS})
        rows.append(row)
    df = pd.DataFrame(rows)
    vals = np.log1p(df[ATTRS].to_numpy(float))
    norm = dict(
        mean=vals.mean(0).tolist(),
        std=np.maximum(vals.std(0), 1e-6).tolist(),
        types=TYPES,
        attrs=ATTRS,
    )
    try:
        for name in names:
            g, folder = train(
                df, norm, name=name, epochs=2, batch=16, width=width, sample_every=1
            )
            out = g(
                torch.randn(4, g.z, device=next(g.parameters()).device),
                condition(["fire"], [50] * 8, norm)
                .to(next(g.parameters()).device)
                .repeat(4, 1),
            )
            assert out.shape == (4, 3, size, size), out.shape
            assert (folder / "samples_0002.png").exists() and (
                folder / "history.csv"
            ).exists()
            assert torch.isfinite(out).all()
            loaded = load_generator(folder / "last.pt")
            assert loaded.cbn == CONFIGS[name]["cbn"] and loaded.size == size
            keep = CONFIGS[name].get("attr_keep")
            if keep is not None:  # atributo fora de attr_keep não pode alterar a saída
                device_ = next(loaded.parameters()).device
                z_ = torch.randn(4, loaded.z, device=device_)
                c1 = condition(["fire"], [50] * 8, norm).to(device_).repeat(4, 1)
                c2 = c1.clone()
                c2[:, len(TYPES) + ATTRS.index("speed")] += 5
                with torch.no_grad():
                    assert torch.equal(
                        loaded(z_, c1), loaded(z_, c2)
                    ), "máscara de atributos falhou"
            _, resumed_folder = train(
                df,
                norm,
                name=name,
                epochs=3,
                batch=16,
                width=width,
                sample_every=1,
                resume=True,
            )
            assert pd.read_csv(resumed_folder / "history.csv").epoch.iloc[-1] == 3
            print(name, "ok", tuple(out.shape), float(out.min()), float(out.max()))
    finally:
        pg.OUT = old
        temporary.cleanup()
    print("smoke_test concluído")
