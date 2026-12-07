"""Checks sintéticos das variantes de dataset; não avaliam qualidade visual."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # tests/ -> raiz do projeto
for _p in (ROOT / "src", ROOT / ".testdeps"):  # módulos em src/; dependências locais opcionais
    if _p.exists(): sys.path.insert(0, str(_p))
import numpy as np
import pandas as pd
import torch
from PIL import Image

import pokemon_gan as pg
import pokemon_silhouette as sil


def sprite_bytes(width, height, color, stroke=None, offset=0):
    """Sprite RGBA: retângulo opaco sobre fundo transparente, com um traço escuro opcional."""
    a = np.zeros((96, 96, 4), np.uint8)
    y0, x0 = 10 + offset, 20
    a[y0 : y0 + height, x0 : x0 + width] = (*color, 255)
    if stroke is not None:
        a[y0 + height // 2, x0 + 2 : x0 + width - 2] = (*stroke, 255)
    buffer = io.BytesIO()
    Image.fromarray(a, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


def make_root(tmp):
    """manifest_v2 + cache + sprites_v2 sintéticos, com partição fixa."""
    root = Path(tmp) / "data"
    (root / "cache").mkdir(parents=True)
    (root / "sprites_v2").mkdir()
    specs = [
        # id, tipos, split, sprite (dois sprites com a MESMA silhueta em partições diferentes)
        (1, ["fire"], "train", sprite_bytes(40, 30, (200, 60, 30))),
        (2, ["fire", "flying"], "train", sprite_bytes(30, 50, (220, 90, 20), stroke=(10, 10, 10))),
        (3, ["water"], "train", sprite_bytes(50, 20, (30, 90, 200))),
        (4, ["fire"], "val", sprite_bytes(40, 30, (90, 200, 30))),
        (5, ["water", "ice"], "val", sprite_bytes(25, 45, (60, 160, 220))),
        (6, ["fire", "rock"], "test", sprite_bytes(44, 36, (120, 100, 80), offset=4)),
        (7, ["water"], "test", sprite_bytes(36, 36, (20, 40, 180))),
        (8, ["fire", "ghost"], "train", sprite_bytes(28, 40, (100, 30, 140))),
    ]
    rows = []
    for i, types, split, raw in specs:
        url = f"https://example.invalid/{i}.png"
        (root / "cache" / hashlib.sha256(url.encode()).hexdigest()).write_bytes(raw)
        image = pg.preprocess_sprite(Image.open(io.BytesIO(raw)))
        path = root / "sprites_v2" / f"{i}.png"
        image.save(path)
        row = dict(
            id=i,
            name=f"p{i}",
            family=f"family{i}",
            types=sorted(types),
            path=path.as_posix(),
            sprite_url=url,
            preprocess=pg.PREPROCESS,
            sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            group=f"family{i}",
            split=split,
        )
        row.update({a: 40 + 7 * i + k for k, a in enumerate(pg.ATTRS)})
        rows.append(row)
    pd.DataFrame(rows).to_json(root / "manifest_v2.json", orient="records", indent=2)
    return root


class SilhouetteChecks(unittest.TestCase):
    def test_geometry_matches_rgb_preprocessing(self):
        raw = sprite_bytes(37, 23, (200, 60, 30), stroke=(5, 5, 5))
        rgb = np.asarray(pg.preprocess_sprite(Image.open(io.BytesIO(raw))))
        mask = sil.alpha_mask(sil.fitted_rgba(raw))
        np.testing.assert_array_equal(mask, (rgb != 255).any(-1))

    def test_modes_are_black_and_white_and_nested(self):
        rgba = sil.fitted_rgba(sprite_bytes(40, 40, (200, 60, 30), stroke=(5, 5, 5)))
        shapes = {m: sil.shape(rgba, m) for m in sil.MODES}
        self.assertTrue((shapes["outline"] <= shapes["silhouette"]).all())
        self.assertLess(shapes["outline"].sum(), shapes["silhouette"].sum())
        self.assertTrue((shapes["outline"] <= shapes["lineart"]).all())
        self.assertGreater(shapes["lineart"].sum(), shapes["outline"].sum())  # traço interno
        image = np.asarray(sil.render(shapes["lineart"]))
        self.assertEqual(image.shape, (64, 64, 3))
        self.assertTrue(set(np.unique(image)) <= {0, 255})
        self.assertTrue((image[..., 0] == image[..., 2]).all())

    def test_build_keeps_protected_split_and_reports_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            df, norm = sil.build(root, "silhouette", allow_download=False)
            source = pd.read_json(root / "manifest_v2.json")
            merged = df.merge(source, on="id", suffixes=("", "_v2"))
            self.assertTrue((merged.split == merged.split_v2).all())
            # ids 1 (treino) e 4 (validação) têm a mesma silhueta: reportado, não reparticionado
            self.assertIn([("train", 1), ("val", 4)], sil.cross_split_duplicates(df))
            self.assertTrue((df.preprocess == pg.PREPROCESS + "+silhouette").all())
            with self.assertRaises(FileExistsError):
                sil.build(root, "silhouette", allow_download=False)
            loaded, loaded_norm = sil.load(root, "silhouette")
            self.assertEqual(sorted(loaded.id), sorted(df.id))
            np.testing.assert_allclose(loaded_norm["mean"], norm["mean"])
            sample = pg.Sprites(loaded, loaded_norm)[0]
            self.assertEqual(tuple(sample[0].shape), (3, 64, 64))
            self.assertEqual(tuple(sample[1].shape), (26,))

    def test_only_type_subset_never_resplits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            df, _ = sil.build(root, "outline", only_type="fire", allow_download=False)
            self.assertTrue(df.types.map(lambda t: "fire" in t).all())
            self.assertEqual(
                dict(zip(df.id, df.split)),
                {1: "train", 2: "train", 4: "val", 6: "test", 8: "train"},
            )
            self.assertTrue((root / "normalization_outline_fire.json").exists())
            rgb, rgb_norm = sil.load(root, "rgb", only_type="water")
            self.assertEqual(sorted(rgb.id), [3, 5, 7])
            self.assertFalse((root / "normalization_v2.json").exists())
            self.assertTrue((root / "normalization_rgb_water.json").exists())
            summary = sil.type_summary(df, "fire")
            self.assertIn("(sem segundo tipo)", summary.index)

    def test_evaluation_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            full = pd.read_json(root / "manifest_v2.json")
            norm = sil.make_norm(full)
            self.assertEqual(
                [(l, t) for l, t, _ in sil.evaluation_cases(full, norm)],
                [(l, t) for l, t, _ in pg.evaluation_conditions(full, norm)],
            )
            subset = sil.filter_type(full, "fire")
            cases = sil.evaluation_cases(subset, sil.make_norm(subset), "fire")
            labels = [c[0] for c in cases]
            self.assertEqual(labels[:3], ["comum", "rara", "combinacao_ausente"])
            self.assertTrue(all("fire" in t for _, t, _ in cases))
            for _, t, a in cases:
                pg.condition(t, a, norm)  # pedidos válidos

    def test_type_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            counts = sil.type_counts(pd.read_json(make_root(tmp) / "manifest_v2.json"))
            fire = counts.set_index("tipo").loc["fire"]
            self.assertEqual((fire.train, fire.val, fire.test), (3, 1, 1))

    def test_multi_hot_linear_equals_type_embeddings(self):
        """Projeção linear do multi-hot = soma de nn.Embedding nos índices dos tipos presentes."""
        torch.manual_seed(0)
        linear = torch.nn.Linear(len(pg.TYPES), 12, bias=False)
        embedding = torch.nn.Embedding(len(pg.TYPES), 12)
        embedding.weight.data.copy_(linear.weight.data.T)
        for types in [["fire"], ["fire", "flying"], ["dragon", "ground"]]:
            hot = pg.condition(types, [50] * 8, dict(mean=[0] * 8, std=[1] * 8))[: len(pg.TYPES)]
            index = torch.tensor([pg.TYPES.index(t) for t in types])
            torch.testing.assert_close(linear(hot), embedding(index).sum(0))


if __name__ == "__main__":
    unittest.main()
