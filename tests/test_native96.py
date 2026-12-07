"""Checks do dataset 96 nativo e da rede/avaliação em 96. Sem rede: a PokeAPI é simulada."""
import io, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent  # tests/ -> raiz do projeto
for _p in (ROOT / "src", ROOT / ".testdeps"):  # módulos em src/; dependências locais opcionais
    if _p.exists(): sys.path.insert(0, str(_p))
import numpy as np
import pandas as pd
from PIL import Image
import torch
import pokemon_gan as pg
import pokemon_gan_v2 as v2
import pokemon_evaluation as ev
import pokemon_native96 as n96


def png(array):
    buf = io.BytesIO()
    Image.fromarray(array, "RGBA").save(buf, "PNG")
    return buf.getvalue()


class Native96(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_constants_and_official_partition(self):
        self.assertEqual(n96.TYPES, pg.TYPES)
        self.assertEqual(n96.ATTRS, pg.ATTRS)
        splits = pd.Series([n96.split_of(i) for i in range(1, 1026)]).value_counts()
        self.assertEqual(splits.to_dict(), {"train": 719, "test": 159, "val": 147})
        self.assertFalse(set(n96.PARTITION_V2["val"]) & set(n96.PARTITION_V2["test"]))

    def test_no_rescale_every_pixel_kept_and_centered(self):
        rng = np.random.default_rng(1)
        rgba = np.zeros((96, 96, 4), np.uint8)
        figure = rng.integers(0, 255, (30, 17, 3), dtype=np.uint8)
        rgba[60:90, 5:22, :3] = figure
        rgba[60:90, 5:22, 3] = 255
        image, info = n96.native_sprite(png(rgba))
        a = np.asarray(image)
        self.assertEqual(a.shape, (96, 96, 3))
        y0, x0 = (96 - 30) // 2, (96 - 17) // 2
        self.assertTrue(np.array_equal(a[y0 : y0 + 30, x0 : x0 + 17], figure))
        a2 = a.copy()
        a2[y0 : y0 + 30, x0 : x0 + 17] = 255
        self.assertTrue((a2 == 255).all(), "fundo deve ser branco")
        self.assertEqual((info["figure_width"], info["figure_height"]), (17, 30))
        big = np.zeros((120, 120, 4), np.uint8)
        big[:, :, 3] = 255
        with self.assertRaises(ValueError):
            n96.native_sprite(png(big))
        with self.assertRaises(ValueError):
            n96.native_sprite(png(np.zeros((96, 96, 4), np.uint8)))

    def fake_fetch(self, root, url, binary=False):
        rng = np.random.default_rng(abs(hash(url)) % 2**32)
        if binary:
            rgba = np.zeros((96, 96, 4), np.uint8)
            rgba[20:70, 30:60, :3] = rng.integers(0, 255, (50, 30, 3), dtype=np.uint8)
            rgba[20:70, 30:60, 3] = 255
            return png(rgba)
        i = int(url.rstrip("/").split("/")[-1])
        if "pokemon-species" in url:
            return {"evolution_chain": {"url": f"chain/{i}"}}
        return {
            "name": f"p{i}",
            "types": [{"type": {"name": pg.TYPES[i % 18]}}],
            "sprites": {"front_default": f"https://example/sprites/{i}.png"},
            "stats": [{"stat": {"name": a}, "base_stat": 10 + i} for a in pg.ATTRS[:6]],
            "height": 3 + i,
            "weight": 30 + i,
        }

    def test_collect_load_and_partition(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(n96, "fetch", self.fake_fetch):
            root = Path(temp) / "data"
            df, norm = n96.collect(root, limit=60, workers=4)
            self.assertEqual(len(df), 60)
            self.assertTrue((df.id.map(n96.split_of) == df.split).all())
            self.assertTrue(n96.manifest_path(root).exists())
            self.assertTrue((root / "preview_rgb96.png").exists())
            df2, norm2 = n96.load(root)
            self.assertEqual(norm, norm2)
            with Image.open(df2.path.iloc[0]) as im:
                self.assertEqual(im.size, (96, 96))
            bad = df2.copy()
            bad.loc[bad.split == "val", "split"] = "train"
            with self.assertRaises(ValueError):
                n96.check_partition(bad)

    def test_gray_mode_same_partition_and_equal_channels(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(n96, "fetch", self.fake_fetch):
            root = Path(temp) / "data"
            rgb, _ = n96.collect(root, limit=40, workers=2, mode="rgb")
            gray, norm = n96.collect(root, limit=40, workers=2, mode="gray")
            self.assertTrue((root / "manifest_gray96.json").exists() and (root / "preview_gray96.png").exists())
            self.assertEqual(rgb.split.tolist(), gray.split.tolist())
            self.assertTrue(gray.preprocess.eq("native96_gray_v1").all())
            for p_rgb, p_gray in zip(rgb.path[:5], gray.path[:5]):
                a = np.asarray(Image.open(p_gray).convert("RGB")).astype(int)
                self.assertTrue((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
                c = np.asarray(Image.open(p_rgb).convert("RGB")).astype(float)
                expected = np.round(c @ np.array([0.299, 0.587, 0.114])).clip(0, 255)
                self.assertLessEqual(np.abs(a[..., 0] - expected).max(), 1)
                self.assertTrue((a[c.min(-1) == 255] == 255).all(), "fundo branco continua branco")
            df2, norm2 = n96.load(root, mode="gray")
            self.assertEqual(norm, norm2)
            with self.assertRaises(ValueError):
                n96.load(root, mode="sepia")

    def test_binary_modes_geometry_and_strokes(self):
        rgba = np.zeros((96, 96, 4), np.uint8)
        rgba[10:20, 30:40, :3] = 200  # figura clara 10x10
        rgba[10:20, 30:40, 3] = 255
        rgba[14, 34, :3] = 10  # um traço escuro no interior
        rgba[12, 32, 3] = 100  # semitransparente: vira fundo nos modos binários
        image, _ = n96.native_sprite(png(rgba))
        y0, x0 = (96 - 10) // 2, (96 - 10) // 2
        sil = np.asarray(n96.to_binary(n96.native_rgba(png(rgba)), "silhouette"))
        out = np.asarray(n96.to_binary(n96.native_rgba(png(rgba)), "outline"))
        line = np.asarray(n96.to_binary(n96.native_rgba(png(rgba)), "lineart"))
        for a in (sil, out, line):
            self.assertEqual(a.shape, (96, 96, 3))
            self.assertTrue(set(np.unique(a)) <= {0, 255})
            self.assertTrue((a[..., 0] == a[..., 2]).all())
        black = sil[..., 0] == 0
        ys, xs = np.nonzero(black)
        self.assertEqual((ys.min(), xs.min(), ys.max(), xs.max()), (y0, x0, y0 + 9, x0 + 9), "mesma posição do RGB")
        self.assertFalse(black[y0 + 2, x0 + 2], "alfa < 128 é fundo")
        # perímetro do quadrado 10x10 (36) + os 4 vizinhos do furo deixado pelo pixel semitransparente
        self.assertEqual(int((out[..., 0] == 0).sum()), 40)
        self.assertTrue(all(out[y0 + 2 + dy, x0 + 2 + dx, 0] == 0 for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]))
        self.assertTrue(line[y0 + 4, x0 + 4, 0] == 0 and out[y0 + 4, x0 + 4, 0] == 255, "traço escuro só no lineart")
        self.assertTrue(np.array_equal(np.asarray(image)[y0 + 4, x0 + 4], [10, 10, 10]))
        with self.assertRaises(ValueError):
            n96.binary_shape(n96.native_rgba(png(rgba)), "gray")

    def test_lineart_collect_and_only_type(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(n96, "fetch", self.fake_fetch):
            root = Path(temp) / "data"
            full, full_norm = n96.collect(root, limit=90, workers=2, mode="lineart")
            self.assertTrue(full.preprocess.eq("native96_lineart_v1").all())
            self.assertTrue((root / "manifest_lineart96.json").exists())
            df, norm = n96.load_or_collect(root, mode="lineart", only_type="water")
            self.assertTrue(df.types.map(lambda t: "water" in t).all() and len(df) == 5)
            self.assertTrue((df.id.map(n96.split_of) == df.split).all(), "partição oficial mantida")
            self.assertNotEqual(norm["mean"], full_norm["mean"], "normalização do treino filtrado")
            self.assertTrue((root / "normalization_lineart96_water.json").exists())
            self.assertEqual(n96.dataset_tag("lineart", "water"), "lineart96_water")
            with self.assertRaises(ValueError):
                n96.filter_type(full, "plasma")

    def test_cutout_augmentation(self):
        x = torch.full((6, 3, 96, 96), 0.5, requires_grad=True)
        y = v2.cutout(x, 0.3)
        erased = (y == 0).float().mean((1, 2, 3))
        self.assertTrue(((erased > 0) & (erased <= (29 / 96) ** 2 + 1e-6)).all())
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(v2.CONFIGS["D_ac_cut"], {**v2.CONFIGS["D_ac"], "cutout": 0.3})
        self.assertNotIn("cutout", v2.CONFIGS["D"])
        with self.assertRaises(ValueError):
            v2.cutout(x, 1.0)

    def test_generator_and_discriminator_96(self):
        g = v2.Generator(width=4, size=96).eval()
        out = g(torch.randn(2, g.z), torch.zeros(2, 26))
        self.assertEqual(tuple(out.shape), (2, 3, 96, 96))
        g64 = v2.Generator(width=4)
        self.assertEqual(g64.fc.out_features, 4 * 8 * 16)  # 64 inalterado
        for cfg in ["A", "D"]:
            d = v2.Discriminator(width=4, projection=v2.CONFIGS[cfg]["projection"], pool=v2.CONFIGS[cfg].get("pool", "mean"))
            self.assertEqual(tuple(d(out, torch.zeros(2, 26)).shape), (2,))
        with self.assertRaises(ValueError):
            v2.Generator(size=80)

    def test_smoke_train_resume_load_96(self):
        v2.smoke_test(width=4, names=("D", "D_ac", "D_ac_cut"), size=96)

    def test_evaluate_and_latent_diagnostic_96(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(3)
            rows = []
            for i in range(14):
                path = root / f"{i}.png"
                Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)).save(path)
                row = dict(id=i, path=str(path), types=["fire"] if i % 2 else ["water"],
                           split="train" if i < 8 else "val" if i < 12 else "test")
                row.update({a: float(i + 5 + j) for j, a in enumerate(pg.ATTRS)})
                rows.append(row)
            df = pd.DataFrame(rows)
            x = np.log1p(df[df.split == "train"][pg.ATTRS].to_numpy(float))
            norm = dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), attrs=pg.ATTRS, types=pg.TYPES)
            clf = ev.train_type_classifier(df, norm, root / "clf", epochs=1, batch=4, width=4, device="cpu")
            g = v2.Generator(width=4, size=96).eval()
            metrics = pg.evaluate(g, root / "report", df, norm, n=4, type_classifier=clf)
            self.assertTrue((root / "report" / "gallery_val.png").exists())
            self.assertTrue(np.isfinite(metrics.diversity_coarse).all())
            ref = json.loads((root / "report" / "real_reference_val.json").read_text(encoding="utf8"))
            self.assertEqual(ref["heldout_count"], 4)
            result = ev.latent_diagnostic(g, root / "latent", ["water"], [50] * 8, norm, n=4)
            self.assertIn("varying_z_diversity_coarse", result)
            with Image.open(root / "latent" / "vary_z_fixed_c.png") as grid:
                self.assertEqual(grid.size, (4 * 96, 96))


if __name__ == "__main__":
    unittest.main()
