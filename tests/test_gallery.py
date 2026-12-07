"""Galeria padronizada, condições reservadas e avaliação às cegas, com dados sintéticos em 96."""
import json, sys, tempfile, unittest
from pathlib import Path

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
import pokemon_gallery as gal


def fixture(root, n=30, size=96):
    rng = np.random.default_rng(5)
    combos = [["water"], ["fire"], ["grass", "poison"], ["water", "flying"], ["normal"], ["bug", "flying"]]
    rows = []
    for i in range(n):
        path = root / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)
        row = dict(id=i, name=f"p{i}", path=str(path), types=sorted(combos[i % len(combos)]),
                   split="train" if i < 18 else "val" if i < 24 else "test")
        row.update({a: float(10 + i + j) for j, a in enumerate(pg.ATTRS)})
        rows.append(row)
    rows[17]["types"] = ["dragon", "ice"]  # combinação com 1 exemplo no treino (rara)
    df = pd.DataFrame(rows)
    x = np.log1p(df[df.split == "train"][pg.ATTRS].to_numpy(float))
    norm = dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), attrs=pg.ATTRS, types=pg.TYPES)
    return df, norm


class Gallery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_standard_conditions_use_only_train(self):
        with tempfile.TemporaryDirectory() as temp:
            df, _ = fixture(Path(temp))
            conds = gal.standard_conditions(df)
            groups = pd.Series([c["group"] for c in conds]).value_counts()
            self.assertEqual(groups["tipo"], 18)
            train = set(df[df.split == "train"].types.map(gal._key))
            for c in conds:
                key = gal._key(c["types"])
                if c["group"] == "ausente":
                    self.assertNotIn(key, train)
                if c["group"] in ("frequente", "rara"):
                    self.assertIn(key, train)
                    self.assertEqual(len(c["types"]), 2)
            self.assertIn("dragon+ice", [gal._key(c["types"]) for c in conds if c["group"] == "rara"])
            # test não influencia: trocar tipos do teste não muda a lista
            df2 = df.copy()
            df2["types"] = [["ghost", "steel"] if s == "test" else t for s, t in zip(df2.split, df2.types)]
            self.assertEqual([gal._key(c["types"]) for c in conds],
                             [gal._key(c["types"]) for c in gal.standard_conditions(df2)])

    def test_gallery_heldout_and_blind_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            df, norm = fixture(root)
            clf = ev.train_type_classifier(df, norm, root / "clf", epochs=1, batch=4, width=4, device="cpu")
            g = v2.Generator(width=4, size=96).eval()
            conds = gal.standard_conditions(df)
            metrics = gal.standard_gallery(g, root / "gal", df, norm, conds, n=3, classifier=clf)
            self.assertEqual(len(metrics), len(conds))
            for f in ["galeria_tipos.png", "galeria_combinacoes.png", "memorizacao_mais_proximas.png",
                      "metricas_galeria.csv", "condicoes.csv"]:
                self.assertTrue((root / "gal" / f).exists(), f)
            with self.assertRaises(FileExistsError):
                gal.standard_gallery(g, root / "gal", df, norm, conds, n=3)
            # mesmo z => mesma galeria para o mesmo modelo
            again = gal.standard_gallery(g, root / "gal2", df, norm, conds, n=3)
            a = torch.load(root / "gal" / "galeria.pt", weights_only=False)["images"]
            b = torch.load(root / "gal2" / "galeria.pt", weights_only=False)["images"]
            self.assertTrue(torch.equal(a, b))

            s = gal.heldout_conditions(g, root / "held", df, norm, "val", n=2, classifier=clf, panel=4)
            self.assertEqual(s["sprites"], 6)
            self.assertIn("types_shuffled_requests", s)
            self.assertTrue((root / "held" / "painel_val.png").exists())

            folder = gal.blind_sheet({"D": g, "D_ac": v2.Generator(width=4, size=96)}, root / "blind",
                                     df, norm, per_source=5, conditions=conds, page=8)
            key = json.loads((folder / "chave_NAO_ABRIR_antes_de_avaliar.json").read_text(encoding="utf8"))
            self.assertEqual(len(key), 15)
            self.assertEqual({k["source"] for k in key}, {"D", "D_ac", "real_validacao"})
            self.assertTrue((folder / "pagina_01.png").exists() and (folder / "pagina_02.png").exists())
            sheet = pd.read_csv(folder / "avaliacao_MODELO.csv")
            for name, value in [("ana", 4), ("bia", 2)]:
                filled = sheet.copy()
                for c in gal.CRITERIA:
                    filled[c] = value
                filled.to_csv(folder / f"avaliacao_{name}.csv", index=False)
            table = gal.blind_summary(folder)
            self.assertAlmostEqual(float(table[("mean", "coerencia")].iloc[0]), 3.0)
            sweep_run = root / "run"
            sweep_run.mkdir()
            for epoch in (50, 100):
                torch.save(dict(version=v2.VERSION, width=4, size=96, config=v2.CONFIGS["D"],
                                ema=v2.Generator(width=4, size=96).state_dict(), epoch=epoch),
                           sweep_run / f"checkpoint_{epoch:04d}.pt")
            sweep = gal.checkpoint_sweep(sweep_run, df, norm, conditions=conds[:4], n=2, classifier=clf)
            self.assertEqual(sweep.epoch.tolist(), [50, 100])
            for column in ["diversidade_condicao", "frac_mais_perto_que_real", "frac_vizinho_mais_comum", "f1_diferenca"]:
                self.assertTrue(np.isfinite(sweep[column]).all(), column)
            self.assertTrue(((sweep.frac_mais_perto_que_real >= 0) & (sweep.frac_mais_perto_que_real <= 1)).all())
            bad = sheet.copy()
            for c in gal.CRITERIA:
                bad[c] = 7
            bad.to_csv(folder / "avaliacao_zz.csv", index=False)
            with self.assertRaises(ValueError):
                gal.blind_summary(folder)


if __name__ == "__main__":
    unittest.main()
