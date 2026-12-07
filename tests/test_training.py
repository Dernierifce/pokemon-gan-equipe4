"""Verificações com dados sintéticos: não medem qualidade da GAN."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

# Dependências de teste locais opcionais; no Colab usa o ambiente instalado.
ROOT = Path(__file__).resolve().parent.parent  # tests/ -> raiz do projeto
for _p in (ROOT / "src", ROOT / ".testdeps"):  # módulos em src/; dependências locais opcionais
    if _p.exists(): sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
from PIL import Image
import torch
import pokemon_gan as gan


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_alpha_crop_and_empty(self):
        sprite=Image.new('RGBA',(96,96),(0,0,0,0))
        sprite.paste((255,0,0,255),(40,30,50,50))
        result=np.asarray(gan.preprocess_sprite(sprite))
        mask=np.any(result!=255,axis=2)
        ys,xs=np.where(mask)
        self.assertEqual((xs.min(),xs.max(),ys.min(),ys.max()),(18,45,4,59))
        self.assertEqual(set(map(tuple,result.reshape(-1,3))),{(255,255,255),(255,0,0)})
        with self.assertRaises(ValueError):
            gan.preprocess_sprite(Image.new('RGBA',(96,96)))

    def test_condition_blocks_and_gradients(self):
        g=gan.Generator(width=4)
        z=torch.randn(3,96); c=torch.randn(3,26,requires_grad=True)
        output=g(z,c)
        self.assertEqual(tuple(output.shape),(3,3,64,64))
        expected=[4*8+26,4*4+26,4*2+26]
        self.assertEqual([block[1].in_channels for block in g.blocks],expected)
        self.assertEqual(g.output[1].in_channels,4+26)
        for projection in [False,True]:
            d=gan.Discriminator(width=4,projection=projection)
            self.assertTrue(all(hasattr(m,'weight_orig') for m in d.modules() if isinstance(m,torch.nn.Conv2d)))
            loss=d(gan.augment(output),c).mean()
            loss.backward(retain_graph=True)
        self.assertTrue(torch.isfinite(c.grad).all())
        self.assertGreater(c.grad.abs().sum().item(),0)

    def test_bn_comparison_preserves_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            g=gan.Generator(width=4).eval()
            before=copy.deepcopy(g.state_dict())
            result=gan.compare_bn_modes(g,torch.randn(4,96),torch.randn(4,26),Path(tmp))
            self.assertFalse(g.training)
            for key,value in g.state_dict().items():
                self.assertTrue(torch.equal(value,before[key]),key)
            self.assertEqual(set(result),{'train','eval'})
            self.assertTrue((Path(tmp)/'bn_train.png').exists())

    def test_train_resume_snapshots_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_root,old_out=gan.ROOT,gan.OUT
            try:
                gan.ROOT=Path(tmp)/'data'; gan.ROOT.mkdir()
                gan.OUT=Path(tmp)/'outputs'
                rows=[]
                for i in range(8):
                    path=gan.ROOT/f'{i}.png'
                    image=Image.new('RGB',(64,64),(255,i*20,50)); image.save(path)
                    row=dict(id=i,path=str(path),types=['fire' if i%2 else 'water'],
                             family=str(i),group=str(i),sha256=str(i),preprocess=gan.PREPROCESS,
                             split='train' if i<4 else 'val' if i<6 else 'test')
                    row.update({a:i+1 for a in gan.ATTRS}); rows.append(row)
                df=pd.DataFrame(rows); norm=gan.prepare(df)
                from unittest.mock import patch
                original_getitem=gan.Sprites.__getitem__
                reads=[]
                def track(dataset,i):
                    reads.append(i)
                    return original_getitem(dataset,i)
                for name in ['A','B','C']:
                    reads.clear()
                    with patch.object(gan.Sprites,'__getitem__',track):
                        g,folder=gan.train(df,norm,name=name,epochs=2,batch=2,width=4,
                                           sample_every=1,checkpoint_every=1)
                    self.assertEqual(len(reads),4)  # uma leitura por item, não por época
                    self.assertTrue((folder/'samples_0001.png').exists())
                    self.assertTrue((folder/'checkpoint_0001.pt').exists())
                    self.assertTrue((folder/'reference_real.png').exists())
                    fixed=torch.load(folder/'fixed_samples.pt',weights_only=False)
                    self.assertEqual(len(fixed['z']),16)
                    reference=df.set_index('id').loc[fixed['ids']]
                    expected=torch.stack([gan.condition(r.types,r[gan.ATTRS].to_numpy(float),norm) for _,r in reference.iterrows()])
                    self.assertTrue(torch.equal(fixed['c'],expected))
                    history=pd.read_csv(folder/'history.csv')
                    self.assertTrue(np.isfinite(history[['d_loss','g_loss','d_real','d_fake']].to_numpy()).all())
                    gan.evaluate(g,folder,df,norm,n=4)
                    self.assertTrue((folder/'metrics_val.csv').exists())
                    with self.assertRaises(FileExistsError):
                        gan.train(df,norm,name=name,epochs=2,batch=2,width=4)
                    gan.train(df,norm,name=name,epochs=3,batch=2,width=4,resume=True,
                              sample_every=1,checkpoint_every=1)
                    resumed=torch.load(folder/'last.pt',weights_only=False)
                    self.assertEqual(resumed['epoch'],3)
                    with self.assertRaises(ValueError):
                        gan.train(df,norm,name=name,epochs=3,batch=2,width=8,resume=True)
                    # Uma execução contínua deve coincidir com a retomada.
                    gan.OUT=Path(tmp)/('continuous_'+name)
                    _,full_folder=gan.train(df,norm,name=name,epochs=3,batch=2,width=4,
                                            sample_every=1,checkpoint_every=1)
                    full=torch.load(full_folder/'last.pt',weights_only=False)
                    for key in resumed['g']:
                        self.assertTrue(torch.equal(resumed['g'][key],full['g'][key]),key)
                    gan.OUT=Path(tmp)/'outputs'
            finally:
                gan.ROOT,gan.OUT=old_root,old_out


if __name__=='__main__':
    unittest.main()
