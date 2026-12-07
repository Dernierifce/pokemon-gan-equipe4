"""Synthetic checks for D and evaluation; not evidence of visual quality."""
import copy,json,sys,tempfile,unittest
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

class NewChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_abc_unchanged_and_d_is_staged(self):
        self.assertEqual(v2.CONFIGS['B'],dict(loss='hinge',projection=True,cbn=True,mismatch=False,aug=True))
        self.assertNotIn('pool',v2.CONFIGS['A'])
        self.assertTrue(v2.CONFIGS['C']['mismatch'])
        self.assertEqual(v2.CONFIGS['D1']['pool'],'sum')
        self.assertFalse(v2.CONFIGS['D1']['proj_scale'])
        self.assertNotIn('max_shift',v2.CONFIGS['D1'])
        self.assertEqual(v2.CONFIGS['D2']['max_shift'],4)
        self.assertEqual(v2.CONFIGS['D']['attr_noise'],.1)
        c=torch.randn(5,26)
        noisy=v2.training_condition(c,v2.CONFIGS['D'])
        self.assertTrue(torch.equal(c[:,:18],noisy[:,:18]))
        self.assertFalse(torch.equal(c[:,18:],noisy[:,18:]))
        self.assertTrue(torch.equal(v2.training_condition(c,v2.CONFIGS['B']),c))
        image=torch.rand(3,3,64,64,requires_grad=True)
        v2.augment(image,max_shift=4).sum().backward()
        self.assertTrue(torch.isfinite(image.grad).all())

    def test_pooling_changes_feature_sum_by_sixteen(self):
        d=v2.Discriminator(width=4,projection=False).eval()
        x,c=torch.rand(3,3,64,64),torch.rand(3,26)
        with torch.no_grad():
            mean=d(x,c)
            d.pool='sum'
            total=d(x,c)
        self.assertTrue(torch.allclose(total-d.score.bias,16*(mean-d.score.bias),atol=1e-4))
        p=v2.Discriminator(width=4,pool='sum',proj_scale=False).eval()
        with torch.no_grad():
            h=p.net(x).sum((2,3))
            self.assertTrue(torch.allclose(p(x,c),p.score(h).squeeze(1)+(h*p.embed(c)).sum(1)))

    def fixture(self,root):
        rng=np.random.default_rng(8);rows=[]
        for i in range(14):
            path=root/f'{i}.png';Image.fromarray(rng.integers(0,255,(64,64,3),dtype=np.uint8)).save(path)
            row=dict(id=i,path=str(path),types=['fire'] if i%2 else ['water'],
                     split='train' if i<8 else 'val' if i<12 else 'test')
            row.update({a:float(i+5+j) for j,a in enumerate(pg.ATTRS)});rows.append(row)
        df=pd.DataFrame(rows);x=np.log1p(df[df.split=='train'][pg.ATTRS].to_numpy(float))
        norm=dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),attrs=pg.ATTRS,types=pg.TYPES)
        return df,norm

    def test_classifier_uses_only_train_val_and_evaluation_has_real_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);df,norm=self.fixture(root);reads=[]
            original=pg.Sprites.__getitem__
            def track(ds,index):
                reads.append(int(ds.df.iloc[index].id));return original(ds,index)
            with patch.object(pg.Sprites,'__getitem__',track):
                classifier=ev.train_type_classifier(df,norm,root/'classifier',epochs=2,batch=4,width=4,device='cpu')
            self.assertFalse(set(reads)&{12,13})
            self.assertTrue(set(reads)&{8,9,10,11})
            loaded=ev.train_type_classifier(df,norm,root/'classifier',epochs=2,batch=4,width=4,device='cpu',reuse=True)
            for key,value in classifier.state_dict().items(): self.assertTrue(torch.equal(value.cpu(),loaded.state_dict()[key]))
            model=v2.Generator(width=4).eval();folder=root/'report'
            metrics=pg.evaluate(model,folder,df,norm,n=4,type_classifier=classifier)
            reference=json.loads((folder/'real_reference_val.json').read_text(encoding='utf8'))
            self.assertEqual(reference['heldout_count'],4)
            self.assertTrue((folder/'real_neighbors_val.png').exists())
            self.assertEqual(len(pd.read_csv(folder/'real_neighbors_val.csv')),4)
            scores=json.loads((folder/'types_val.json').read_text(encoding='utf8'))
            self.assertIn('shuffled_requests',scores)
            self.assertEqual(len(scores['generated']['per_type_f1']),18)
            self.assertIn('real_val_diversity_coarse',metrics)
            self.assertTrue((folder/'generated_val.pt').exists())

    def test_smoke_v2_and_masked_condition(self):
        v2.smoke_test(width=4,names=('A','B','C','D','D3k'))

    def test_auxiliary_type_classifier(self):
        """D_ac = D + classificador auxiliar; sem aux_types o discriminador não muda."""
        self.assertEqual(v2.CONFIGS['D_ac'],{**v2.CONFIGS['D'],'aux_types':1.0})
        plain=v2.Discriminator(width=4,pool='sum')
        self.assertFalse(any(k.startswith('aux') for k in plain.state_dict()))
        with self.assertRaises(ValueError):
            plain(torch.rand(2,3,64,64),torch.rand(2,26),return_aux=True)
        torch.manual_seed(0)
        d=v2.Discriminator(width=4,pool='sum',aux_types=True).eval()
        x,c=torch.rand(2,3,64,64),torch.rand(2,26)
        with torch.no_grad():
            out,logits=d(x,c,return_aux=True)
            self.assertTrue(torch.equal(out,d(x,c)))  # saída adversarial idêntica
        self.assertEqual(tuple(logits.shape),(2,18))
        with tempfile.TemporaryDirectory() as temp, patch.object(pg,'OUT',Path(temp)/'out'):
            root=Path(temp);df,norm=self.fixture(root)
            _,folder=v2.train(df,norm,name='D_ac',epochs=2,batch=4,width=4,sample_every=1)
            history=pd.read_csv(folder/'history.csv')
            self.assertTrue((history[['d_aux_loss','g_aux_loss']]>0).all().all())
            ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
            self.assertIn('aux.bias',ck['d'])
            self.assertEqual(ck['config']['aux_types'],1.0)
            v2.load_generator(folder/'last.pt')  # gerador continua compatível
            _,folder_d=v2.train(df,norm,name='D',epochs=1,batch=4,width=4,sample_every=1)
            self.assertTrue((pd.read_csv(folder_d/'history.csv')[['d_aux_loss','g_aux_loss']]==0).all().all())

    def test_types_only_masks_numeric_inputs_in_both_networks(self):
        self.assertEqual(v2.CONFIGS['E_tipos'],{**v2.CONFIGS['B'],'attr_keep': []})
        c=v2.type_only_condition(['fire','flying']).repeat(3,1)
        self.assertEqual(int(c[0,:18].sum()),2)
        changed=c.clone();changed[:,18:]=torch.randn(3,8)*5
        z=torch.randn(3,96)
        g=v2.Generator(width=4,cmask=v2.make_cmask([])).eval()
        d=v2.Discriminator(width=4,cmask=v2.make_cmask([])).eval()
        with torch.no_grad():
            images=g(z,c)
            self.assertTrue(torch.equal(images,g(z,changed)))
            self.assertTrue(torch.equal(d(images,c),d(images,changed)))
            self.assertFalse(torch.allclose(images,g(z+1,c)))
            different=v2.type_only_condition(['water']).repeat(3,1)
            self.assertFalse(torch.allclose(images,g(z,different)))
        with self.assertRaises(ValueError):v2.type_only_condition(['invalid'])

    def test_multiplicity_counts_only_train(self):
        with tempfile.TemporaryDirectory() as temp:
            df,norm=self.fixture(Path(temp))
            full=ev.condition_multiplicity(df)
            types=ev.condition_multiplicity(df,active_attrs=[])
            self.assertEqual(full['train_images'],8)
            self.assertEqual(full['distinct_conditions'],8)
            self.assertEqual(types['distinct_conditions'],2)
            self.assertEqual(types['images_in_singleton_conditions'],0)
            self.assertEqual(types['mean_examples_per_condition'],4)

    def test_latent_diagnostic_preserves_state_and_detects_ignored_noise(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);df,norm=self.fixture(root)
            g=v2.Generator(width=4,cmask=v2.make_cmask([])).train()
            before=copy.deepcopy(g.state_dict());rng=torch.get_rng_state().clone()
            diagnostic=ev.latent_diagnostic(g,root/'diagnostic',['fire'],[50]*8,norm,n=4)
            self.assertTrue(g.training)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for key,value in g.state_dict().items():self.assertTrue(torch.equal(value,before[key]),key)
            self.assertLessEqual(diagnostic['same_inputs_max_abs'],1e-6)
            self.assertEqual(diagnostic['numeric_change_fixed_z_max_abs'],0)
            self.assertGreater(diagnostic['varying_z_pairwise_rgb_rmse'],0)
            self.assertTrue((root/'diagnostic/vary_z_fixed_c.png').exists())
            class IgnoreNoise(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.z=96;self.dummy=torch.nn.Parameter(torch.zeros(()))
                def forward(self,z,c):return self.dummy*0+torch.zeros(len(z),3,64,64)
            collapsed=ev.latent_diagnostic(IgnoreNoise(),root/'collapsed',['fire'],[50]*8,norm,n=4)
            self.assertEqual(collapsed['varying_z_pairwise_rgb_rmse'],0)
            self.assertEqual(collapsed['varying_z_diversity_coarse'],0)
            with self.assertRaises(FileExistsError):
                ev.latent_diagnostic(g,root/'diagnostic',['fire'],[50]*8,norm,n=4)

    def test_types_only_checkpoint_and_shared_type_cases(self):
        v2.smoke_test(width=4,names=('E_tipos',))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);df,norm=self.fixture(root)
            g=v2.Generator(width=4,cmask=v2.make_cmask([])).eval()
            cases=[v for v in pg.evaluation_conditions(df,norm) if v[0] in ['comum','rara','combinacao_ausente']]
            metrics=pg.evaluate(g,root/'report',df,norm,n=2,evaluation_cases=cases)
            self.assertEqual(len(metrics),3)
            self.assertFalse(metrics.condition.str.startswith(('hp_','speed_')).any())
            saved=torch.load(root/'report/generated_val.pt',weights_only=True)
            self.assertEqual(len(saved['images']),6)

    def test_notebook_sources_and_flags(self):
        root=ROOT
        nb=json.loads((root/'notebooks'/'Equipe4_Pokemon_GAN.ipynb').read_text(encoding='utf8'))
        source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        for cell in nb['cells']:
            if cell['cell_type']=='code': compile(''.join(cell['source']),'notebook','exec')
        import ast
        tree = ast.parse(source)
        assignments = {
            node.targets[0].id: node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        }
        for flag in ["FINAL_TEST", "RUN_TYPES_ONLY_PILOT", "RUN_LATENT_DIAGNOSTIC", "RUN_TYPES_ONLY_VALIDATION", "RUN_VALIDATION", "RUN_ABC"]:
            self.assertIs(ast.literal_eval(assignments[flag]), False)
        self.assertEqual(ast.literal_eval(assignments["SEEDS"]), [42, 43, 44])
        self.assertEqual(ast.literal_eval(assignments["EVALUATION_SEEDS"]), [44])
        self.assertEqual(ast.literal_eval(assignments["CONFIGURATIONS"]), ["B", "D1", "D2", "D"])
        self.assertEqual(ast.literal_eval(assignments["DATASET"]), "gray96")
        self.assertIs(ast.literal_eval(assignments["USE_DRIVE"]), False)
        self.assertIs(ast.literal_eval(assignments["RUN_FOLDER"]), None)
        for flag in ["RUN_96", "RUN_STANDARD_GALLERY", "RUN_HELDOUT_CONDITIONS", "RUN_BLIND_SHEET", "RUN_BLIND_SUMMARY", "RUN_CHECKPOINT_SWEEP"]:
            self.assertIs(ast.literal_eval(assignments[flag]), False)
        self.assertIs(ast.literal_eval(assignments["ONLY_TYPE"]), None)
        self.assertNotIn("v2.augment =", source)
        embedded = {}
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.parse("".join(cell["source"])).body:
                if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                    continue
                call = node.value
                if isinstance(call.func, ast.Attribute) and call.func.attr == "write_text" and isinstance(call.func.value, ast.Call):
                    path_call = call.func.value
                    if isinstance(path_call.func, ast.Name) and path_call.func.id == "Path":
                        name = ast.literal_eval(path_call.args[0])
                        if name in ["pokemon_gan.py", "pokemon_gan_v2.py", "pokemon_evaluation.py", "pokemon_silhouette.py", "pokemon_native96.py", "pokemon_gallery.py"]:
                            embedded[name] = ast.literal_eval(call.args[0])
        for name in ["pokemon_gan.py", "pokemon_gan_v2.py", "pokemon_evaluation.py", "pokemon_silhouette.py", "pokemon_native96.py", "pokemon_gallery.py"]:
            self.assertEqual(embedded[name], (root / "src" / name).read_text(encoding="utf8"))
            self.assertGreater(len(embedded[name].splitlines()), 100)


if __name__=='__main__': unittest.main()
