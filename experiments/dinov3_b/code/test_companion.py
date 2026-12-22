"""Pruebas de integridad del resumen y seleccion; no crean resultados Food-101."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import companion as c


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.previous=c.ROOT
        c.ROOT=self.root
        (self.root/'code').mkdir()
        (self.root/'protocol').mkdir()
        c.write_json(self.root/'experiment_plan.json',dict(test_fixture=True))
        self.cfg=dict(seeds=[42,43,44,45,46],partitions={})
        split=pd.DataFrame(dict(file=['test/a.jpg','test/b.jpg'],label=[0,1],part=['test','test']))
        for seed in self.cfg['seeds']:
            path=self.root/'protocol'/f'split_{seed}.csv'
            split.to_csv(path,index=False)
            self.cfg['partitions'][str(seed)]=dict(file=path.name,sha256=c.sha256(path))
        c.write_json(self.root/'protocol/protocol.json',self.cfg)
        self.args=argparse.Namespace(output=self.root/'results',baseline_runs=None)
        pred=pd.DataFrame(dict(file=split.file,y_true=split.label,y_pred=[0,1]))
        for mode in c.MODES:
            for head in c.HEADS:
                for seed in self.cfg['seeds']:
                    directory=self.args.output/'runs'/f'dinov3_b_{head}_{mode}'/f'seed_{seed}'
                    directory.mkdir(parents=True)
                    pred.to_csv(directory/'test_predictions.csv',index=False)
                    c.write_json(directory/'run.json',dict(c.identity(),seed=seed,head=head,mode=mode,
                        split_sha256=self.cfg['partitions'][str(seed)]['sha256']))
                    c.write_json(directory/'metrics.json',dict(test=c.classification_metrics(pred.y_true,pred.y_pred),
                        test_prediction_sha256=c.sha256(directory/'test_predictions.csv')))

    def tearDown(self):
        c.ROOT=self.previous
        self.tmp.cleanup()

    def test_complete_summary_requires_all_30_verified_runs(self):
        c.summarize(self.args,self.cfg)
        state=c.read(self.args.output/'summary/summary.json')
        self.assertEqual((state['status'],state['n_runs']),('complete',30))
        table=pd.read_csv(self.args.output/'summary/per_seed.csv')
        self.assertEqual(len(table),30)
        self.assertTrue(table.acc.eq(1).all())

    def test_missing_run_rejects_final_summary(self):
        path=self.args.output/'runs/dinov3_b_softmax_matched/seed_46/metrics.json'
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            c.summarize(self.args,self.cfg)
        self.assertFalse((self.args.output/'summary/summary.json').exists())

    def test_modified_predictions_rejected(self):
        path=self.args.output/'runs/dinov3_b_softmax_matched/seed_42/test_predictions.csv'
        frame=pd.read_csv(path); frame.loc[0,'y_pred']=1; frame.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'Predicciones modificadas'):
            c.summarize(self.args,self.cfg)

    def test_wrong_image_ids_rejected(self):
        path=self.args.output/'runs/dinov3_b_softmax_matched/seed_42/test_predictions.csv'
        frame=pd.read_csv(path); frame.loc[0,'file']='test/other.jpg'; frame.to_csv(path,index=False)
        with self.assertRaisesRegex(ValueError,'IDs'):
            c.summarize(self.args,self.cfg)

    def test_wrong_protocol_rejected(self):
        path=self.args.output/'runs/dinov3_b_softmax_matched/seed_42/run.json'
        value=c.read(path); value['protocol_sha256']='other'; c.write_json(path,value)
        with self.assertRaisesRegex(ValueError,'Protocolo'):
            c.summarize(self.args,self.cfg)

    def test_validation_ties_keep_first_declared_candidate(self):
        candidates=[dict(val_acc=.8,parameters={'lam':.001}),dict(val_acc=.8,parameters={'lam':.01})]
        self.assertEqual(c.choose(candidates)['parameters'],{'lam':.001})


if __name__=='__main__':
    unittest.main()
