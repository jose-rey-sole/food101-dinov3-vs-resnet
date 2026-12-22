import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from protocol import sha256, write_json, classification_metrics
from summarize_runs import summarize


class SummaryTests(unittest.TestCase):
    def test_five_seeds_alignment_dispersion_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(final_models=['resnet50_finetuned','dinov2_s_softmax'], seeds=[42,43,44,45,46], partitions={})
            split = pd.DataFrame(dict(file=['a','b','c','d'], label=[0,1,0,1], part=['test']*4))
            for seed in cfg['seeds']:
                split.to_csv(root/f'split_{seed}.csv', index=False)
                cfg['partitions'][str(seed)] = dict(file=f'split_{seed}.csv', sha256=sha256(root/f'split_{seed}.csv'))
            write_json(root/'protocol.json', cfg)
            for model in cfg['final_models']:
                for seed in cfg['seeds']:
                    directory = root/'runs'/model/f'seed_{seed}'
                    directory.mkdir(parents=True)
                    split.to_csv(directory/'split.csv', index=False)
                    pred = pd.DataFrame(dict(file=split.file, y_true=split.label, y_pred=[0,1,0,int(seed%2)]))
                    # Invertir orden demuestra que se alinean IDs, no posiciones.
                    pred.iloc[::-1].to_csv(directory/'test_predictions.csv', index=False)
                    write_json(directory/'run.json', dict(seed=seed, model=model, protocol_sha256=sha256(root/'protocol.json'),source_sha256={'fixture':'fixed'}))
                    write_json(directory/'metrics.json', dict(test=classification_metrics(pred.y_true,pred.y_pred),test_predictions_sha256=sha256(directory/'test_predictions.csv')))
            summarize(root/'protocol.json',root/'runs',root/'out')
            result = json.loads((root/'out/summary.json').read_text())
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['summary'][0]['n_seeds'],5)
            self.assertAlmostEqual(result['summary'][0]['acc_mean'],0.85)
            self.assertAlmostEqual(result['summary'][0]['acc_sd'],0.13693063937629152)
            self.assertEqual(result['paired'][0]['mean_difference_pp'],0)
            (root/'runs/dinov2_s_softmax/seed_46/metrics.json').unlink()
            with self.assertRaises(ValueError): summarize(root/'protocol.json',root/'runs',root/'out')
            # Al alterar predicciones, incluso una tabla parcial debe fallar.
            altered=root/'runs/dinov2_s_softmax/seed_45/test_predictions.csv'
            altered.write_text('file,y_true,y_pred\na,0,0\n')
            with self.assertRaises(ValueError): summarize(root/'protocol.json',root/'runs',root/'out',True)


if __name__=='__main__':
    unittest.main()
