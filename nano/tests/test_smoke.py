from pathlib import Path as P
import unittest,sys,tempfile,subprocess,wave
import numpy as np
root=P(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'))
from metric import words,dist
from segments import spans
from stream_pcm import start
class Smoke(unittest.TestCase):
 def test_unicode(self):self.assertEqual(words('Żółć, I’m fine!'),['żółć','i','m','fine'])
 def test_edits(self):self.assertEqual(dist(['i','i','heard'],['i','heard']),1)
 def test_stream_native_boundaries(self):
  with tempfile.TemporaryDirectory()as d:
   p=P(d)/'test.wav';rng=np.random.default_rng(31);z=rng.integers(-1000,1000,74*16000,dtype=np.int16)
   with wave.open(str(p),'wb')as w:w.setparams((1,2,16000,0,'NONE',''));w.writeframes(z.tobytes())
   arr=z.astype(np.float32)/32768.;chunks=list(start(p));self.assertEqual([(a,b)for a,b,_ in chunks],spans(arr));self.assertTrue(np.array_equal(np.concatenate([v for _,_,v in chunks]),arr))
 def test_cli_help(self):
  s=subprocess.check_output([str(root/'transcribe_nano'),'--help'],text=True);self.assertIn('word-times',s);self.assertIn('native-c',s)

 def test_eval_manifests(self):
  import json
  ids=json.loads((root/'eval_ids.json').read_text())
  checks=json.loads((root/'eval-checks.json').read_text())
  self.assertEqual(set(ids),set(checks))
  self.assertEqual(sum(map(len,ids.values())),115)
  self.assertEqual(sum(v['reference_words'] for v in checks.values()),2175)
  for name,order in ids.items():
   self.assertEqual(len(order),checks[name]['clips'])
   self.assertEqual(len(order),len(set(order)))
 def test_fixture_tail(self):
  from eval_subset import write_subset
  with tempfile.TemporaryDirectory() as td:
   for key,total in [('fixture-en',8002),('new-FLEURS-en',4002)]:
    data=write_subset([(bytes(2),'one'),(bytes(2),'two')],P(td),key)
    self.assertEqual(data['reference_words'],2)
    self.assertEqual(data['pcm_frames'],total)
    with wave.open(str(P(td)/(key+'.wav'))) as w:
     self.assertEqual(w.getnframes(),total)
