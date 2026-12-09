"""Repeat real CLI end-to-end timing and optionally compare normalized words. No upload."""
import argparse,pathlib,subprocess,time,statistics,tempfile,json,re,unicodedata
from metric import words
P=pathlib.Path
a=argparse.ArgumentParser();a.add_argument('media',type=P);a.add_argument('--reference-text',type=P);a.add_argument('--lang',default='en');a.add_argument('--reps',type=int,default=3);a.add_argument('--profile',choices=['reference','tuned','native-c','bf16-encoder','word-times'],default='tuned');q=a.parse_args()
from metric import dist
walls=[];rows=[]
with tempfile.TemporaryDirectory()as td:
 for i in range(q.reps):
  prefix=P(td)/str(i);t=time.monotonic();subprocess.run([str(P(__file__).resolve().parents[1]/'transcribe_nano'),str(q.media.resolve()),str(prefix),'--profile',q.profile,'-l',q.lang],check=True,stdout=subprocess.DEVNULL)
  walls.append(time.monotonic()-t)
  if q.reference_text:
   r=words(q.reference_text.read_text());h=words(prefix.with_suffix('.txt').read_text());rows.append(dict(normalized_edits=dist(r,h),reference_words=len(r)))
print(json.dumps(dict(profile=q.profile,reps=q.reps,wall_s=walls,median_s=statistics.median(walls),comparison=rows),indent=2))
