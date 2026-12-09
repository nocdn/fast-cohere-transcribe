import sys,json
from workqueue import run
src,prefix,model,nt,lang,srt,js=sys.argv[1:];num=int(nt)
print(json.dumps(run(src,prefix,model,num,min(4,num),lang,bool(int(srt)),bool(int(js)),True,1)))
