import json, sys
from workqueue import run

eng, src, out, model, t, w, lang, s, j, bal, unused_config, batch = sys.argv[1:]
if eng != "queue":
    raise ValueError("unsupported native engine")
result = run(
    src,
    out,
    model,
    int(t),
    int(w),
    lang,
    bool(int(s)),
    bool(int(j)),
    bool(int(bal)),
    int(batch),
)
print(json.dumps(result), flush=True)
