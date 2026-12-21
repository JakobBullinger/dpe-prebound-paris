import sys, json, urllib.request, urllib.parse, csv, io
base, qs, select, out = sys.argv[1:5]
url = base + "/lines?" + urllib.parse.urlencode({"size":10000,"qs":qs,"select":select,"format":"csv"})
n=0; first=True
with open(out,"w") as f:
    while url:
        r = urllib.request.urlopen(url, timeout=120)
        txt = r.read().decode()
        link = r.headers.get("Link","")
        lines = txt.splitlines(True)
        f.writelines(lines if first else lines[1:]); first=False
        n += len(lines)-1
        url=None
        for part in link.split(","):
            if 'rel=next' in part.replace('"',''):
                url = part.split(";")[0].strip().strip("<>")
        print(n, file=sys.stderr, flush=True)
