import json, ssl, urllib.request, time
ctx=ssl.create_default_context(cafile="/mnt/c/Users/64313/caddy-local-root.crt")
for mode in ("environment", "direct"):
    handlers=[urllib.request.HTTPSHandler(context=ctx)]
    if mode=="direct": handlers.append(urllib.request.ProxyHandler({}))
    op=urllib.request.build_opener(*handlers)
    start=time.monotonic()
    try:
        with op.open("https://139.196.237.45.nip.io:9443/v1/models", timeout=10) as res:
            row={"status":res.status}
    except urllib.error.HTTPError as e: row={"status":e.code}
    except Exception as e: row={"type":type(e).__name__, "reason":str(getattr(e,"reason",type(e).__name__))}
    print(json.dumps({"mode":mode,"seconds":time.monotonic()-start,**row}),flush=True)

