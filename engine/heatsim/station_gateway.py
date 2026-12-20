"""Station gateway: the only part of the engine that faces the internet. It accepts station readings on /s/<code>
(GET with values, POST JSON or form, WebSocket) and passes them to the engine on this computer; every other address
answers 404, so the dashboard and the workers' data stay private (the dashboard has no login yet).

Run:  cd engine && .venv/bin/uvicorn heatsim.station_gateway:app --port 8100
then expose port 8100 only (e.g. `cloudflared tunnel --url http://localhost:8100`, see tools/station_link.sh).
"""
import os

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse, Response

ENGINE = os.environ.get('HEATSIM_ENGINE', 'http://127.0.0.1:8000')
app = FastAPI(title='Station gateway', docs_url=None, redoc_url=None, openapi_url=None)


@app.get('/')
def hello():
    return PlainTextResponse('Heat command centre: station link gateway.\n')


@app.api_route('/s/{code}', methods=['GET', 'POST'])
async def forward(code: str, request: Request):
    """Pass a station's reading to the engine unchanged (address values, body and content type)."""
    if not code.isalnum() or len(code) > 64:
        return PlainTextResponse('Unknown station link.', status_code=404)
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.request(request.method, f'{ENGINE}/s/{code}', params=request.query_params, content=await request.body(),
                            headers={k: v for k, v in request.headers.items() if k.lower() == 'content-type'})
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get('content-type'))


@app.websocket('/s/{code}')
async def stream(ws: WebSocket, code: str):
    """A station's WebSocket stream, relayed message by message to the engine's."""
    import asyncio
    import websockets
    await ws.accept()
    if not code.isalnum() or len(code) > 64:
        await ws.close(code=4404)
        return
    url = ENGINE.replace('http', 'ws', 1) + f'/s/{code}'
    try:
        async with websockets.connect(url) as up:
            async def down():  # engine -> station (acknowledgements)
                async for m in up:
                    await ws.send_text(m)
            relay = asyncio.create_task(down())
            try:
                while True:
                    await up.send(await ws.receive_text())
            finally:
                relay.cancel()
    except (WebSocketDisconnect, websockets.ConnectionClosed, OSError):
        pass


@app.api_route('/{path:path}', methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
def nothing_else(path: str):
    return PlainTextResponse('Not found.', status_code=404)
