#!/usr/bin/env python3
"""
Public tunnel for the Hardware AI Procurement Agent.

Run WHILE api_server.py is already running in another terminal:
  python tunnel.py

Press Ctrl+C to close the tunnel.
"""

from pyngrok import ngrok
import time

PORT = 8000

print("🔗 Opening ngrok tunnel to localhost:{} ...".format(PORT))
tunnel = ngrok.connect(PORT)
public_url = tunnel.public_url

print()
print("=" * 60)
print("  ✅  YOUR PUBLIC URL IS LIVE")
print("=" * 60)
print()
print(f"  🌐  {public_url}")
print()
print("  Endpoints:")
print(f"    GET  {public_url}/health")
print(f"    GET  {public_url}/info")
print(f"    POST {public_url}/search")
print(f"    POST {public_url}/query")
print(f"    POST {public_url}/search-and-ask")
print(f"    DEL  {public_url}/reset")
print()
print(f"  📖  Swagger docs:  {public_url}/docs")
print(f"  🖥️  Web UI:        {public_url}/")
print()
print("=" * 60)
print("  Press Ctrl+C to close the tunnel")
print("=" * 60)

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\n🛑 Closing tunnel...")
    ngrok.disconnect(tunnel.public_url)
    ngrok.kill()
    print("Done.")
