import http.server
import mimetypes
import os
import socketserver

PORT = int(os.environ.get("PORT", "8008"))
HOST = os.environ.get("HOST", "127.0.0.1")
DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

mimetypes.init()
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/octet-stream", ".onnx")


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serve static assets strictly inside DIRECTORY with explicit WASM/ONNX MIME types."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)


if __name__ == "__main__":
    print(f"Starting NeuroScan local server at http://{HOST}:{PORT}")
    with socketserver.TCPServer((HOST, PORT), Handler) as httpd:
        httpd.allow_reuse_address = True
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping server.")
            httpd.server_close()
