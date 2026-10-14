#!/usr/bin/env python3
"""
ASTROx Lightweight Web Video Streamer
Streams /astro/annotated_image to any browser at http://<jetson-ip>:8080/
Zero external dependencies (uses standard library http.server + cv2 + rclpy).
"""

import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

latest_frame_lock = threading.Lock()
latest_jpeg = None

class WebStreamNode(Node):
    def __init__(self):
        super().__init__('astro_web_streamer')
        self.sub = self.create_subscription(
            Image,
            '/astro/annotated_image',
            self.image_callback,
            5
        )

    def image_callback(self, msg: Image):
        global latest_jpeg
        try:
            # Reconstruct BGR image from sensor_msgs/Image
            frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            # Encode to JPEG
            ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                with latest_frame_lock:
                    latest_jpeg = jpeg.tobytes()
        except Exception as e:
            print(f"Error decoding image: {e}", file=sys.stderr)

class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>ASTROx Real-Time Camera Stream</title>
                <style>
                    body { background: #111; color: #eee; font-family: sans-serif; text-align: center; margin: 0; padding: 15px; }
                    h2 { margin-bottom: 10px; color: #4ade80; }
                    img { max-width: 95%; max-height: 85vh; border: 2px solid #333; border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.8); }
                    .info { margin-top: 10px; font-size: 14px; color: #888; }
                </style>
            </head>
            <body>
                <h2>🚜 ASTROx Dual-Camera Live Perception Stream</h2>
                <img src="/stream.mjpg" alt="Live Camera Stream" />
                <div class="info">Streaming from NVIDIA Jetson Orin NX (Topic: <code>/astro/annotated_image</code>)</div>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Age', '0')
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with latest_frame_lock:
                        frame_data = latest_jpeg
                    if frame_data is not None:
                        self.wfile.write(b'--FRAME\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(frame_data)))
                        self.end_headers()
                        self.wfile.write(frame_data)
                        self.wfile.write(b'\r\n')
                    threading.Event().wait(0.033) # ~30 FPS
            except Exception:
                pass
        else:
            self.send_error(404)

def main():
    rclpy.init()
    node = WebStreamNode()

    # Spin ROS 2 node in background thread
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    server = HTTPServer(('0.0.0.0', 8080), StreamHandler)
    print("=================================================================")
    print("  🌐 ASTROx Live Stream Server active at http://0.0.0.0:8080/")
    print("=================================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
