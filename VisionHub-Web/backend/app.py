import cv2
import numpy as np
import base64
import os
from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS

from modules.virtual_painter import VirtualPainter
from modules.virtual_mouse import VirtualMouse
from modules.gesture_reader import GestureReader

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=False, engineio_logger=False)

# Pre-initialize modules
painter_module = VirtualPainter()
mouse_module = VirtualMouse()
gesture_module = GestureReader()

modules = {
    "painter": painter_module,
    "mouse": mouse_module,
    "gesture": gesture_module
}
active_module_name = "painter"

@app.route('/api/modules', methods=['GET'])
def get_modules():
    return jsonify({
        "modules": [
            {"id": "painter", "name": "Virtual Painter", "description": "Draw in the air using your fingers"},
            {"id": "mouse", "name": "Virtual Mouse", "description": "Control your screen cursor with hand gestures"},
            {"id": "gesture", "name": "Gesture Reader", "description": "Translate hand signs into text"}
        ],
        "active": active_module_name
    })

@app.route('/api/set_module', methods=['POST'])
def set_module():
    global active_module_name
    data = request.json
    if not data:
        return jsonify({"status": "error", "message": "No data provided"}), 400
    m_id = data.get('module') or data.get('moduleId') or data.get('id')
    if m_id in modules:
        active_module_name = m_id
        modules[active_module_name].reset()
        return jsonify({"status": "success", "module": active_module_name})
    return jsonify({"status": "error", "message": f"Invalid module: {m_id}"}), 400

@socketio.on('frame')
def handle_frame(data):
    try:
        if isinstance(data, str):
            import json
            data = json.loads(data)
        if not data or 'image' not in data:
            return
            
        image_data = data['image']
        encoded_data = image_data.split(',')[1] if ',' in image_data else image_data
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        result_img, metadata = modules[active_module_name].process(frame)

        # High compression for speed
        _, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, 40])
        encoded_img = base64.b64encode(buffer).decode('utf-8')

        emit('processed_frame', {
            'image': f"data:image/jpeg;base64,{encoded_img}",
            'metadata': metadata
        })
    except:
        pass

if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
