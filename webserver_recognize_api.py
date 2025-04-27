# -*- coding: UTF-8 -*-
"""
构建 Flask 接口服务
接收 files={'image_file': ('captcha.jpg', BytesIO(bytes), 'application')} 参数识别验证码
"""
import json
from io import BytesIO
import os
import time
from flask import Flask, request, jsonify, Response
from PIL import Image
from cnnlib.recognition_object import Recognizer

# 配置 GPU (可选，TF2 默认处理很好，这里设置为按需增长)
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# 加载配置
with open("conf/sample_config.json", "r", encoding='utf-8') as f:
    sample_conf = json.load(f)

# 初始化 Flask
app = Flask(__name__)

# 全局初始化识别器 (只加载一次模型，常驻内存)
# 注意：TF2 模型加载在主线程，Flask 多线程运行通常是线程安全的，
# 如果遇到多线程问题，可以在 Flask run 中设置 threaded=False 或者使用 gevent
R = Recognizer(
    sample_conf["image_height"],
    sample_conf["image_width"],
    sample_conf["max_captcha"],
    sample_conf["char_set"],
    sample_conf["model_save_dir"]
)


@app.route('/b', methods=['POST'])
def up_image():
    if 'image_file' not in request.files:
        return jsonify({"error": "No image_file part"}), 400

    file = request.files['image_file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        t_start = time.time()

        # 读取图片
        img_bytes = file.read()
        img = Image.open(BytesIO(img_bytes))

        # 识别
        value = R.rec_image(img)

        t_end = time.time()
        cost_time = int((t_end - t_start) * 1000)

        print(f"识别结果: {value}, 耗时: {cost_time}ms")

        # 保存请求记录 (可选)
        save_path = sample_conf["api_image_dir"]
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        timestamp = str(time.time()).replace(".", "")
        file_name = f"{value}_{timestamp}.{sample_conf['image_suffix']}"
        try:
            img.save(os.path.join(save_path, file_name))
        except Exception as e:
            print(f"保存图片失败: {e}")

        result = {
            'time': timestamp,
            'value': value,
            'speed_time(ms)': cost_time
        }
        return jsonify(result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=6000, debug=False)