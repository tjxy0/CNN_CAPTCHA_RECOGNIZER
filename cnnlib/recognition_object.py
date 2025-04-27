# -*- coding: utf-8 -*-
"""
识别图像的类，基于 TensorFlow 2.x 重构。
移除 Session 和 Graph，使用 Eager Execution。
"""
import tensorflow as tf
import numpy as np
from PIL import Image
import os
from cnnlib.network import CNN
import json


class Recognizer(CNN):
    def __init__(self, image_height, image_width, max_captcha, char_set, model_save_dir):
        # 初始化父类 CNN
        super(Recognizer, self).__init__(image_height, image_width, max_captcha, char_set, model_save_dir)

        # 构建模型结构 (Build input shape)
        # 这一步是必须的，因为子类化模型需要先运行一次或显式 build 才能加载权重
        self.build(input_shape=(None, image_height * image_width))

        # 加载最新的权重
        self.load_latest_weights()

    def load_latest_weights(self):
        """加载最新的检查点权重"""
        checkpoint_dir = self.model_save_dir
        # 检查目录下是否有权重文件
        if not os.path.exists(checkpoint_dir):
            print(f"警告: 模型目录 {checkpoint_dir} 不存在")
            return

        # 尝试查找最新的 .h5 或 .tf 权重文件
        files = os.listdir(checkpoint_dir)
        weights_files = [f for f in files if f.endswith('.h5') or f.endswith('.tf')]

        if not weights_files:
            # 如果没有直接的权重文件，尝试使用 checkpoint 管理器
            latest = tf.train.latest_checkpoint(checkpoint_dir)
            if latest:
                print(f"加载 Checkpoint: {latest}")
                self.load_weights(latest)
            else:
                print("警告: 未找到任何模型权重文件")
        else:
            # 简单的逻辑：按修改时间排序找到最新的权重文件
            # 如果你的 train_model.py 保存格式是 "model_epoch_acc.weights.h5"，这里会自动加载最新的
            weights_files.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)))
            latest_file = os.path.join(checkpoint_dir, weights_files[-1])
            print(f"加载权重文件: {latest_file}")
            try:
                self.load_weights(latest_file)
            except Exception as e:
                print(f"加载权重失败: {e}")

    def rec_image(self, img):
        """
        识别单张图片
        :param img: PIL Image 对象
        :return: 识别结果字符串
        """
        # 1. 预处理图片
        img_array = np.array(img)
        gray_image = self.convert2gray(img_array)

        # 归一化并展平
        test_image = gray_image.flatten() / 255.0

        # 增加 Batch 维度 [1, height*width]
        test_image = np.expand_dims(test_image, axis=0)

        # 2. 推理
        # training=False 确保 Dropout 不生效
        y_predict = self.call(test_image, training=False)

        # 3. 解码结果
        # 将输出 reshape 为 [batch, max_captcha, char_set_len]
        y_predict = tf.reshape(y_predict, [-1, self.max_captcha, self.char_set_len])

        # 取最大值的索引 [batch, max_captcha]
        predictions = tf.argmax(y_predict, axis=2).numpy()

        # 转换为字符
        predict_text = ""
        for p in predictions[0]:
            predict_text += str(self.char_set[p])

        return predict_text


def main():
    # 测试代码
    try:
        with open("conf/sample_config.json", "r", encoding="utf-8") as f:
            sample_conf = json.load(f)
    except FileNotFoundError:
        print("配置文件 conf/sample_config.json 未找到")
        return

    image_height = sample_conf["image_height"]
    image_width = sample_conf["image_width"]
    max_captcha = sample_conf["max_captcha"]
    char_set = sample_conf["char_set"]
    model_save_dir = sample_conf["model_save_dir"]

    # 初始化识别器
    r = Recognizer(image_height, image_width, max_captcha, char_set, model_save_dir)

    # 尝试读取一个测试文件
    import glob
    test_images = glob.glob(sample_conf["test_image_dir"] + "*.jpg") + glob.glob(
        sample_conf["test_image_dir"] + "*.png")

    if test_images:
        test_img_path = test_images[0]
        print(f"正在测试图片: {test_img_path}")
        img = Image.open(test_img_path)
        text = r.rec_image(img)
        print(f"识别结果: {text}")
    else:
        print("测试目录下没有找到图片")


if __name__ == '__main__':
    main()