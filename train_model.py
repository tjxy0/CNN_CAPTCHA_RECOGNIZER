# -*- coding: utf-8 -*-
import json
import tensorflow as tf
import numpy as np
import os
import random
import time
from PIL import Image
from cnnlib.network import CNN


class TrainModel(CNN):
    def __init__(self, train_img_path, verify_img_path, char_set, model_save_dir, cycle_stop, acc_stop, cycle_save,
                 image_suffix, train_batch_size, test_batch_size, verify=False):
        # 参数初始化
        self.cycle_stop = cycle_stop
        self.acc_stop = acc_stop
        self.cycle_save = cycle_save
        self.train_batch_size = train_batch_size
        self.test_batch_size = test_batch_size
        self.image_suffix = image_suffix

        # 确保模型保存目录存在
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)

        # 读取图片列表
        self.train_img_path = train_img_path
        self.train_images_list = os.listdir(train_img_path)

        # 简单校验
        if not self.train_images_list:
            raise Exception(f"训练集目录 {train_img_path} 为空！")

        self.verify_img_path = verify_img_path
        self.verify_images_list = os.listdir(verify_img_path)

        # 动态获取图片尺寸 (通过读取第一张图)
        first_img_path = os.path.join(train_img_path, self.train_images_list[0])
        try:
            img = Image.open(first_img_path)
            image_width, image_height = img.size
        except Exception as e:
            print(f"无法读取第一张训练图片以获取尺寸: {e}")
            raise

        # 初始化父类
        super(TrainModel, self).__init__(image_height, image_width, len(char_set), char_set, model_save_dir)

        # Build 模型以初始化权重
        self.build(input_shape=(None, image_height * image_width))

        print(f"\n{'=' * 20} 训练配置 {'=' * 20}")
        print(f"图片尺寸: {image_width}x{image_height}")
        print(f"训练集数量: {len(self.train_images_list)}")
        print(f"验证集数量: {len(self.verify_images_list)}")
        print(f"字符集长度: {self.char_set_len}")
        print(f"保存路径: {model_save_dir}\n")

    def gen_captcha_text_image(self, img_path, img_name):
        """获取图片数据和标签"""
        # 文件名格式: label_timestamp.png 或 label.png
        label = img_name.split("_")[0]
        img_file = os.path.join(img_path, img_name)
        try:
            img = Image.open(img_file)
            img_array = np.array(img)
            return label, img_array
        except Exception as e:
            print(f"读取图片失败: {img_file}, {e}")
            return None, None

    def get_batch(self, size=128, is_training=True):
        """生成批次数据"""
        batch_x = []
        batch_y = []

        source_list = self.train_images_list if is_training else self.verify_images_list
        source_path = self.train_img_path if is_training else self.verify_img_path

        # 随机采样
        selected_imgs = random.sample(source_list, min(size, len(source_list)))

        for img_name in selected_imgs:
            label, img_array = self.gen_captcha_text_image(source_path, img_name)
            if img_array is None:
                continue

            # 转灰度
            gray_img = self.convert2gray(img_array)
            # 归一化并展平
            batch_x.append(gray_img.flatten() / 255.0)
            # 标签转向量
            batch_y.append(self.text2vec(label))

        return np.array(batch_x), np.array(batch_y)

    def train_cnn(self):
        # 优化器
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        # 损失函数 (Logits -> Sigmoid -> CrossEntropy)
        # from_logits=True 表示网络输出没有经过 sigmoid/softmax
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)

        print("开始训练...")

        for epoch in range(1, self.cycle_stop + 1):
            # 获取训练 Batch
            x_batch, y_batch = self.get_batch(self.train_batch_size, is_training=True)

            with tf.GradientTape() as tape:
                # 前向传播
                logits = self(x_batch, training=True)
                loss_value = loss_fn(y_batch, logits)

            # 反向传播
            grads = tape.gradient(loss_value, self.trainable_variables)
            optimizer.apply_gradients(zip(grads, self.trainable_variables))

            # 每 100 步打印一次，每 500 步保存一次
            if epoch % 100 == 0:
                # 计算训练集准确率
                train_acc = self.calculate_acc(logits, y_batch)

                # 计算验证集准确率
                val_x, val_y = self.get_batch(self.test_batch_size, is_training=False)
                val_logits = self(val_x, training=False)
                val_loss = loss_fn(val_y, val_logits)
                val_acc = self.calculate_acc(val_logits, val_y)

                print(f"Step {epoch}: Train Loss: {loss_value:.4f}, Train Acc: {train_acc:.2%}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")

                if val_acc >= self.acc_stop:
                    print(f"达到目标准确率 {self.acc_stop}，停止训练。")
                    self.save_model(epoch, val_acc)
                    break

            if epoch % self.cycle_save == 0:
                self.save_model(epoch, val_acc if 'val_acc' in locals() else 0.0)

    def calculate_acc(self, logits, labels):
        """计算图片准确率（4个字符全对才算对）"""
        # Reshape 为 [batch, max_captcha, char_set_len]
        logits = tf.reshape(logits, [-1, self.max_captcha, self.char_set_len])
        labels = tf.reshape(labels, [-1, self.max_captcha, self.char_set_len])

        # 比较每个字符的索引
        max_idx_p = tf.argmax(logits, axis=2)
        max_idx_l = tf.argmax(labels, axis=2)

        # 比较整行是否相等
        correct = tf.reduce_all(tf.equal(max_idx_p, max_idx_l), axis=1)
        return tf.reduce_mean(tf.cast(correct, tf.float32)).numpy()

    def save_model(self, epoch, acc):
        # 保存为 H5 格式的权重
        filename = f"model_epoch_{epoch}_acc_{acc:.2f}.weights.h5"
        path = os.path.join(self.model_save_dir, filename)
        self.save_weights(path)
        print(f"模型已保存: {path}")


def main():
    # 启用 GPU 显存按需分配，防止 OOM
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"已发现并配置 {len(gpus)} 个 GPU")
        except RuntimeError as e:
            print(e)

    with open("conf/sample_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    # 训练配置
    tm = TrainModel(
        train_img_path=config["train_image_dir"],
        verify_img_path=config["test_image_dir"],
        char_set=config["char_set"],
        model_save_dir=config["model_save_dir"],
        cycle_stop=config["cycle_stop"],
        acc_stop=config["acc_stop"],
        cycle_save=config["cycle_save"],
        image_suffix=config["image_suffix"],
        train_batch_size=config.get("train_batch_size", 64),
        test_batch_size=config.get("test_batch_size", 100)
    )

    tm.train_cnn()


if __name__ == '__main__':
    main()