# **CNN Captcha Recognizer (基于TensorFlow 2.x )**


**核心改进：**

* **核心适配**：具有完整的 TensorFlow 2.x (Keras API) 兼容性。  
* **架构优化**：全面拥抱 Eager Execution（动态图），代码更加简洁、易读且易于调试。   
* **显存管理**：内置 GPU 显存按需分配策略，防止训练或推理时显存被瞬间占满。  
* **模型管理**：智能的 Checkpoint 保存与加载逻辑，支持自动加载最新模型权重。

## **目录**

1. 环境依赖  
2. 目录结构  
3. 快速开始  
   * 3.1 生成数据集  
   * 3.2 验证与拆分  
   * 3.3 训练模型  
   * 3.4 批量测试  
4. Web 服务部署  
5. 配置说明
6. 测试结果

## **1\. 环境依赖**

本项目依赖 Python 3.6+。

请执行以下命令安装依赖：
```
pip install \-r requirements.txt
```
主要依赖库包括：

* tensorflow\>=2.5.0  
* flask  
* pillow  
* captcha  
* requests

## **2\. 目录结构**

| 文件/目录 | 说明 |
| :---- | :---- |
| conf/ | 配置文件目录，包含项目核心配置 sample\_config.json |
| sample/ | 数据集目录（自动生成或存放） |
| model/ | 训练好的模型权重保存目录 |
| cnnlib/ | 核心代码库，包含网络结构 network.py 和推理类 recognition\_object.py |
| train\_model.py | 模型训练脚本 |
| test\_batch.py | 批量测试/验证脚本 |
| gen\_sample\_by\_captcha.py | 验证码生成脚本（支持多线程） |
| verify\_and\_split\_data.py | 数据集校验与划分脚本 |
| webserver\_recognize\_api.py | Flask Web 识别接口 |
| webserver\_captcha\_image.py | 模拟验证码图片生成接口（用于测试） |

## **3\. 快速开始**

### **3.1 生成数据集**

如果你没有现成的训练集，可以使用内置脚本生成。  
修改 conf/captcha\_config.json 配置生成参数，然后运行：  
```
python gen_sample_by_captcha.py
```
* 默认会在 sample/origin 目录下生成图片。  
* 支持多线程生成，速度极快。

### **3.2 验证与拆分**

将数据集划分为训练集和测试集（默认比例 95:5），并校验图片有效性。
```
python verify_and_split_data.py
```
执行后，图片将被移动到 sample/train/ 和 sample/test/ 目录。

### **3.3 训练模型**

开始训练 CNN 模型：
```
python train_model.py
```
* **自动保存**：模型会根据配置的 cycle\_save 周期自动保存为 .h5 格式。  
* **早停机制**：当验证集准确率达到 acc\_stop 时会自动停止训练。  
* **GPU 支持**：脚本会自动检测 GPU 并开启显存按需增长。

### **3.4 批量测试**

使用测试集评估模型性能：
```
python test_batch.py
```
脚本会加载最新的模型权重，对 sample/test/ 目录下的图片进行识别，并计算准确率。

## **4\. Web 服务部署**

本项目提供了一个基于 Flask 的轻量级 Web 接口，用于在线识别。

启动服务：
```
python webserver_recognize_api.py
```
* **默认端口**：6000  
* **接口地址**：http://127.0.0.1:6000/b  
* **请求方式**：POST  
* **参数**：image\_file (文件流)

**调用示例 (Python):**
```
import requests

url \= "\[http://127.0.0.1:6000/b\](http://127.0.0.1:6000/b)"  
files \= {'image\_file': open('test\_captcha.png', 'rb')}  
r \= requests.post(url, files=files)  
print(r.json())
```
## **5\. 配置说明**

核心配置文件位于 conf/sample\_config.json，你可以根据实际需求修改：
```
{  
  "image\_width": 100,             // 图片宽度  
  "image\_height": 60,             // 图片高度  
  "max\_captcha": 4,               // 验证码字符长度  
  "char\_set": "0123456789...",    // 字符集  
  "train\_batch\_size": 64,         // 训练批次大小  
  "model\_save\_dir": "model/",     // 模型保存路径  
  "cycle\_stop": 20000,            // 最大训练轮数  
  "acc\_stop": 0.99                // 目标准确率  
}
```
## **6\. 测试结果**

*(以下内容为测试结果占位符，训练完成后会填充实际数据)*

### **6.1 训练准确率曲线**

\!\[训练准确率曲线\](\[占位符：训练过程中的 Loss/Accuracy 曲线图\])

* **最终训练集准确率**: \[待填充\]%  
* **最终验证集准确率**: \[待填充\]%

### **6.2 压力测试统计**

* **单次识别平均耗时**: \[待填充\] ms  
* **QPS (每秒查询率)**: \[待填充\]