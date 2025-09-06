from PIL import ImageDraw, ImageFont, Image
import numpy as np

# font = ImageFont.truetype(font=r'E:\yolov5-v6.1-pytorch-master\model_data\simhei.ttf',
#                                   size=50)
# im = Image.new("RGB", (200, 100), "#FF0000")
# draw = ImageDraw.Draw(im)
# draw.text((20, 40), u"123", fill="#FFFFFF", font=font)
# im.show()
image = Image.new("RGB", (200, 100), "#FF0000")
draw = ImageDraw.Draw(image)
width, height = image.size
font = ImageFont.truetype(font=r'E:\yolov5-v6.1-pytorch-master\model_data\simhei.ttf',
                               size=50)
print(333)
# text_width, text_height = draw.textbbox((10, 10), text, font=font)
# 计算文本框大小
bbox = draw.textbbox((10, 10), "aaa", font=font)
# 计算文本宽度和高度
text_width = bbox[2] - bbox[0]
text_height = bbox[3] - bbox[1]
print(f"=== text_width, text_height  {text_width, text_height }")
x = int((width - text_width) / 2)
y = int((height - text_height) / 2)
draw.text((x, y), "你好", font=font, fill="#FFFFFF")
image.show()