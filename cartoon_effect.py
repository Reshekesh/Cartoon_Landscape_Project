import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load the image
input_file = "landscape.jpg"

if not os.path.exists(input_file):
    print(f"Error: {input_file} not found in the folder!")
    exit()

image = cv2.imread(input_file)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. Edge detection
gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
gray_blur = cv2.medianBlur(gray, 7)
edges = cv2.adaptiveThreshold(gray_blur, 255,
                              cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY, 9, 2)

# 3. Color smoothing (bilateral filter)
color = image_rgb.copy()
for i in range(7):
    color = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)

# 4. Color quantization (posterization for comic look)
Z = color.reshape((-1,3))
Z = np.float32(Z)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
K = 8  # number of colors
_, label, center = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
center = np.uint8(center)
res = center[label.flatten()]
color_quant = res.reshape((color.shape))

# 5. Combine edges with quantized color
edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
cartoon = cv2.bitwise_and(color_quant, edges_colored)

# 6. Display images
plt.figure(figsize=(10,10))
plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(image_rgb)
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Comic-Style Cartoon")
plt.imshow(cartoon)
plt.axis("off")
plt.show()

# 7. Save cartoon image in the same folder
output_file = "comic_landscape.jpg"
cv2.imwrite(output_file, cv2.cvtColor(cartoon, cv2.COLOR_RGB2BGR))
print(f"✅ Comic-style cartoon image saved as '{output_file}' in the project folder!")
