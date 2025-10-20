import tensorflow as tf
import numpy as np
import os

# ======================
# 1. Load dữ liệu CIFAR-10
# ======================
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Chuẩn hóa dữ liệu về [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0 

# One-hot cho nhãn
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# ======================
# 2. Xây dựng mô hình CNN (7 lớp theo bảng)
# ======================
model = tf.keras.models.Sequential([ 
    tf.keras.layers.Input(shape=(32,32,3)),

    tf.keras.layers.Conv2D(32, (3,3), padding="same", activation="relu"),   # Conv1
    tf.keras.layers.Conv2D(64, (3,3), padding="same", activation="relu"),   # Conv2
    tf.keras.layers.BatchNormalization(),                                  # BatchNorm
    tf.keras.layers.MaxPooling2D(pool_size=(2,2), strides=2),               # MaxPool

    tf.keras.layers.Flatten(),                                              # Flatten
    tf.keras.layers.Dense(128, activation="relu"),                          # Dense1
    tf.keras.layers.Dense(10, activation="softmax")                         # Dense2
])

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# ======================
# 3. Huấn luyện
# ======================
print(">>> Training model...")
model.fit(x_train, y_train, epochs=20, batch_size=64, validation_split=0.1)

# ======================
# 4. Đánh giá
# ======================
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0) 
print(f">>> Test Accuracy: {test_acc*100:.2f}%")

# ======================
# 5. Xuất weights + bias ra file .bin
# ======================
os.makedirs("weights_bin", exist_ok=True)

layer_id = 0
for layer in model.layers:
    weights = layer.get_weights()
    if len(weights) > 0:
        print(f"Layer {layer_id}: {layer.name}, số mảng tham số = {len(weights)}")
        for idx, w in enumerate(weights):
            filename = f"weights_bin/layer{layer_id}_param{idx}.bin"
            w.astype(np.float32).tofile(filename)
            print(f"  -> saved {filename}, shape = {w.shape}")
    layer_id += 1

print(">>> Export hoàn tất. Tất cả file .bin nằm trong folder 'weights_bin/'")
