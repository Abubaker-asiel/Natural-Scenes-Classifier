import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from collections import defaultdict

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 6

def build_model():
    inputs = layers.Input(shape=(224, 224, 3), name="input_layer_1")

    img_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="img_augmentation",
    )
    x = img_augmentation(inputs)

    base_model = keras.applications.ResNet50(
        include_top=False,
        weights=None,
        input_tensor=x,
        pooling="avg",
    )

    x = base_model.output
    x = layers.BatchNormalization(name="batch_normalization")(x)
    x = layers.Dropout(0.2, name="top_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="pred")(x)

    model = keras.Model(inputs, outputs, name="ResNet50")
    return model


model = build_model()

npz = np.load(r"C:\Users\abuba\Downloads\scene_model_weights.npz")

layer_weights = defaultdict(dict)
for key in npz.files:
    layer_name, idx = key.rsplit("__", 1)
    layer_weights[layer_name][int(idx)] = npz[key]

loaded_count = 0
skipped = []
for layer in model.layers:
    if layer.name in layer_weights:
        ordered = [layer_weights[layer.name][i] for i in sorted(layer_weights[layer.name])]
        try:
            layer.set_weights(ordered)
            loaded_count += 1
        except Exception as e:
            skipped.append((layer.name, str(e)))
    elif layer.get_weights():
        skipped.append((layer.name, "no matching weights found"))

print(f"✅ Loaded weights into {loaded_count} layers")
if skipped:
    print("⚠️ Skipped/mismatched layers:")
    for name, reason in skipped:
        print(f"   - {name}: {reason}")

model.summary()

model.save(r"C:\Users\abuba\Downloads\Natural Scenes Classifier\final_ResNet50_fixed.h5")
print("✅ Re-saved model in local-compatible format")