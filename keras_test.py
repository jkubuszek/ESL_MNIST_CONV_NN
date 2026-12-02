import time
import numpy as np
import keras
import quantization
from golden_model import PIXEL_MAX

# these patches are here because kaggle runs older version of keras
def patch_legacy_keras_configs():
    original_init = keras.initializers.GlorotUniform.__init__

    def compatible_init(self, seed=None, input_axes=None, output_axes=None, **kwargs):
        original_init(self, seed=seed)

    keras.initializers.GlorotUniform.__init__ = compatible_init

    original_dense_init = keras.layers.Dense.__init__

    def compatible_dense_init(self, *args, quantization_config=None, **kwargs):
        original_dense_init(self, *args, **kwargs)

    keras.layers.Dense.__init__ = compatible_dense_init

if __name__ == "__main__":
    INT8_MODEL = "keras/mnist_convnet_int8.keras"
    INT4_MODEL = "keras/mnist_convnet_int4.keras"
    BASE_MODEL = "keras/mnist_convnet.keras"

    model_path = INT4_MODEL
    num_images = 1

    patch_legacy_keras_configs()

    (_, _), (test_images, test_labels) = keras.datasets.mnist.load_data()
    count = len(test_images) if num_images == 0 else min(num_images, len(test_images))

    images = test_images[:count, :, :, None].astype("float32") / PIXEL_MAX
    true_labels = test_labels[:count]

    load_start = time.perf_counter()
    keras_model = keras.models.load_model(model_path)
    load_time = time.perf_counter() - load_start

    keras_model.predict(images[:1], verbose=0)

    inference_start = time.perf_counter()
    keras_outputs = keras_model.predict(images, verbose=0)
    inference_time = time.perf_counter() - inference_start

    predicted_labels = np.argmax(keras_outputs, axis=1)
    correct = int(np.count_nonzero(predicted_labels == true_labels))
    accuracy = correct / count

    print(f"model: {model_path}")
    #print(f"load time: {load_time:.4f} s")
    print(f"prediction time: {inference_time:.4f} s")
    print(f"time per image: {inference_time * 1000 / count:.3f} ms")
    print(f"accuracy: {correct}/{count} ({accuracy * 100:.2f}%)")
