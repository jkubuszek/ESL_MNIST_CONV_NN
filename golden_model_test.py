import time
import keras
import golden_model

# these patches are here because kaggle runs older version of keras
def compatible_init(self, seed=None, input_axes=None, output_axes=None, **kwargs):
    original_init(self, seed=seed)

def compatible_dense_init(self, *args, quantization_config=None, **kwargs):
    original_dense_init(self, *args, **kwargs)

if __name__ == "__main__":
    INT8_MODEL = "keras/mnist_convnet_int8.keras"
    INT4_MODEL = "keras/mnist_convnet_int4.keras"

    model_path = INT8_MODEL
    num_images = 1 #0 -> all 10 000 images

    original_init = keras.initializers.GlorotUniform.__init__
    keras.initializers.GlorotUniform.__init__ = compatible_init

    original_dense_init = keras.layers.Dense.__init__
    keras.layers.Dense.__init__ = compatible_dense_init

    (_, _), (test_images, test_labels) = keras.datasets.mnist.load_data()
    count = len(test_images) if num_images == 0 else min(num_images, len(test_images))

    params = golden_model.load_parameters(model_path)
    correct = 0
    start_time = time.perf_counter()

    for i in range(count):
        predicted_label, _ = golden_model.predict(test_images[i], params)
        if predicted_label == int(test_labels[i]):
            correct += 1
        elapsed_time = time.perf_counter() - start_time
        estimated_total_time = elapsed_time / (i + 1) * count
        print(
            f"images: {i + 1}/{count}, elapsed: {elapsed_time:.1f} s, "
            f"estimated total: {estimated_total_time:.1f} s",
            flush=True,
        )

    elapsed_time = time.perf_counter() - start_time
    accuracy = correct / count

    print(f"model: {model_path}")
    print(f"test time: {elapsed_time:.1f} s")
    print(f"accuracy: {correct}/{count} ({accuracy * 100:.2f}%)")