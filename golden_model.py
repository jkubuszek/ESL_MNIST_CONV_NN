import sys
import numpy as np
import keras
import quantization

PIXEL_MAX = 255
IMAGE_SIZE = 28
IMAGE_CHANNELS = 1
KERNEL_SIZE = 3
POOL_SIZE = 2
CONV1_FILTERS = 32
CONV2_FILTERS = 64
DENSE_NEURONS = 10

CONV1_OUT_SIZE = IMAGE_SIZE - KERNEL_SIZE + 1
POOL1_OUT_SIZE = CONV1_OUT_SIZE // POOL_SIZE
CONV2_OUT_SIZE = POOL1_OUT_SIZE - KERNEL_SIZE + 1
POOL2_OUT_SIZE = CONV2_OUT_SIZE // POOL_SIZE

CONV1_TAPS = KERNEL_SIZE * KERNEL_SIZE * IMAGE_CHANNELS
CONV2_TAPS = KERNEL_SIZE * KERNEL_SIZE * CONV1_FILTERS
DENSE_INPUTS = POOL2_OUT_SIZE * POOL2_OUT_SIZE * CONV2_FILTERS

RESCALE_SHIFT = 24
HALF = 2 ** (RESCALE_SHIFT - 1)


def load_parameters(model_path):
    model = keras.models.load_model(model_path)

    requantize_layers = []
    for layer in model.layers:
        if isinstance(layer, quantization.Requantize):
            requantize_layers.append(layer)

    conv1_weights, conv1_biases = model.get_layer("conv1").get_weights()
    conv2_weights, conv2_biases = model.get_layer("conv2").get_weights()
    dense_weights, dense_biases = model.get_layer("dense").get_weights()

    return {
        "max_activation": int(requantize_layers[0].max_activation),
        "conv1_weights": conv1_weights,
        "conv1_biases": conv1_biases,
        "conv1_rescale": requantize_layers[1].rescale_factor,
        "conv2_weights": conv2_weights,
        "conv2_biases": conv2_biases,
        "conv2_rescale": requantize_layers[2].rescale_factor,
        "dense_weights": dense_weights,
        "dense_biases": dense_biases,
    }


def quantize_image(image, max_activation):
    output = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int)
    for row in range(IMAGE_SIZE):
        for col in range(IMAGE_SIZE):
            output[row][col] = round(int(image[row][col]) / PIXEL_MAX * max_activation)
    return output


def conv1_layer(image, weights, biases, rescale_factor, max_activation):
    output = np.zeros((CONV1_OUT_SIZE, CONV1_OUT_SIZE, CONV1_FILTERS), dtype=int)
    rescale_int = round(rescale_factor * 2 ** RESCALE_SHIFT)

    for out_row in range(CONV1_OUT_SIZE):
        for out_col in range(CONV1_OUT_SIZE):
            for filter_nr in range(CONV1_FILTERS):
                total = int(biases[filter_nr])
                for kernel_row in range(KERNEL_SIZE):
                    for kernel_col in range(KERNEL_SIZE):
                        pixel = int(image[out_row + kernel_row][out_col + kernel_col])
                        weight = int(weights[kernel_row][kernel_col][0][filter_nr])
                        total = total + pixel * weight

                scaled = (total * rescale_int + HALF) >> RESCALE_SHIFT

                if scaled < 0:
                    scaled = 0
                if scaled > max_activation:
                    scaled = max_activation

                output[out_row][out_col][filter_nr] = scaled
    return output


def maxpool(feature_map, height, width, channels):
    out_height = height // POOL_SIZE
    out_width = width // POOL_SIZE
    output = np.zeros((out_height, out_width, channels), dtype=int)

    for out_row in range(out_height):
        for out_col in range(out_width):
            for channel in range(channels):
                top = POOL_SIZE * out_row
                left = POOL_SIZE * out_col
                top_left = feature_map[top][left][channel]
                top_right = feature_map[top][left + 1][channel]
                bottom_left = feature_map[top + 1][left][channel]
                bottom_right = feature_map[top + 1][left + 1][channel]
                output[out_row][out_col][channel] = max(top_left, top_right,
                                                        bottom_left, bottom_right)
    return output


def conv2_layer(inputs, weights, biases, rescale_factor, max_activation):
    output = np.zeros((CONV2_OUT_SIZE, CONV2_OUT_SIZE, CONV2_FILTERS), dtype=int)
    rescale_int = round(rescale_factor * 2 ** RESCALE_SHIFT)

    for out_row in range(CONV2_OUT_SIZE):
        for out_col in range(CONV2_OUT_SIZE):
            for filter_nr in range(CONV2_FILTERS):
                total = int(biases[filter_nr])
                for kernel_row in range(KERNEL_SIZE):
                    for kernel_col in range(KERNEL_SIZE):
                        for in_channel in range(CONV1_FILTERS):
                            value = int(inputs[out_row + kernel_row][out_col + kernel_col][in_channel])
                            weight = int(weights[kernel_row][kernel_col][in_channel][filter_nr])
                            total = total + value * weight

                scaled = (total * rescale_int + HALF) >> RESCALE_SHIFT

                if scaled < 0:
                    scaled = 0
                if scaled > max_activation:
                    scaled = max_activation

                output[out_row][out_col][filter_nr] = scaled
    return output


def dense_layer(inputs, weights, biases):
    flat = []
    for row in range(POOL2_OUT_SIZE):
        for col in range(POOL2_OUT_SIZE):
            for channel in range(CONV2_FILTERS):
                flat.append(int(inputs[row][col][channel]))

    logits = []
    for neuron in range(DENSE_NEURONS):
        total = int(biases[neuron])
        for i in range(DENSE_INPUTS):
            total = total + flat[i] * int(weights[i][neuron])
        logits.append(total)
    return logits


def predict(image, params):
    max_activation = params["max_activation"]

    x = quantize_image(image, max_activation)
    x = conv1_layer(x, params["conv1_weights"], params["conv1_biases"],
                    params["conv1_rescale"], max_activation)
    x = maxpool(x, CONV1_OUT_SIZE, CONV1_OUT_SIZE, CONV1_FILTERS)
    x = conv2_layer(x, params["conv2_weights"], params["conv2_biases"],
                    params["conv2_rescale"], max_activation)
    x = maxpool(x, CONV2_OUT_SIZE, CONV2_OUT_SIZE, CONV2_FILTERS)
    logits = dense_layer(x, params["dense_weights"], params["dense_biases"])

    best_digit = int(np.argmax(logits))
    return best_digit, logits


if __name__ == "__main__":
    model_path = "keras/mnist_convnet_int8.keras"
    num_images = 10

    params = load_parameters(model_path)
    (_, _), (test_images, test_labels) = keras.datasets.mnist.load_data()

    keras_model = keras.models.load_model(model_path)
    keras_outputs = keras_model.predict(test_images[:num_images, :, :, None] / PIXEL_MAX, verbose=0)

    correct = 0
    same_as_keras = 0
    for i in range(num_images):
        digit, logits = predict(test_images[i], params)
        keras_digit = int(np.argmax(keras_outputs[i]))
        if digit == int(test_labels[i]):
            correct = correct + 1
        if digit == keras_digit:
            same_as_keras = same_as_keras + 1
        print(f"image {i}: golden={digit} keras={keras_digit} true={test_labels[i]}")

    print(f"accuracy: {correct}/{num_images}")
    print(f"same as Keras: {same_as_keras}/{num_images}")
