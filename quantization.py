import numpy as np
import os
import keras
from keras import layers, ops

def load_data():
    (x_train, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (np.expand_dims(x_train, -1)).astype("float32") / 255
    x_test = (np.expand_dims(x_test, -1)).astype("float32") / 255
    return x_train, x_test, y_test

def calibrate(model, conv1, conv2, images):
    probe = keras.Model(model.inputs, [conv1.output, conv2.output])
    conv1_output, conv2_output = probe.predict(images, verbose=0)
    return conv1_output.max(), conv2_output.max()

def quantize_layer(layer, input_scale, max_weight):
    weights, biases = layer.get_weights()

    weight_scale = np.abs(weights).max() / max_weight
    quantized_weights = np.rint(weights / weight_scale)

    quantized_biases = np.rint(biases / (input_scale * weight_scale)) # y = scale_weight * scale_x * (sum(x_int * weight_int + bias/(scale_x * scale_weight)))

    return quantized_weights, quantized_biases, weight_scale


# this is made as a class, because that's what keras requires us to do to "insert" some modifications into the model
@keras.saving.register_keras_serializable()
class Requantize(layers.Layer):
    def __init__(self, rescale_factor, max_activation, **kwargs):
        super().__init__(**kwargs)
        self.rescale_factor = rescale_factor
        self.max_activation = max_activation

    def call(self, inputs): # keras calls this when data is going through a layer
        # ops is like np but for tensors
        # clipping has relu in itself (relu is just "discard the negatives") and ensures that results are within 2^8
        return ops.clip(ops.round(inputs * self.rescale_factor), 0, self.max_activation) 
        
    def get_config(self): #
        config = super().get_config()
        config["rescale_factor"] = self.rescale_factor
        config["max_activation"] = self.max_activation
        return config


def quantize_model(model, calibration_images, bits):
    conv1, conv2, dense = [layer for layer in model.layers if layer.get_weights()]

    max_weight = 2 ** (bits - 1) - 1
    max_activation = 2**bits - 1

    conv1_max_output, conv2_max_output = calibrate(model, conv1, conv2, calibration_images)
    image_scale = 1 / max_activation
    conv1_output_scale = conv1_max_output / max_activation
    conv2_output_scale = conv2_max_output / max_activation

    conv1_weights, conv1_biases, conv1_weight_scale = quantize_layer(conv1, image_scale, max_weight)
    conv2_weights, conv2_biases, conv2_weight_scale = quantize_layer(conv2, conv1_output_scale, max_weight)
    dense_weights, dense_biases, _ = quantize_layer(dense, conv2_output_scale, max_weight)

    # these are rescale factors for both convolutional layers
    conv1_rescale = float(image_scale * conv1_weight_scale / conv1_output_scale)
    conv2_rescale = float(conv1_output_scale * conv2_weight_scale / conv2_output_scale)

    quantized_model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)), # 28x28 pixel input, 1 channel
            Requantize(1 / image_scale, max_activation), # scaling image to int 0..255 from float 0..1
            layers.Conv2D(32, kernel_size=(3, 3), name="conv1"),
            Requantize(conv1_rescale, max_activation), # scaling conv1 to 255, so it can fit to next layer
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), name="conv2"),
            Requantize(conv2_rescale, max_activation), # same with conv2 as conv1
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(10, name="dense"),        
        ]
    )
    quantized_model.get_layer("conv1").set_weights([conv1_weights, conv1_biases])
    quantized_model.get_layer("conv2").set_weights([conv2_weights, conv2_biases])
    quantized_model.get_layer("dense").set_weights([dense_weights, dense_biases])
    return quantized_model


def accuracy(model, images, labels):
    predictions = model.predict(images, verbose=0).argmax(axis=1)
    return (predictions == labels).mean()


if __name__ == "__main__":
    x_train, x_test, y_test = load_data()

    float_model = keras.models.load_model("keras/mnist_convnet.keras")
    int8_model = quantize_model(float_model, x_train[:2000], bits=8)
    int4_model = quantize_model(float_model, x_train[:2000], bits=4)

    print("float32 accuracy:", accuracy(float_model, x_test, y_test))
    print("int8 accuracy:", accuracy(int8_model, x_test, y_test))
    print("int4 accuracy:", accuracy(int4_model, x_test, y_test))

    
    os.makedirs("keras", exist_ok=True)

    int8_model.save("keras/mnist_convnet_int8.keras")
    int4_model.save("keras/mnist_convnet_int4.keras")
