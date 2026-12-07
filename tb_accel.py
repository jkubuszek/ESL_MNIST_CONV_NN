import sys
import numpy as np
import keras
from myhdl import block, always, instance, delay, StopSimulation, now

import golden_model
from golden_model import IMAGE_SIZE, PIXEL_MAX
from accel import mnist_accel, make_ports, build_memory_contents

CLOCK_PERIOD = 10


@block
def testbench(model_path, images, true_labels):
    params = golden_model.load_parameters(model_path)
    contents = build_memory_contents(params)

    (clock, reset, pixel_write_enable, pixel_address, pixel_value,
     start, done, label, logit_valid, logit) = make_ports(contents["bits"])

    accel = mnist_accel(clock, reset, pixel_write_enable, pixel_address, pixel_value,
                        start, done, label, logit_valid, logit, contents)

    keras_model = keras.models.load_model(model_path)
    keras_outputs = keras_model.predict(images[:, :, :, None] / PIXEL_MAX, verbose=0)

    hardware_logits = []

    @always(delay(CLOCK_PERIOD // 2))
    def clock_generator():
        clock.next = not clock

    @always(clock.posedge)
    def collect_logits():
        if logit_valid:
            hardware_logits.append(int(logit))

    @instance
    def stimulus():
        reset.next = 1
        yield clock.negedge
        reset.next = 0

        bit_exact = 0
        same_as_keras = 0
        correct = 0
        for i in range(len(images)):
            pixels = golden_model.quantize_image(images[i], params["max_activation"])
            pixel_write_enable.next = 1
            for row in range(IMAGE_SIZE):
                for col in range(IMAGE_SIZE):
                    pixel_address.next = row * IMAGE_SIZE + col
                    pixel_value.next = int(pixels[row][col])
                    yield clock.negedge
            pixel_write_enable.next = 0

            hardware_logits.clear()
            start_time = now()
            start.next = 1
            yield clock.negedge
            start.next = 0

            yield done.posedge
            cycles = (now() - start_time) // CLOCK_PERIOD

            golden_digit, golden_logits = golden_model.predict(images[i], params)
            keras_digit = int(np.argmax(keras_outputs[i]))
            hardware_digit = int(label)

            if hardware_logits == golden_logits and hardware_digit == golden_digit:
                bit_exact = bit_exact + 1
            if hardware_digit == keras_digit:
                same_as_keras = same_as_keras + 1
            if hardware_digit == int(true_labels[i]):
                correct = correct + 1

            print(f"image {i}: hardware={hardware_digit} golden={golden_digit} keras={keras_digit} "
                  f"result={true_labels[i]}  same logits : {hardware_logits == golden_logits}  "
                  f"({cycles} cycles)")
            yield clock.negedge

        print(f"golden model bit exact results: {bit_exact}/{len(images)}")
        print(f"Keras same results: {same_as_keras}/{len(images)}")
        print(f"accuracy: {correct}/{len(images)}")
        raise StopSimulation()

    return accel, clock_generator, collect_logits, stimulus


if __name__ == "__main__":
    int8_model = "mnist_convnet_int8.keras"
    int4_model = "mnist_convnet_int4.keras"

    num_images = 10

    (_, _), (test_images, test_labels) = keras.datasets.mnist.load_data()
    tb_int8 = testbench(int8_model, test_images[:num_images], test_labels[:num_images])
    tb_int4 = testbench(int4_model, test_images[:num_images], test_labels[:num_images])
    # print(f"model : int8")
    # tb_int8.run_sim()
    print(f"model : int4")
    tb_int4.run_sim()
