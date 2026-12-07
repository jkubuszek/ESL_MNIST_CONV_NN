import os
import sys
from myhdl import block, always, always_seq, always_comb, Signal, ResetSignal, intbv, enum

import golden_model
from golden_model import (IMAGE_SIZE, KERNEL_SIZE, POOL_SIZE,
                          CONV1_FILTERS, CONV2_FILTERS, DENSE_NEURONS,
                          POOL1_OUT_SIZE, POOL2_OUT_SIZE,
                          CONV1_TAPS, CONV2_TAPS, DENSE_INPUTS,
                          RESCALE_SHIFT, HALF)

ACCUMULATOR_BITS = 32
RESCALE_PRODUCT_BITS = 64
DRAIN_CYCLES = 4

LAYER_CONV1 = 0
LAYER_CONV2 = 1
LAYER_DENSE = 2
NUM_LAYERS = 3

POOL_WINDOW = POOL_SIZE * POOL_SIZE

IMAGE_PIXELS = IMAGE_SIZE * IMAGE_SIZE
CONV1_OUT_PIXELS = POOL1_OUT_SIZE * POOL1_OUT_SIZE * CONV1_FILTERS
CONV2_OUT_PIXELS = POOL2_OUT_SIZE * POOL2_OUT_SIZE * CONV2_FILTERS

CONV1_WEIGHTS = CONV1_FILTERS * CONV1_TAPS
CONV2_WEIGHTS = CONV2_FILTERS * CONV2_TAPS
DENSE_WEIGHTS = DENSE_NEURONS * DENSE_INPUTS

IMAGE_BASE = 0
CONV1_OUT_BASE = IMAGE_BASE + IMAGE_PIXELS
CONV2_OUT_BASE = CONV1_OUT_BASE + CONV1_OUT_PIXELS
ACTIVATION_RAM_SIZE = CONV2_OUT_BASE + CONV2_OUT_PIXELS

CONV1_WEIGHTS_BASE = 0
CONV2_WEIGHTS_BASE = CONV1_WEIGHTS_BASE + CONV1_WEIGHTS
DENSE_WEIGHTS_BASE = CONV2_WEIGHTS_BASE + CONV2_WEIGHTS
WEIGHT_ROM_SIZE = DENSE_WEIGHTS_BASE + DENSE_WEIGHTS

CONV1_BIAS_BASE = 0
CONV2_BIAS_BASE = CONV1_BIAS_BASE + CONV1_FILTERS
DENSE_BIAS_BASE = CONV2_BIAS_BASE + CONV2_FILTERS
BIAS_ROM_SIZE = DENSE_BIAS_BASE + DENSE_NEURONS


def build_memory_contents(params):
    weights = []
    for filter_nr in range(CONV1_FILTERS):
        for kernel_row in range(KERNEL_SIZE):
            for kernel_col in range(KERNEL_SIZE):
                weights.append(int(params["conv1_weights"][kernel_row][kernel_col][0][filter_nr]))
    for filter_nr in range(CONV2_FILTERS):
        for kernel_row in range(KERNEL_SIZE):
            for kernel_col in range(KERNEL_SIZE):
                for in_channel in range(CONV1_FILTERS):
                    weights.append(int(params["conv2_weights"][kernel_row][kernel_col][in_channel][filter_nr]))
    for neuron in range(DENSE_NEURONS):
        for i in range(DENSE_INPUTS):
            weights.append(int(params["dense_weights"][i][neuron]))

    biases = []
    for filter_nr in range(CONV1_FILTERS):
        biases.append(int(params["conv1_biases"][filter_nr]))
    for filter_nr in range(CONV2_FILTERS):
        biases.append(int(params["conv2_biases"][filter_nr]))
    for neuron in range(DENSE_NEURONS):
        biases.append(int(params["dense_biases"][neuron]))

    return {
        "bits": params["max_activation"].bit_length(),
        "weights": tuple(weights),
        "biases": tuple(biases),
        "conv1_rescale_int": round(params["conv1_rescale"] * 2 ** RESCALE_SHIFT),
        "conv2_rescale_int": round(params["conv2_rescale"] * 2 ** RESCALE_SHIFT),
    }


@block
def rom(clock, address, data, contents):
    @always(clock.posedge)
    def read():
        data.next = contents[int(address)]

    return read


@block
def ram(clock, write_enable, write_address, write_data, read_address, read_data, size):
    memory = [Signal(intbv(0)[len(write_data):]) for _ in range(size)]

    @always(clock.posedge)
    def access():
        if write_enable:
            memory[int(write_address)].next = write_data
        read_data.next = memory[int(read_address)]

    return access


@block
def mnist_accel(clock, reset, pixel_write_enable, pixel_address, pixel_value,
                start, done, label, logit_valid, logit, contents):
    BITS = contents["bits"]
    MAX_ACTIVATION = 2 ** BITS - 1
    CONV1_RESCALE_INT = contents["conv1_rescale_int"]
    CONV2_RESCALE_INT = contents["conv2_rescale_int"]

    t_State = enum("IDLE", "RUN", "DRAIN")
    state = Signal(t_State.IDLE)
    drain_counter = Signal(intbv(0, min=0, max=DRAIN_CYCLES))

    layer = Signal(intbv(0, min=0, max=NUM_LAYERS))
    out_row = Signal(intbv(0, min=0, max=POOL1_OUT_SIZE))
    out_col = Signal(intbv(0, min=0, max=POOL1_OUT_SIZE))
    out_channel = Signal(intbv(0, min=0, max=CONV2_FILTERS))
    pool_row = Signal(intbv(0, min=0, max=POOL_SIZE))
    pool_col = Signal(intbv(0, min=0, max=POOL_SIZE))
    kernel_row = Signal(intbv(0, min=0, max=KERNEL_SIZE))
    kernel_col = Signal(intbv(0, min=0, max=KERNEL_SIZE))
    in_channel = Signal(intbv(0, min=0, max=CONV1_FILTERS))
    tap = Signal(intbv(0, min=0, max=DENSE_INPUTS))

    last_tap = Signal(intbv(0, min=0, max=DENSE_INPUTS))
    last_in_channel = Signal(intbv(0, min=0, max=CONV1_FILTERS))
    last_out_channel = Signal(intbv(0, min=0, max=CONV2_FILTERS))
    last_out_position = Signal(intbv(0, min=0, max=POOL1_OUT_SIZE))
    last_write_count = Signal(intbv(0, min=0, max=CONV1_OUT_PIXELS))

    weight_address = Signal(intbv(0, min=0, max=WEIGHT_ROM_SIZE))
    weight = Signal(intbv(0, min=-2 ** (BITS - 1), max=2 ** (BITS - 1)))
    bias_address = Signal(intbv(0, min=0, max=BIAS_ROM_SIZE))
    bias = Signal(intbv(0, min=-2 ** (ACCUMULATOR_BITS - 1), max=2 ** (ACCUMULATOR_BITS - 1)))

    ram_read_address = Signal(intbv(0, min=0, max=ACTIVATION_RAM_SIZE))
    ram_read_data = Signal(intbv(0)[BITS:])
    ram_write_enable = Signal(bool(0))
    ram_write_address = Signal(intbv(0, min=0, max=ACTIVATION_RAM_SIZE))
    ram_write_data = Signal(intbv(0)[BITS:])

    valid_1, first_1, last_1 = Signal(bool(0)), Signal(bool(0)), Signal(bool(0))
    valid_2, first_2, last_2 = Signal(bool(0)), Signal(bool(0)), Signal(bool(0))
    product = Signal(intbv(0, min=-2 ** (2 * BITS), max=2 ** (2 * BITS)))
    bias_2 = Signal(intbv(0, min=-2 ** (ACCUMULATOR_BITS - 1), max=2 ** (ACCUMULATOR_BITS - 1)))
    accumulator = Signal(intbv(0, min=-2 ** (ACCUMULATOR_BITS - 1), max=2 ** (ACCUMULATOR_BITS - 1)))
    result_valid = Signal(bool(0))

    rescale_product = Signal(intbv(0, min=-2 ** (RESCALE_PRODUCT_BITS - 1), max=2 ** (RESCALE_PRODUCT_BITS - 1)))
    rescaled = Signal(intbv(0, min=-2 ** (RESCALE_PRODUCT_BITS - 1), max=2 ** (RESCALE_PRODUCT_BITS - 1)))
    activation = Signal(intbv(0)[BITS:])
    pool_max = Signal(intbv(0)[BITS:])
    pool_max_next = Signal(intbv(0)[BITS:])
    window_position = Signal(intbv(0, min=0, max=POOL_WINDOW))
    write_count = Signal(intbv(0, min=0, max=CONV1_OUT_PIXELS))
    result_neuron = Signal(intbv(0, min=0, max=DENSE_NEURONS))
    best_logit = Signal(intbv(0, min=-2 ** (ACCUMULATOR_BITS - 1), max=2 ** (ACCUMULATOR_BITS - 1)))
    best_class = Signal(intbv(0, min=0, max=DENSE_NEURONS))

    weight_memory = rom(clock, weight_address, weight, contents["weights"])
    bias_memory = rom(clock, bias_address, bias, contents["biases"])
    activation_memory = ram(clock, ram_write_enable, ram_write_address, ram_write_data,
                            ram_read_address, ram_read_data, ACTIVATION_RAM_SIZE)

    @always_comb
    def layer_sizes():
        if layer == LAYER_CONV1:
            last_tap.next = CONV1_TAPS - 1 # index of the last tap (last means the final, not the one before) 
            last_in_channel.next = 0
            last_out_channel.next = CONV1_FILTERS - 1
            last_out_position.next = POOL1_OUT_SIZE - 1
            last_write_count.next = CONV1_OUT_PIXELS - 1
        elif layer == LAYER_CONV2:
            last_tap.next = CONV2_TAPS - 1
            last_in_channel.next = CONV1_FILTERS - 1
            last_out_channel.next = CONV2_FILTERS - 1
            last_out_position.next = POOL2_OUT_SIZE - 1
            last_write_count.next = CONV2_OUT_PIXELS - 1
        else:
            last_tap.next = DENSE_INPUTS - 1
            last_in_channel.next = 0
            last_out_channel.next = DENSE_NEURONS - 1
            last_out_position.next = 0
            last_write_count.next = 0

    @always_comb
    def read_addresses():
        if layer == LAYER_CONV1:
            ram_read_address.next = (IMAGE_BASE
                                     + (POOL_SIZE * out_row + pool_row + kernel_row) * IMAGE_SIZE
                                     + (POOL_SIZE * out_col + pool_col + kernel_col))
            weight_address.next = CONV1_WEIGHTS_BASE + out_channel * CONV1_TAPS + tap
            bias_address.next = CONV1_BIAS_BASE + out_channel
        elif layer == LAYER_CONV2:
            ram_read_address.next = (CONV1_OUT_BASE
                                     + ((POOL_SIZE * out_row + pool_row + kernel_row) * POOL1_OUT_SIZE
                                        + (POOL_SIZE * out_col + pool_col + kernel_col)) * CONV1_FILTERS
                                     + in_channel)
            weight_address.next = CONV2_WEIGHTS_BASE + out_channel * CONV2_TAPS + tap
            bias_address.next = CONV2_BIAS_BASE + out_channel
        else:
            ram_read_address.next = CONV2_OUT_BASE + tap
            weight_address.next = DENSE_WEIGHTS_BASE + out_channel * DENSE_INPUTS + tap
            bias_address.next = DENSE_BIAS_BASE + out_channel

    @always_seq(clock.posedge, reset=reset)
    def control():
        if state == t_State.IDLE:
            if start:
                done.next = 0
                layer.next = LAYER_CONV1
                out_row.next = 0
                out_col.next = 0
                out_channel.next = 0
                pool_row.next = 0
                pool_col.next = 0
                kernel_row.next = 0
                kernel_col.next = 0
                in_channel.next = 0
                tap.next = 0
                state.next = t_State.RUN

        elif state == t_State.RUN:
            if tap != last_tap:
                tap.next = tap + 1
                if layer == LAYER_DENSE:
                    pass
                elif in_channel != last_in_channel:
                    in_channel.next = in_channel + 1
                else:
                    in_channel.next = 0
                    if kernel_col != KERNEL_SIZE - 1:
                        kernel_col.next = kernel_col + 1
                    else:
                        kernel_col.next = 0
                        kernel_row.next = kernel_row + 1
            else:
                tap.next = 0
                in_channel.next = 0
                kernel_col.next = 0
                kernel_row.next = 0
                if layer == LAYER_DENSE:
                    if out_channel != last_out_channel:
                        out_channel.next = out_channel + 1
                    else:
                        out_channel.next = 0
                        state.next = t_State.DRAIN
                        drain_counter.next = 0
                elif pool_col != POOL_SIZE - 1:
                    pool_col.next = pool_col + 1
                elif pool_row != POOL_SIZE - 1:
                    pool_col.next = 0
                    pool_row.next = pool_row + 1
                else:
                    pool_col.next = 0
                    pool_row.next = 0
                    if out_channel != last_out_channel:
                        out_channel.next = out_channel + 1
                    else:
                        out_channel.next = 0
                        if out_col != last_out_position:
                            out_col.next = out_col + 1
                        else:
                            out_col.next = 0
                            if out_row != last_out_position:
                                out_row.next = out_row + 1
                            else:
                                out_row.next = 0
                                state.next = t_State.DRAIN
                                drain_counter.next = 0

        elif state == t_State.DRAIN:
            if drain_counter != DRAIN_CYCLES - 1:
                drain_counter.next = drain_counter + 1
            elif layer == LAYER_DENSE:
                label.next = best_class
                done.next = 1
                state.next = t_State.IDLE
            else:
                layer.next = layer + 1
                state.next = t_State.RUN

    @always_seq(clock.posedge, reset=reset)
    def stage_1_flags():
        valid_1.next = state == t_State.RUN
        first_1.next = tap == 0
        last_1.next = tap == last_tap

    @always_seq(clock.posedge, reset=reset)
    def stage_2_multiply():
        product.next = ram_read_data * weight
        bias_2.next = bias
        valid_2.next = valid_1
        first_2.next = first_1
        last_2.next = last_1

    @always_seq(clock.posedge, reset=reset)
    def stage_3_accumulate():
        if valid_2:
            if first_2:
                accumulator.next = bias_2 + product
            else:
                accumulator.next = accumulator + product
        result_valid.next = valid_2 and last_2

    @always_comb
    def requantize_multiply():
        if layer == LAYER_CONV1:
            rescale_product.next = accumulator * CONV1_RESCALE_INT
        else:
            rescale_product.next = accumulator * CONV2_RESCALE_INT

    @always_comb
    def requantize_shift():
        rescaled.next = (rescale_product + HALF) >> RESCALE_SHIFT

    @always_comb
    def clamp():
        if rescaled < 0:
            activation.next = 0
        elif rescaled > MAX_ACTIVATION:
            activation.next = MAX_ACTIVATION
        else:
            activation.next = rescaled[BITS:]

    @always_comb
    def maxpool_compare():
        if window_position == 0 or activation > pool_max: # window position == 0 is a new square
            pool_max_next.next = activation
        else:
            pool_max_next.next = pool_max

    @always_comb
    def ram_write_select():
        if state == t_State.IDLE:
            ram_write_enable.next = pixel_write_enable
            ram_write_address.next = IMAGE_BASE + pixel_address
            ram_write_data.next = pixel_value
        else:
            ram_write_enable.next = (result_valid and window_position == POOL_WINDOW - 1
                                     and layer != LAYER_DENSE)
            if layer == LAYER_CONV1:
                ram_write_address.next = CONV1_OUT_BASE + write_count
            else:
                ram_write_address.next = CONV2_OUT_BASE + write_count
            ram_write_data.next = pool_max_next

    @always_seq(clock.posedge, reset=reset)
    def stage_4_result():
        logit_valid.next = 0
        if state == t_State.DRAIN and drain_counter == DRAIN_CYCLES - 1:
            window_position.next = 0
            result_neuron.next = 0
        elif result_valid:
            if layer == LAYER_DENSE:
                if result_neuron == 0 or accumulator > best_logit:
                    best_logit.next = accumulator
                    best_class.next = result_neuron
                logit_valid.next = 1
                logit.next = accumulator
                if result_neuron != DENSE_NEURONS - 1:
                    result_neuron.next = result_neuron + 1
            else:
                pool_max.next = pool_max_next
                if window_position != POOL_WINDOW - 1:
                    window_position.next = window_position + 1
                else:
                    window_position.next = 0
                    if write_count != last_write_count:
                        write_count.next = write_count + 1
                    else:
                        write_count.next = 0

    return (weight_memory, bias_memory, activation_memory,
            layer_sizes, read_addresses, control,
            stage_1_flags, stage_2_multiply, stage_3_accumulate,
            requantize_multiply, requantize_shift, clamp, maxpool_compare,
            ram_write_select, stage_4_result)


def make_ports(bits):
    clock = Signal(bool(0))
    reset = ResetSignal(0, active=1, isasync=False)
    pixel_write_enable = Signal(bool(0))
    pixel_address = Signal(intbv(0, min=0, max=IMAGE_PIXELS))
    pixel_value = Signal(intbv(0)[bits:])
    start = Signal(bool(0))
    done = Signal(bool(0))
    label = Signal(intbv(0, min=0, max=DENSE_NEURONS))
    logit_valid = Signal(bool(0))
    logit = Signal(intbv(0, min=-2 ** (ACCUMULATOR_BITS - 1), max=2 ** (ACCUMULATOR_BITS - 1)))
    return (clock, reset, pixel_write_enable, pixel_address, pixel_value,
            start, done, label, logit_valid, logit)


if __name__ == "__main__":
    os.makedirs("generated", exist_ok=True)

    int_8_model = "mnist_convnet_int8.keras" 

    contents = build_memory_contents(golden_model.load_parameters(int_8_model))
    ports = make_ports(contents["bits"])

    accel_int8 = mnist_accel(*ports, contents)
    accel_int8.convert(hdl="Verilog", path="generated", name="mnist_accel_int8")

    int_4_model = "mnist_convnet_int4.keras" 

    contents = build_memory_contents(golden_model.load_parameters(int_4_model))
    ports = make_ports(contents["bits"])

    accel_int4 = mnist_accel(*ports, contents)
    accel_int4.convert(hdl="Verilog", path="generated", name="mnist_accel_int4")