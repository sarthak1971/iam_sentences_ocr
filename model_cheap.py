from keras import layers
from keras.models import Model

from mltu.tensorflow.model_utils import residual_block


def train_model(input_dim, output_dim, activation="leaky_relu", dropout=0.2):
    inputs = layers.Input(shape=input_dim, name="input")

    # Rescaling is serialization-safe, unlike Lambda
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Downsample at the first block: same overall stride as before, but the
    # expensive 32->32 convs no longer run at full 96x1408 resolution (CPU saving)
    x1 = residual_block(x, 32, activation=activation, skip_conv=True, strides=2, dropout=dropout)

    x2 = residual_block(x1, 32, activation=activation, skip_conv=True, strides=1, dropout=dropout)
    x3 = residual_block(x2, 32, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    x4 = residual_block(x3, 64, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x5 = residual_block(x4, 64, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    x6 = residual_block(x5, 128, activation=activation, skip_conv=True, strides=2, dropout=dropout)
    x7 = residual_block(x6, 128, activation=activation, skip_conv=True, strides=1, dropout=dropout)

    # Stride (2, 1): downsample height only, so width keeps 1408/8 = 176 time steps
    # (CTC needs time steps >= label length; 88 would be too tight for long sentences)
    x8 = residual_block(x7, 128, activation=activation, skip_conv=True, strides=(2, 1), dropout=dropout)
    x9 = residual_block(x8, 128, activation=activation, skip_conv=False, strides=1, dropout=dropout)

    # One time step per image column, read left to right (instead of flattening
    # row by row, which made the LSTM scan the line h times)
    h, w, c = x9.shape[1], x9.shape[2], x9.shape[3]
    x9 = layers.Permute((2, 1, 3))(x9)          # (batch, w, h, c)
    squeezed = layers.Reshape((w, h * c))(x9)   # (batch, w, h*c)

    blstm = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(squeezed)
    blstm = layers.Dropout(dropout)(blstm)

    blstm = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(blstm)
    blstm = layers.Dropout(dropout)(blstm)

    output = layers.Dense(output_dim + 1, activation="softmax", name="output")(blstm)

    return Model(inputs=inputs, outputs=output)