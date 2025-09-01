# src/models.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Activation

def build_lstm_classifier(input_shape, neurons=32, dropout=0.1, output_size=2):
    """
    Builds a single-layer LSTM classification model.
    """
    model = Sequential([
        LSTM(neurons, input_shape=input_shape),
        Dropout(dropout),
        Dense(units=output_size, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=['accuracy'])
    print("LSTM Model Summary:")
    model.summary()
    return model

def build_gru_classifier(input_shape, neurons=32, dropout=0.1, output_size=2):
    """
    Builds a single-layer GRU classification model.
    """
    model = Sequential([
        GRU(neurons, input_shape=input_shape),
        Dropout(dropout),
        Dense(units=output_size, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=['accuracy'])
    print("GRU Model Summary:")
    model.summary()
    return model