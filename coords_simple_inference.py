#!/usr/bin/env python3

import numpy as np
import joblib
import onnxruntime as ort


class ONNXCoordTransform:
    def __init__(self, onnx_path: str, scaler_path: str):
        self.session = ort.InferenceSession(onnx_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        X_float32 = X_scaled.astype(np.float32)

        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name

        result = self.session.run([output_name], {input_name: X_float32})
        return result[0]


def main():
    MODEL_PATH = './models_onnx/coord_transform.onnx'
    SCALER_PATH = './models_onnx/scaler.pkl'

    model = ONNXCoordTransform(MODEL_PATH, SCALER_PATH)

    top_x_norm = 0.5
    top_y_norm = 0.3
    fridge_center_x_norm = 0.5
    fridge_center_y_norm = 0.5
    fridge_width_norm = 0.4
    fridge_height_norm = 0.6

    features = np.array([[
        top_x_norm,
        top_y_norm,
        fridge_center_x_norm,
        fridge_center_y_norm,
        fridge_width_norm,
        fridge_height_norm
    ]], dtype=np.float32)

    predictions = model.predict(features)

    door2_x_norm, door2_y_norm = predictions[0]

    print(f"Prediction (normalized): [{door2_x_norm:.4f}, {door2_y_norm:.4f}]")


if __name__ == '__main__':
    main()
