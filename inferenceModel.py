import cv2
import typing
import numpy as np

from mltu.inferenceModel import OnnxInferenceModel
from mltu.utils.text_utils import ctc_decoder, get_cer, get_wer
from mltu.transformers import ImageResizer

class ImageToWordModel(OnnxInferenceModel):
    def __init__(self, char_list: typing.Union[str, list], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.char_list = char_list

    def predict(self, image: np.ndarray):
        image = ImageResizer.resize_maintaining_aspect_ratio(image, *self.input_shapes[0][1:3][::-1])

        image_pred = np.expand_dims(image, axis=0).astype(np.float32)

        preds = self.model.run(self.output_names, {self.input_names[0]: image_pred})[0]

        text = ctc_decoder(preds, self.char_list)[0]

        return text

if __name__ == "__main__":
    import argparse
    import os
    import pandas as pd
    from tqdm import tqdm
    from mltu.configs import BaseModelConfigs

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Only evaluate the first N images")
    args = parser.parse_args()

    model_root = os.path.join("Models", "04_sentence_recognition")
    config_paths = [
        os.path.join(model_root, name, "configs.yaml")
        for name in os.listdir(model_root)
        if os.path.isfile(os.path.join(model_root, name, "configs.yaml"))
    ]
    if not config_paths:
        raise FileNotFoundError(
            f"No trained model configuration found under {model_root}"
        )

    configs = BaseModelConfigs.load(max(config_paths))

    model_path = configs.model_path
    if os.path.isdir(model_path):
        model_path = os.path.join(model_path, "model.onnx")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Train the model and export an ONNX model before running inference."
        )

    model = ImageToWordModel(model_path=model_path, char_list=configs.vocab)

    df = pd.read_csv("sentences.csv", dtype=str, keep_default_na=False).values.tolist()
    if args.limit is not None:
        df = df[:args.limit]

    accum_cer, accum_wer = [], []
    for image_path, label in tqdm(df):
        image_path = os.path.join("dataset", os.path.basename(image_path))
        image = cv2.imread(image_path)
        if image is None:
            print(f"Image not found: {image_path}")
            continue

        prediction_text = model.predict(image)

        cer = get_cer(prediction_text, label)
        wer = get_wer(prediction_text, label)
        print("Image: ", image_path)
        print("Label:", label)
        print("Prediction: ", prediction_text)
        print(f"CER: {cer}; WER: {wer}")

        accum_cer.append(cer)
        accum_wer.append(wer)

    if accum_cer:
        print(f"Average CER: {np.average(accum_cer)}, Average WER: {np.average(accum_wer)}")
    else:
        print("No images were evaluated.")