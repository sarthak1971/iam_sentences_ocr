import tensorflow as tf
try: [tf.config.experimental.set_memory_growth(gpu, True) for gpu in tf.config.experimental.list_physical_devices("GPU")]
except: pass

from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard

from mltu.preprocessors import ImageReader
from mltu.transformers import ImageResizer, LabelIndexer, LabelPadding, ImageShowCV2
from mltu.augmentors import RandomBrightness, RandomRotate, RandomErodeDilate, RandomSharpen
from mltu.annotations.images import CVImage

from mltu.tensorflow.dataProvider import DataProvider
from mltu.tensorflow.losses import CTCloss
from mltu.tensorflow.callbacks import Model2onnx, TrainLogger
from mltu.tensorflow.metrics import CERMetric, WERMetric

from model_cheap import train_model
from configs_cheap import ModelConfigs

import os
from tqdm import tqdm

sentences_txt_path = os.path.join("ascii", "sentences.txt")
sentences_folder_path = "dataset"

# Index every png under dataset/, whatever the folder layout
png_index = {}
for root, _, files in os.walk(sentences_folder_path):
    for f in files:
        if f.lower().endswith(".png"):
            png_index[f] = os.path.join(root, f)
print(f"Indexed {len(png_index)} png files under '{sentences_folder_path}'")
if not png_index:
    raise FileNotFoundError(
        f"No .png files found under '{sentences_folder_path}'. "
        f"Current dir: {os.getcwd()}"
    )

dataset, vocab, max_len = [], set(), 0
missing = []
with open(sentences_txt_path, "r", encoding="utf-8") as fh:
    lines = fh.readlines()

for line in tqdm(lines):
    if line.startswith("#"):
        continue

    line_split = line.rstrip("\n").split(" ")
    if len(line_split) < 3 or line_split[2] == "err":
        continue

    file_name = line_split[0] + ".png"
    label = line_split[-1].replace("|", " ")

    if label.strip() == "":
        print(f"Skipping empty label: {file_name}")
        continue

    rel_path = png_index.get(file_name)
    if rel_path is None:
        missing.append(file_name)
        continue

    dataset.append([rel_path, label])
    vocab.update(label)
    max_len = max(max_len, len(label))

print(f"Usable: {len(dataset)}  Missing: {len(missing)}")
if missing:
    print("First 10 missing:", missing[:10])
if not dataset:
    raise RuntimeError("Dataset is empty, so DataProvider would fail. Check the dataset folder.")

# Create a ModelConfigs object to store model configurations
configs = ModelConfigs()

# Save vocab and maximum text length to configs
configs.vocab = "".join(vocab)
configs.max_text_length = max_len
configs.save()

# Create a data provider for the dataset
data_provider = DataProvider(
    dataset=dataset,
    skip_validation=True,
    batch_size=configs.batch_size,
    data_preprocessors=[ImageReader(CVImage)],
    transformers=[
        ImageResizer(configs.width, configs.height, keep_aspect_ratio=True),
        LabelIndexer(configs.vocab),
        LabelPadding(max_word_length=configs.max_text_length, padding_value=len(configs.vocab)),
        ],
)

# Split the dataset into training and validation sets
train_data_provider, val_data_provider = data_provider.split(split = 0.9)

# Augment training data with random brightness, rotation and erode/dilate
train_data_provider.augmentors = [
    RandomBrightness(), 
    RandomErodeDilate(),
    RandomSharpen(),
    # small rotation; white border so the padding matches the paper background
    RandomRotate(random_chance=0.5, angle=3, borderValue=(255, 255, 255)),
    ]

# Creating TensorFlow model architecture
model = train_model(
    input_dim = (configs.height, configs.width, 3),
    output_dim = len(configs.vocab),
)

# Compile the model and print summary
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=configs.learning_rate), 
    loss=CTCloss(), 
    metrics=[
        CERMetric(vocabulary=configs.vocab),
        WERMetric(vocabulary=configs.vocab)
        ],
    run_eagerly=False
)
model.summary(line_length=110)

# Define callbacks
earlystopper = EarlyStopping(monitor="val_CER", patience=20, verbose=1, mode="min")
checkpoint = ModelCheckpoint(f"{configs.model_path}/model.h5", monitor="val_CER", verbose=1, save_best_only=True, mode="min")
trainLogger = TrainLogger(configs.model_path)
tb_callback = TensorBoard(f"{configs.model_path}/logs", update_freq=1)
reduceLROnPlat = ReduceLROnPlateau(monitor="val_CER", factor=0.5, min_delta=1e-10, patience=4, verbose=1, mode="min", min_lr=1e-6)
model2onnx = Model2onnx(f"{configs.model_path}/model.h5")

# Train the model

for provider in (train_data_provider, val_data_provider):
    provider.workers = configs.train_workers
    provider.use_multiprocessing = False   # threads; avoids pickling problems
    provider.max_queue_size = 10

model.fit(
    train_data_provider,
    validation_data=val_data_provider,
    epochs=configs.train_epochs,
    callbacks=[earlystopper, checkpoint, trainLogger, reduceLROnPlat, tb_callback, model2onnx],
)


# Save training and validation datasets as csv files
train_data_provider.to_csv(os.path.join(configs.model_path, "train.csv"))
val_data_provider.to_csv(os.path.join(configs.model_path, "val.csv"))

from mltu.configs import BaseModelConfigs
old = BaseModelConfigs.load("Models/04_sentence_recognition/202301131202/configs.yaml")

configs = ModelConfigs()
configs.vocab = old.vocab                # keep the SAME character order
configs.max_text_length = old.max_text_length
configs.save()
...
model = train_model(input_dim=(configs.height, configs.width, 3), output_dim=len(configs.vocab))
model.load_weights("Models/04_sentence_recognition/202301131202/model.h5")