import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# =========================
# 🔥 SETTINGS
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20

# 👉 CHANGE THIS PATH IF NEEDED
train_dir = "dataset/train"

# =========================
# 📊 DATA GENERATOR (AUTO VALIDATION)
# =========================
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2   # 🔥 automatic validation split
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# =========================
# 🧠 BASE MODEL
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# 🔥 Unfreeze top layers
for layer in base_model.layers[:-5]:
    layer.trainable = False

# =========================
# 🔥 CUSTOM CLASSIFIER
# =========================
x = base_model.output
x = GlobalAveragePooling2D()(x)

x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)

output = Dense(1, activation='sigmoid')(x)

# ✅ CREATE MODEL
model = Model(inputs=base_model.input, outputs=output)

# =========================
# ⚙️ COMPILE
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# 📉 CALLBACKS
# =========================
lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# =========================
# 🚀 TRAIN MODEL
# =========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[lr_scheduler, early_stop]
)

# =========================
# 💾 SAVE MODEL
# =========================
model.save("breast_cancer_cnn_final.h5")

print("✅ Model trained and saved successfully!")